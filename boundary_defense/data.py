"""Read COCO image lists and composite patch textures on the fly."""
import json
import random
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torchvision.transforms import functional as TF

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def load_coco_image_infos(coco_root: str, split: str) -> List[dict]:
    root = Path(coco_root).expanduser().resolve()
    ann_path = root / "annotations" / f"instances_{split}.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing COCO annotation file: {ann_path}")
    coco = load_json(ann_path)
    infos = list(coco.get("images", []))
    if not infos:
        raise FileNotFoundError(f"No images listed in {ann_path}")
    return infos


def resolve_coco_image_path(coco_root: str, split: str, file_name: Path) -> Path:
    return Path(coco_root).expanduser().resolve() / "images" / split / file_name


def collect_coco_image_tasks(coco_root: str, split: str, limit_images: int = 0) -> List[Tuple[Path, Path]]:
    tasks: List[Tuple[Path, Path]] = []
    for info in load_coco_image_infos(coco_root, split):
        file_name = Path(info["file_name"])
        if file_name.is_absolute() or ".." in file_name.parts:
            raise ValueError(f"COCO file_name must be relative to the image split: {file_name}")
        path = resolve_coco_image_path(coco_root, split, file_name)
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            tasks.append((path, file_name))
        if limit_images > 0 and len(tasks) >= limit_images:
            break
    if not tasks:
        raise FileNotFoundError(f"No image files found for COCO root={coco_root}, split={split}")
    return tasks


def collect_folder_image_tasks(input_path: str) -> List[Tuple[Path, Path]]:
    root = Path(input_path).expanduser().resolve()
    if root.is_file():
        if root.suffix.lower() in IMG_EXTS:
            return [(root, Path(root.name))]
        raise FileNotFoundError(f"Unsupported image file: {root}")
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    tasks = [(p, p.relative_to(root)) for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not tasks:
        raise FileNotFoundError(f"No supported image files found in {root}")
    return tasks


def collect_patch_images(patch_dir: str) -> List[Path]:
    root = Path(patch_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Patch directory does not exist: {root}")
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not files:
        raise FileNotFoundError(f"No patch images found in {root}")
    return files


class RandomPatchCocoDataset(torch.utils.data.Dataset):
    """Clean images with optional on-the-fly random patch compositing."""

    def __init__(
        self,
        clean_coco_root: str,
        patch_dir: str = "",
        split: str = "train2017",
        img_size: int = 256,
        patch_size: int = 16,
        patch_scale_min: float = 0.08,
        patch_scale_max: float = 0.25,
        patch_alpha_min: float = 0.75,
        patch_alpha_max: float = 1.0,
        patch_rotate_deg: float = 30.0,
        patch_color_jitter: bool = True,
        synthesize: bool = True,
        deterministic: bool = False,
        seed: int = 0,
        repeat: int = 1,
        limit_images: int = 0,
        image_tasks: Optional[Sequence[Tuple[Path, Path]]] = None,
        patch_specs: Optional[Sequence[dict]] = None,
    ):
        self.clean_coco_root = Path(clean_coco_root).expanduser().resolve() if clean_coco_root else None
        self.patch_specs = [dict(spec) for spec in (patch_specs or [])]
        self.patch_files = [] if self.patch_specs else collect_patch_images(patch_dir)
        self.split = str(split)
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.patch_scale_min = float(patch_scale_min)
        self.patch_scale_max = float(patch_scale_max)
        self.patch_alpha_min = float(patch_alpha_min)
        self.patch_alpha_max = float(patch_alpha_max)
        self.patch_rotate_deg = float(patch_rotate_deg)
        self.patch_color_jitter = bool(patch_color_jitter)
        self.synthesize = bool(synthesize)
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.repeat = max(1, int(repeat))

        if self.img_size % self.patch_size != 0:
            raise ValueError(f"img_size={self.img_size} must be divisible by patch_size={self.patch_size}")
        if not (0 < self.patch_scale_min <= self.patch_scale_max):
            raise ValueError("patch scale range must satisfy 0 < min <= max")
        if not (0 <= self.patch_alpha_min <= self.patch_alpha_max <= 1):
            raise ValueError("patch alpha range must satisfy 0 <= min <= max <= 1")
        if self.synthesize and not self.patch_specs and not self.patch_files:
            raise ValueError("At least one patch source is required when synthesize=True")

        if image_tasks is not None:
            tasks = list(image_tasks)
            if limit_images > 0:
                tasks = tasks[:limit_images]
            if not tasks:
                raise FileNotFoundError("No image files provided for RandomPatchCocoDataset")
        else:
            if self.clean_coco_root is None:
                raise ValueError("clean_coco_root is required when image_tasks is not provided")
            tasks = collect_coco_image_tasks(str(self.clean_coco_root), self.split, limit_images=limit_images)
        self.image_files = [p for p, _ in tasks]

    def __len__(self):
        return len(self.image_files) * self.repeat

    def _rng(self, index: int) -> random.Random:
        if self.deterministic:
            return random.Random(self.seed + int(index))
        return random

    def _load_clean(self, image_path: Path) -> torch.Tensor:
        with Image.open(str(image_path)) as im:
            im = im.convert("RGB")
            im = TF.resize(im, [self.img_size, self.img_size], antialias=True)
            return TF.to_tensor(im)

    def _load_patch_image(self, patch_source) -> Image.Image:
        if isinstance(patch_source, dict):
            path = Path(str(patch_source["source_path"])).expanduser()
            box = tuple(int(v) for v in patch_source["box"])
            with Image.open(str(path)) as im:
                return im.convert("RGB").crop(box).convert("RGBA")

        with Image.open(str(patch_source)) as im:
            return im.convert("RGBA")

    def _augment_patch(self, patch_source, side: int, rng: random.Random) -> Tuple[torch.Tensor, torch.Tensor]:
        patch = self._load_patch_image(patch_source)
        patch = patch.resize((side, side), Image.Resampling.BICUBIC)

        if rng.random() < 0.5:
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rng.random() < 0.15:
            patch = patch.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        if self.patch_rotate_deg > 0:
            angle = rng.uniform(-self.patch_rotate_deg, self.patch_rotate_deg)
            patch = patch.rotate(
                angle,
                resample=Image.Resampling.BICUBIC,
                expand=True,
                fillcolor=(0, 0, 0, 0),
            )

        alpha = patch.getchannel("A")
        rgb = patch.convert("RGB")
        if self.patch_color_jitter:
            rgb = TF.adjust_brightness(rgb, rng.uniform(0.75, 1.25))
            rgb = TF.adjust_contrast(rgb, rng.uniform(0.80, 1.20))
            rgb = TF.adjust_saturation(rgb, rng.uniform(0.75, 1.35))
            rgb = TF.adjust_hue(rgb, rng.uniform(-0.04, 0.04))

        max_side = self.img_size
        if rgb.width > max_side or rgb.height > max_side:
            scale = min(max_side / rgb.width, max_side / rgb.height)
            new_size = (max(1, int(round(rgb.width * scale))), max(1, int(round(rgb.height * scale))))
            rgb = rgb.resize(new_size, Image.Resampling.BICUBIC)
            alpha = alpha.resize(new_size, Image.Resampling.BICUBIC)

        patch_tensor = TF.to_tensor(rgb).clamp(0.0, 1.0)
        alpha_tensor = TF.to_tensor(alpha).clamp(0.0, 1.0)
        alpha_tensor = alpha_tensor * rng.uniform(self.patch_alpha_min, self.patch_alpha_max)
        return patch_tensor, alpha_tensor.clamp(0.0, 1.0)

    def _synthesize_patch(self, clean: torch.Tensor, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = self._rng(index)
        h, w = clean.shape[-2:]
        patch_source = rng.choice(self.patch_specs if self.patch_specs else self.patch_files)
        base_side = max(1, int(round(rng.uniform(self.patch_scale_min, self.patch_scale_max) * min(h, w))))
        patch, alpha = self._augment_patch(patch_source, base_side, rng)
        ph, pw = patch.shape[-2:]

        top = rng.randint(0, max(h - ph, 0))
        left = rng.randint(0, max(w - pw, 0))

        adv = clean.clone()
        region = adv[:, top:top + ph, left:left + pw]
        blended = region * (1.0 - alpha) + patch * alpha
        adv[:, top:top + ph, left:left + pw] = blended

        mask = torch.zeros(1, h, w, dtype=torch.float32)
        mask[:, top:top + ph, left:left + pw] = (alpha > 0.01).to(dtype=torch.float32)

        return adv.clamp(0.0, 1.0), mask

    def __getitem__(self, index: int):
        image_index = index % len(self.image_files)
        path = self.image_files[image_index]
        clean = self._load_clean(path)

        if self.synthesize:
            adv, mask = self._synthesize_patch(clean, index)
        else:
            adv = clean.clone()
            mask = torch.zeros(1, self.img_size, self.img_size, dtype=torch.float32)
        return adv, clean, mask, str(path)
