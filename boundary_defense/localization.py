"""Single-encoding anomaly and dynamic four-neighbor relation localization."""
from pathlib import Path

import torch
from torch.nn import functional as F


def robust_normalize(x):
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError("Expected B1HW score maps")
    flat = x.float().flatten(2)
    lo = torch.quantile(flat, .05, dim=2, keepdim=True)
    hi = torch.quantile(flat, .99, dim=2, keepdim=True)
    result = ((flat - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
    return torch.where(hi - lo > 1e-8, result, 0).reshape_as(x)


def relation_map(token_grid, offset):
    if offset < 1:
        raise ValueError("Offset must be positive")
    z = F.normalize(token_grid.float(), dim=1)
    b, _, h, w = z.shape
    sums = z.new_zeros(b, 1, h, w)
    counts = torch.zeros_like(sums)
    if w > offset:
        d = (1 - (z[..., :-offset] * z[..., offset:]).sum(1, keepdim=True).clamp(-1, 1)).clamp_min(0)
        sums += F.pad(d, (0, offset)) + F.pad(d, (offset, 0))
        ones = torch.ones_like(d)
        counts += F.pad(ones, (0, offset)) + F.pad(ones, (offset, 0))
    if h > offset:
        d = (1 - (z[..., :-offset, :] * z[..., offset:, :]).sum(1, keepdim=True).clamp(-1, 1)).clamp_min(0)
        sums += F.pad(d, (0, 0, 0, offset)) + F.pad(d, (0, 0, offset, 0))
        ones = torch.ones_like(d)
        counts += F.pad(ones, (0, 0, 0, offset)) + F.pad(ones, (0, 0, offset, 0))
    return sums / counts.clamp_min(1)


def dynamic_selection(anomaly):
    """Per-image rule; small grids use their available axis, single blocks use 0 relation."""
    if anomaly.shape[:2] != (1, 1):
        raise ValueError("Dynamic selection expects one image")
    h, w = anomaly.shape[-2:]
    count = int((anomaly > .5).sum())
    raw = (count + 7) // 8
    available_extent = min(h, w) if min(h, w) >= 2 else max(h, w)
    max_index = min(24, max(0, available_extent - 2))
    index = min(raw, max_index)
    return {"anomaly_blocks": count, "raw_index": raw, "index": index,
            "offset": index + 1, "fixed_offset": 5}


def score_outputs(outputs, threshold=.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1]")
    raw = outputs["clean_dist_grid"].float()
    anomaly = robust_normalize(raw)
    dynamic, metadata = [], []
    for i in range(len(raw)):
        selected = dynamic_selection(anomaly[i:i + 1])
        dynamic.append(relation_map(outputs["token_grid"][i:i + 1], selected["offset"]))
        metadata.append(selected)
    fixed_raw = relation_map(outputs["token_grid"], 5)
    dynamic_raw = torch.cat(dynamic)
    fixed, adaptive = robust_normalize(fixed_raw), robust_normalize(dynamic_raw)
    fused = robust_normalize(anomaly + adaptive)
    return {"anomaly_raw": raw, "anomaly_normalized": anomaly,
            "fixed_relation_raw": fixed_raw, "fixed_relation_normalized": fixed,
            "dynamic_relation_raw": dynamic_raw, "dynamic_relation_normalized": adaptive,
            "fused_normalized": fused, "prediction": fused >= threshold}, metadata


@torch.inference_mode()
def locate(model, image, threshold=.5):
    """One RGB image, arbitrary size. Returns block maps and original-size mask."""
    if image.ndim != 4 or image.shape[:2] != (1, 3) or min(image.shape[-2:]) < 1:
        raise ValueError("Expected one nonempty RGB image")
    h, w = image.shape[-2:]
    p = model.patch_size
    pad_h, pad_w = (-h) % p, (-w) % p
    padded = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
    outputs = model(padded)
    maps, metadata = score_outputs(outputs, threshold)
    pixels = maps["prediction"].repeat_interleave(p, -2).repeat_interleave(p, -1)[..., :h, :w]
    return {"maps": maps, "pixel_mask": pixels, "outputs": outputs,
            "metadata": {**metadata[0], "image_height": h, "image_width": w,
                         "grid_height": padded.shape[-2] // p, "grid_width": padded.shape[-1] // p,
                         "pad_bottom": pad_h, "pad_right": pad_w, "patch_size": p,
                         "threshold": threshold}}


def main():
    import argparse
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from .data import collect_folder_image_tasks
    from .model import load_model
    from .visualization import json_save, save_sample

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.threshold <= 1:
        parser.error("Threads must be positive and threshold must be in [0, 1]")
    torch.set_num_threads(args.threads)
    if args.output.exists():
        parser.error("Output exists; choose a new directory")
    tasks = collect_folder_image_tasks(str(args.input))
    model, ckpt = load_model(args.weights, args.device)
    args.output.mkdir(parents=True)
    for path, relative in tasks:
        with Image.open(path) as image:
            image = to_tensor(image.convert("RGB"))[None].to(args.device)
        result = locate(model, image, args.threshold)
        # Keep the input extension in folder names to prevent equal-stem collisions.
        h, w = image.shape[-2:]
        save_sample(args.output / relative, image, result["maps"], result["metadata"],
                    enhanced=result["outputs"]["enhanced"][..., :h, :w],
                    pixel_mask=result["pixel_mask"])
    json_save(args.output / "manifest.json", {
        "checkpoint_epoch": ckpt["epoch"], "images": len(tasks),
        "threshold": args.threshold, "model_config": ckpt["model_config"],
    })
    print(f"Saved {len(tasks)} localized images to {args.output}")


if __name__ == "__main__":
    main()
