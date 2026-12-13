"""Train boundary-aware localization with an auxiliary reconstruction objective."""
import argparse
from contextlib import nullcontext
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import RandomPatchCocoDataset
from .losses import LOSS_NAMES, RECONSTRUCTION_REGIONS, REFERENCE_LOSSES, LossConfig, block_labels, compute_losses
from .model import BoundaryEncoder, ModelConfig, model_config
from .visualization import json_save, save_curves


def sha256(path):
    with open(path, "rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


class EpochMetrics:
    """Combine image-weighted reference terms and pixel-weighted reconstruction."""
    def __init__(self, config):
        self.config = config
        self.sums = {}

    def add(self, stats):
        for key, value in stats.items():
            self.sums[key] = self.sums.get(key, 0) + value

    def result(self):
        stats = self.sums
        terms = {
            name: stats[name + "_sum"] / max(1, stats[name + "_valid_images"])
            for name in REFERENCE_LOSSES
        }
        terms["reconstruction"] = sum(
            stats[name + "_sum"] / max(1, stats[name + "_pixels"])
            for name in RECONSTRUCTION_REGIONS
        )
        counts = {key: int(value) for key, value in stats.items() if not key.endswith("_sum")}
        return {"loss": self.config.total(terms), **terms, **counts}


def run_epoch(model, loader, device, config, *, optimizer=None, scaler=None):
    training = optimizer is not None
    use_amp = scaler is not None and scaler.is_enabled()
    model.train(training)
    meter = EpochMetrics(config)
    skipped = 0
    with nullcontext() if training else torch.inference_mode():
        for raw, clean, mask, _ in loader:
            raw = raw.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            labels = block_labels(mask, model.patch_size)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(raw, reconstruct=True)
            loss, stats = compute_losses(outputs, labels, clean, mask, config)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training or validation loss")
            if training and use_amp:
                scaler.scale(loss).backward()
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped += int(scaler.get_scale() < scale)
            elif training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
            meter.add(stats)
    metrics = meter.result()
    if training:
        metrics["amp_skipped_steps"] = skipped
    return metrics


def save_checkpoint(path, epoch, model, config, metrics):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "epoch": epoch, "model": model.state_dict(), "model_config": model_config(model),
        "loss_config": asdict(config), "metrics": metrics,
    }, temporary)
    temporary.replace(path)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-coco-root", type=Path, required=True)
    parser.add_argument("--patch-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/train"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--token-dim", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--gaussian-sigma", type=float, default=0.5)
    parser.add_argument("--laplacian-alpha", type=float, default=0.5)
    parser.add_argument("--patch-margin", type=float, default=0.2)
    for name in LOSS_NAMES:
        parser.add_argument("--" + name.replace("_", "-") + "-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Print the configuration without creating a run")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or min(args.workers, args.train_limit, args.val_limit) < 0:
        parser.error("Epochs, batch size and threads must be positive and limits and workers nonnegative")
    if args.img_size < 16 or args.patch_size < 1 or args.img_size % args.patch_size:
        parser.error("Image size must be at least 16 and divisible by a positive block size")
    if not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.weight_decay) and args.weight_decay >= 0):
        parser.error("Invalid learning rate or weight decay")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("Seed must be in [0, 2**32)")
    try:
        model_cfg = ModelConfig(args.patch_size, args.token_dim, args.base_channels,
                                args.gaussian_sigma, args.laplacian_alpha)
        weights = {name + "_weight": getattr(args, name + "_weight") for name in LOSS_NAMES}
        config = LossConfig(patch_margin=args.patch_margin, **weights)
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    manifest = {
        "model_config": asdict(model_cfg), "loss_config": asdict(config),
        "options": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    if args.output.exists():
        parser.error("Output already exists. Choose a new directory.")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_options = {"img_size": args.img_size, "patch_size": args.patch_size}
    train_data = RandomPatchCocoDataset(args.clean_coco_root, args.patch_dir, split="train2017",
                                        seed=args.seed, limit_images=args.train_limit, **data_options)
    val_data = RandomPatchCocoDataset(args.clean_coco_root, args.patch_dir, split="val2017",
                                      seed=args.seed + 100000, deterministic=True, limit_images=args.val_limit,
                                      **data_options)
    loader_options = {
        "batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker, "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_data, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
                              **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, generator=torch.Generator().manual_seed(args.seed + 1),
                            **loader_options)
    model = BoundaryEncoder(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "weights").mkdir()
    manifest.update(status="training", train_images=len(train_data), val_images=len(val_data))
    json_save(output / "manifest.json", manifest)

    best = float("inf")
    history = []
    try:
        for epoch in range(1, args.epochs + 1):
            train = run_epoch(model, train_loader, device, config, optimizer=optimizer, scaler=scaler)
            val = run_epoch(model, val_loader, device, config, scaler=scaler)
            metrics = {"train": train, "val": val}
            row = {"epoch": epoch, **{f"{split}/{name}": value for split, terms in metrics.items()
                                     for name, value in terms.items()}}
            history.append(row)
            save_checkpoint(output / "weights/last.pt", epoch, model, config, metrics)
            if val["loss"] < best:
                best = val["loss"]
                save_checkpoint(output / "weights/best.pt", epoch, model, config, metrics)
                manifest["best_epoch"] = epoch
            temporary = output / "results.tmp"
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            temporary.replace(output / "results.csv")
            print(f"Epoch {epoch}/{args.epochs}  train={train['loss']:.6f}  val={val['loss']:.6f}", flush=True)
        save_curves(history, output)
        manifest.update(status="complete", weights_sha256={
            name: sha256(output / "weights" / name) for name in ("best.pt", "last.pt")
        })
        json_save(output / "manifest.json", manifest)
    except BaseException:
        manifest["status"] = "interrupted"
        json_save(output / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
