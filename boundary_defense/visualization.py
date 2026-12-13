"""Headless training curves and localization score panels."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from .losses import LOSS_NAMES

def json_save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def array(value):
    return value.detach().float().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def rgb(value):
    value = array(value)
    if value.ndim == 4:
        value = value[0]
    return value.transpose(1, 2, 0).clip(0, 1)


def expand_grid(grid, size, patch_size):
    return np.repeat(np.repeat(grid, patch_size, axis=0), patch_size, axis=1)[:size[0], :size[1]]


def save_sample(directory, original, maps, metadata, *, enhanced, pixel_mask):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    source, processed = rgb(original), rgb(enhanced)
    h, w = source.shape[:2]
    grids = {name: array(value)[0, 0] for name, value in maps.items()}
    p = metadata["patch_size"]
    pred = array(pixel_mask)[0, 0].astype(bool)
    for name, pixels in (("original", source), ("enhanced", processed)):
        Image.fromarray(np.round(pixels * 255).astype(np.uint8)).save(directory / f"{name}.png")
    for name in ("anomaly", "fixed_relation", "dynamic_relation", "fused"):
        pixels = expand_grid(grids[name + "_normalized"], (h, w), p)
        color = matplotlib.colormaps["viridis"](pixels)[..., :3]
        Image.fromarray(np.round(color * 255).astype(np.uint8)).save(directory / f"{name}.png")
    Image.fromarray(pred.astype(np.uint8) * 255).save(directory / "mask.png")
    arrays = {**grids, "pixel_mask": pred}
    np.savez_compressed(directory / "scores.npz", **arrays,
                        **{key: np.asarray(value) for key, value in metadata.items()})
    json_save(directory / "metadata.json", metadata)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5), layout="constrained")
    panels = [(source, "Original RGB", None), (processed, "Gaussian then Laplacian", None),
              (pred, "Predicted mask", "gray"),
              (grids["anomaly_normalized"], "Clean-reference anomaly", "viridis"),
              (grids["fixed_relation_normalized"], "Fixed relation: offset 5", "viridis"),
              (grids["dynamic_relation_normalized"],
               f"Dynamic relation: N={metadata['anomaly_blocks']}, offset={metadata['offset']}", "viridis"),
              (grids["fused_normalized"], "Normalized anomaly + dynamic relation", "viridis")]
    for axis, (pixels, title, cmap) in zip(axes.flat, panels):
        if cmap is None:
            axis.imshow(pixels, interpolation="nearest")
        else:
            axis.imshow(pixels, cmap=cmap, vmin=0, vmax=1,
                        interpolation="nearest")
        axis.set_title(title, fontsize=9)
        axis.set_axis_off()
    axes.flat[-1].set_axis_off()
    fig.suptitle("Cosine distance maps (each heatmap independently normalized to [0,1])", fontsize=11)
    fig.savefig(directory / "comparison.png", dpi=115)
    plt.close(fig)


def save_curves(history, directory):
    directory = Path(directory)
    epochs = [row["epoch"] for row in history]
    names = ("loss", *LOSS_NAMES)
    columns = (len(names) + 1) // 2
    fig, axes = plt.subplots(2, columns, figsize=(13, 7), layout="constrained")
    for axis, name in zip(axes.flat, names):
        for split in ("train", "val"):
            axis.plot(epochs, [row[f"{split}/{name}"] for row in history], label=split)
        axis.set_title(name.replace("_", " "))
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.2)
        axis.legend()
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    fig.savefig(directory / "loss_curves.png", dpi=140)
    plt.close(fig)
