"""Mixed-coverage labels and the four boundary-aware training losses."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


CLEAN, BOUNDARY, PATCH = 0, 1, 2
CLASS_NAMES = ("clean", "boundary", "patch")
REFERENCE_LOSSES = ("boundary_reference", "patch_reference", "clean_reference")
LOSS_NAMES = (*REFERENCE_LOSSES, "reconstruction")
RECONSTRUCTION_REGIONS = ("background_mse", "patch_l1")


@dataclass(frozen=True)
class LossConfig:
    patch_margin: float = 0.2
    boundary_reference_weight: float = 1.0
    patch_reference_weight: float = 1.0
    clean_reference_weight: float = 1.0
    reconstruction_weight: float = 1.0

    def __post_init__(self):
        if not 0 <= self.patch_margin <= 2:
            raise ValueError("The cosine-distance margin must be in [0, 2]")
        for name in LOSS_NAMES:
            weight = getattr(self, name + "_weight")
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"{name} weight must be finite and nonnegative")

    def total(self, terms):
        return sum(terms[name] * getattr(self, name + "_weight") for name in LOSS_NAMES)


def block_labels(mask, patch_size=16):
    """Label blocks by zero, partial, or full coverage of the binary support."""
    if mask.ndim != 4 or mask.shape[1] != 1 or min(mask.shape[-2:]) < 1:
        raise ValueError("Expected a nonempty B1HW support mask")
    if patch_size < 1 or any(size % patch_size for size in mask.shape[-2:]):
        raise ValueError("Mask dimensions must be divisible by a positive block size")
    count = F.avg_pool2d((mask >= 0.5).float(), patch_size, patch_size, divisor_override=1)[:, 0]
    labels = torch.full_like(count, BOUNDARY, dtype=torch.long)
    labels[count == 0] = CLEAN
    labels[count == patch_size ** 2] = PATCH
    return labels


def compute_losses(outputs, labels, clean, mask, config):
    """Return the weighted objective and additive statistics for epoch reporting."""
    distances = outputs["clean_dist_grid"][:, 0].float()
    if distances.shape != labels.shape:
        raise ValueError("Labels must match the BHW distance grid")
    if outputs["recon"].shape != clean.shape or mask.shape != clean[:, :1].shape:
        raise ValueError("Reconstruction, target and support mask must share image dimensions")

    stats = {}
    terms = {}
    contributions = (2 - distances, F.relu(config.patch_margin - distances), distances)
    for label, name, values in zip((BOUNDARY, PATCH, CLEAN), REFERENCE_LOSSES, contributions):
        selected = labels == label
        count = selected.sum(dim=(1, 2))
        per_image = torch.where(selected, values, 0).sum(dim=(1, 2)) / count.clamp_min(1)
        summed = per_image.sum()
        valid = (count > 0).sum()
        terms[name] = summed / valid.clamp_min(1)
        stats[name + "_sum"] = summed
        stats[name + "_valid_images"] = valid
        stats[CLASS_NAMES[label] + "_blocks"] = count.sum()

    error = outputs["recon"].float() - clean.float()
    covered = mask >= 0.5
    reconstruction = []
    region_values = (error.square().mean(dim=1, keepdim=True), error.abs().mean(dim=1, keepdim=True))
    for name, selected, values in zip(RECONSTRUCTION_REGIONS, (~covered, covered), region_values):
        summed = torch.where(selected, values, 0).sum()
        count = selected.sum()
        reconstruction.append(summed / count.clamp_min(1))
        stats[name + "_sum"] = summed
        stats[name + "_pixels"] = count

    terms["reconstruction"] = sum(reconstruction)
    totals = torch.stack([value.detach().double() for value in stats.values()]).cpu().tolist()
    return config.total(terms), dict(zip(stats, totals))
