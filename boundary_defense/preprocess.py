"""Gaussian smoothing followed by four-neighbor Laplacian sharpening."""
import math
import torch
import torch.nn.functional as F

EPS = 1e-8

def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply a per-channel Gaussian blur while retaining BCHW shape and tensor device."""
    if sigma <= 1e-12:
        return x
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    kernel_size = 2 * radius + 1
    coordinate = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel_1d = torch.exp(-0.5 * (coordinate / float(sigma)).square())
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(EPS)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel = kernel_2d.expand(x.size(1), 1, kernel_size, kernel_size).contiguous()
    padding_mode = "reflect" if x.size(-2) > radius and x.size(-1) > radius else "replicate"
    padded = F.pad(x, (radius, radius, radius, radius), mode=padding_mode)
    return F.conv2d(padded, kernel, groups=x.size(1))


def _laplacian_sharpen(blurred: torch.Tensor, laplacian_alpha: float) -> torch.Tensor:
    """Sharpen a BCHW image with a four-neighbor Laplacian and clip to RGB range."""
    alpha = float(laplacian_alpha)
    if alpha < 0.0:
        raise ValueError("laplacian_alpha must be non-negative")
    if blurred.ndim != 4:
        raise ValueError(f"Expected BCHW tensor, got {tuple(blurred.shape)}")
    laplacian_kernel = blurred.new_tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]
    ).view(1, 1, 3, 3)
    kernel = laplacian_kernel.expand(blurred.size(1), 1, 3, 3).contiguous()
    padding_mode = "reflect" if blurred.size(-2) > 1 and blurred.size(-1) > 1 else "replicate"
    laplacian = F.conv2d(F.pad(blurred, (1, 1, 1, 1), mode=padding_mode), kernel, groups=blurred.size(1))
    return (blurred - alpha * laplacian).clamp(0.0, 1.0)


def gaussian_laplacian_sharpen(
    x: torch.Tensor,
    gaussian_sigma: float = 0.5,
    laplacian_alpha: float = 0.5,
) -> torch.Tensor:
    """Apply ``clip(G_sigma(x) - alpha * Delta_4(G_sigma(x)), 0, 1)``."""
    if x.ndim != 4:
        raise ValueError(f"Expected BCHW tensor, got {tuple(x.shape)}")
    sigma = float(gaussian_sigma)
    if sigma < 0.0:
        raise ValueError("gaussian_sigma must be non-negative")
    return _laplacian_sharpen(_gaussian_blur(x, sigma), laplacian_alpha)
