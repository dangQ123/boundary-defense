"""Shared encoder, clean reference and auxiliary RGB decoder."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .preprocess import gaussian_laplacian_sharpen


MODEL_VERSION = "boundary_autoencoder_v1"


@dataclass(frozen=True)
class ModelConfig:
    patch_size: int = 16
    token_dim: int = 256
    base_channels: int = 32
    gaussian_sigma: float = 0.5
    laplacian_alpha: float = 0.5
    model_version: str = MODEL_VERSION

    def __post_init__(self):
        if min(self.patch_size, self.token_dim, self.base_channels) < 1:
            raise ValueError("Model dimensions must be positive")
        if not all(math.isfinite(v) and v >= 0 for v in
                   (self.gaussian_sigma, self.laplacian_alpha)):
            raise ValueError("Enhancement parameters must be finite and nonnegative")
        if self.model_version != MODEL_VERSION:
            raise ValueError("Unsupported model version")


class ConvBNAct(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DSBlock(nn.Module):
    def __init__(self, c1, c2, s=1):
        super().__init__()
        self.dw = ConvBNAct(c1, c1, s=s, g=c1)
        self.pw = ConvBNAct(c1, c2, k=1)

    def forward(self, x):
        return self.pw(self.dw(x))


class BoundaryEncoder(nn.Module):
    """Accept raw RGB BCHW in [0,1]; enhancement is always applied internally."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c1 = self.config.base_channels
        c2, c3, c4 = c1 * 2, c1 * 4, c1 * 8
        self.stem = nn.Sequential(ConvBNAct(3, c1), ConvBNAct(c1, c1))
        self.down1 = nn.Sequential(DSBlock(c1, c2, s=2), ConvBNAct(c2, c2))
        self.down2 = nn.Sequential(DSBlock(c2, c3, s=2), ConvBNAct(c3, c3))
        self.down3 = nn.Sequential(DSBlock(c3, c4, s=2), ConvBNAct(c4, c4), ConvBNAct(c4, c4))
        self.token_head = nn.Sequential(ConvBNAct(c4, c4), nn.Conv2d(c4, self.config.token_dim, 1))
        self.clean_reference = nn.Parameter(torch.randn(self.config.token_dim) * 0.02)

        dec = c3
        self.top = ConvBNAct(c4, dec, k=1)
        self.lat3 = ConvBNAct(c3, dec, k=1)
        self.lat2 = ConvBNAct(c2, dec, k=1)
        self.lat1 = ConvBNAct(c1, dec, k=1)
        self.refine3 = ConvBNAct(dec, dec)
        self.refine2 = ConvBNAct(dec, dec)
        self.refine1 = nn.Sequential(ConvBNAct(dec, dec), ConvBNAct(dec, dec // 2))
        self.out_head = nn.Sequential(nn.Conv2d(dec // 2, 3, kernel_size=3, padding=1), nn.Sigmoid())

    @property
    def patch_size(self):
        return self.config.patch_size

    def enhance(self, x):
        # Enhancement is computed in FP32, including under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return gaussian_laplacian_sharpen(x.float(), self.config.gaussian_sigma,
                                             self.config.laplacian_alpha)

    def decode(self, f1, f2, f3, f4):
        y = self.top(f4)
        y = self.refine3(F.interpolate(y, size=f3.shape[-2:], mode="bilinear",
                                       align_corners=False) + self.lat3(f3))
        y = self.refine2(F.interpolate(y, size=f2.shape[-2:], mode="bilinear",
                                       align_corners=False) + self.lat2(f2))
        y = self.refine1(F.interpolate(y, size=f1.shape[-2:], mode="bilinear",
                                       align_corners=False) + self.lat1(f1))
        return self.out_head(y)

    def forward(self, x, *, reconstruct=False):
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 1:
            raise ValueError("Expected nonempty RGB BCHW")
        h, w = x.shape[-2:]
        if h % self.patch_size or w % self.patch_size:
            raise ValueError("Input dimensions must be divisible by patch_size; use locate() for arbitrary images")
        enhanced = self.enhance(x)
        f1 = self.stem(enhanced)
        f2 = self.down1(f1)
        f3 = self.down2(f2)
        f4 = self.down3(f3)
        token_grid = self.token_head(F.adaptive_avg_pool2d(f4, (h // self.patch_size, w // self.patch_size)))
        # Distance/loss calculations stay in FP32 for stable cosine gradients.
        with torch.autocast(device_type=x.device.type, enabled=False):
            tokens = F.normalize(token_grid.float().flatten(2).transpose(1, 2), dim=-1)
            reference = F.normalize(self.clean_reference.float(), dim=0)
            distance = (1 - (tokens * reference).sum(-1).clamp(-1, 1)).clamp_min(0)
        result = {
            "tokens": tokens,
            "token_grid": tokens.transpose(1, 2).reshape(token_grid.shape),
            "clean_dist_grid": distance.reshape(x.shape[0], 1, *token_grid.shape[-2:]),
            "enhanced": enhanced,
        }
        if reconstruct:
            result["recon"] = self.decode(f1, f2, f3, f4)
        return result


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint.get("model_config", {})
    version = config.get("model_version")
    if version != MODEL_VERSION:
        raise ValueError(f"Unsupported checkpoint version {version!r}. Train a {MODEL_VERSION} checkpoint.")
    model = BoundaryEncoder(ModelConfig(**config))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval(), checkpoint


def model_config(model):
    return asdict(model.config)
