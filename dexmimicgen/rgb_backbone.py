"""Official DexMimicGen visual backbone: per-view ResNet18(GN) + SpatialSoftmax(32 kp -> 64D) + CropRandomizer(84->76)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def _replace_bn_with_gn(module: nn.Module) -> nn.Module:
    """Recursively replace BatchNorm2d with GroupNorm (EMA-safe, zero eval batch-stat drift)."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = min(32, c)
            while c % g != 0:
                g //= 2
            setattr(module, name, nn.GroupNorm(g, c))
        else:
            _replace_bn_with_gn(child)
    return module


class SpatialSoftmax(nn.Module):
    """Spatial softmax keypoint extractor matching robomimic VisualCore."""

    def __init__(self, in_ch: int = 512, num_kp: int = 32, out_dim: int = 64):
        super().__init__()
        self.num_kp = num_kp
        self.kp_conv = nn.Conv2d(in_ch, num_kp, kernel_size=1)
        self.out_proj = nn.Sequential(
            nn.Linear(num_kp * 2, out_dim),
            nn.LayerNorm(out_dim),
        )
        self._grid_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_grid(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h, w, str(device))
        if key not in self._grid_cache:
            ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self._grid_cache[key] = (xx.reshape(1, 1, h * w), yy.reshape(1, 1, h * w))
        return self._grid_cache[key]

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (N, C, H, W)
        kp_logits = self.kp_conv(feat).float()
        n, k, h, w = kp_logits.shape
        attn = F.softmax(kp_logits.reshape(n, k, h * w), dim=-1)
        gx, gy = self._get_grid(h, w, feat.device)
        ex = (attn * gx).sum(dim=-1)  # (N, K)
        ey = (attn * gy).sum(dim=-1)  # (N, K)
        kp = torch.cat([ex, ey], dim=-1).to(feat.dtype)
        return self.out_proj(kp)


class ResNet18SpatialSoftmax(nn.Module):
    """Scratch ResNet18Conv (GroupNorm) + SpatialSoftmax(32 kp -> 64D)."""

    def __init__(self, out_dim: int = 64, num_kp: int = 32):
        super().__init__()
        base = resnet18(weights=None)
        _replace_bn_with_gn(base)
        self.stem = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )
        self.pool = SpatialSoftmax(in_ch=512, num_kp=num_kp, out_dim=out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 3, H, W) normalized to [-1, 1]
        return self.pool(self.stem(x))


class CropRandomizer(nn.Module):
    """Temporally consistent CropRandomizer (84->76): random per (B, V) in train, center crop in eval."""

    def __init__(self, crop_h: int = 76, crop_w: int = 76):
        super().__init__()
        self.crop_h = crop_h
        self.crop_w = crop_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, V, C, H, W)
        b, t, v, c, h, w = x.shape
        if h == self.crop_h and w == self.crop_w:
            return x
        dh = h - self.crop_h
        dw = w - self.crop_w
        if (not self.training) or (dh == 0 and dw == 0):
            y0 = dh // 2
            x0 = dw // 2
            return x[:, :, :, :, y0 : y0 + self.crop_h, x0 : x0 + self.crop_w]

        # Sample one crop (y0, x0) per (b, v) and apply consistently across time T
        y0 = torch.randint(0, dh + 1, (b, v)).tolist()
        x0 = torch.randint(0, dw + 1, (b, v)).tolist()
        out = x.new_empty((b, t, v, c, self.crop_h, self.crop_w))
        for bi in range(b):
            for vi in range(v):
                yi = y0[bi][vi]
                xi = x0[bi][vi]
                out[bi, :, vi] = x[bi, :, vi, :, yi : yi + self.crop_h, xi : xi + self.crop_w]
        return out


class MultiViewResNet18Encoder(nn.Module):
    """Independent ResNet18(GN)+SpatialSoftmax per camera view -> (B, T, V * 64)."""

    def __init__(self, num_views: int, out_dim_per_view: int = 64, num_kp: int = 32, crop_size: int = 76):
        super().__init__()
        self.num_views = num_views
        self.out_dim_per_view = out_dim_per_view
        self.out_dim = num_views * out_dim_per_view
        self.crop = CropRandomizer(crop_h=crop_size, crop_w=crop_size)
        self.backbones = nn.ModuleList(
            [ResNet18SpatialSoftmax(out_dim=out_dim_per_view, num_kp=num_kp) for _ in range(num_views)]
        )

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        # imgs: (B, T, V, H, W, 3) uint8 or float32
        x = imgs
        if x.dtype == torch.uint8:
            x = x.to(dtype=torch.float32) / 127.5 - 1.0
        elif x.max().detach() > 1.5:
            x = x / 127.5 - 1.0
        x = x.permute(0, 1, 2, 5, 3, 4).contiguous()  # (B, T, V, 3, H, W)
        x = self.crop(x)
        b, t, v, c, h, w = x.shape
        feats = []
        for vi in range(self.num_views):
            xv = x[:, :, vi].reshape(b * t, c, h, w)
            fv = self.backbones[vi](xv).reshape(b, t, self.out_dim_per_view)
            feats.append(fv)
        return torch.cat(feats, dim=-1)

    def encode_seq_and_targets(
        self,
        imgs_seq: torch.Tensor,
        imgs_extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Crop seq and target frames ONCE together so both share identical (y0, x0) per (b, v).

        Encodes imgs_seq with gradients and imgs_extra under torch.no_grad() (zero target grad & activation RAM).
        """
        t_seq = imgs_seq.shape[1]
        all_imgs = torch.cat([imgs_seq, imgs_extra], dim=1)
        x = all_imgs
        if x.dtype == torch.uint8:
            x = x.to(dtype=torch.float32) / 127.5 - 1.0
        elif x.max().detach() > 1.5:
            x = x / 127.5 - 1.0
        x = x.permute(0, 1, 2, 5, 3, 4).contiguous()  # (B, T+K, V, 3, H, W)
        x = self.crop(x)

        x_seq = x[:, :t_seq]
        x_ext = x[:, t_seq:]
        b, _, v, c, h, w = x.shape
        k_ext = x_ext.shape[1]

        seq_feats = []
        ext_feats = []
        for vi in range(self.num_views):
            xv = x_seq[:, :, vi].reshape(b * t_seq, c, h, w)
            seq_feats.append(self.backbones[vi](xv).reshape(b, t_seq, self.out_dim_per_view))
        with torch.no_grad():
            for vi in range(self.num_views):
                xe = x_ext[:, :, vi].reshape(b * k_ext, c, h, w)
                ext_feats.append(self.backbones[vi](xe).reshape(b, k_ext, self.out_dim_per_view))
        return torch.cat(seq_feats, dim=-1), torch.cat(ext_feats, dim=-1)
