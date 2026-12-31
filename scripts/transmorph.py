"""3D TransMorph registration network (Chen et al., Medical Image Analysis 2022).

Faithful PyTorch implementation with:
  - 3D Swin-Transformer encoder (4 stages, shifted-window multi-head self-attention,
    relative position bias, automatic spatial padding for arbitrary 3D input shapes)
  - Full-resolution & half-resolution convolutional skip branches
  - Convolutional U-Net decoder + small-init 3-channel registration head
  - Output: backward dense displacement field u of shape (B, 3, X, Y, Z) in voxel units,
    matching the exact convention of LapIRN and VoxelMorph in this repository.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.layers import DropPath, trunc_normal_


def window_partition_3d(x: torch.Tensor, window_size: Tuple[int, int, int]) -> torch.Tensor:
    B, H, W, L, C = x.shape
    wh, ww, wl = window_size
    x = x.view(B, H // wh, wh, W // ww, ww, L // wl, wl, C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wh * ww * wl, C)
    return windows


def window_reverse_3d(windows: torch.Tensor, window_size: Tuple[int, int, int], H: int, W: int, L: int) -> torch.Tensor:
    wh, ww, wl = window_size
    B = int(windows.shape[0] / (H * W * L / (wh * ww * wl)))
    x = windows.view(B, H // wh, W // ww, L // wl, wh, ww, wl, -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, H, W, L, -1)
    return x


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class WindowAttention3D(nn.Module):
    def __init__(self, dim: int, window_size: Tuple[int, int, int], num_heads: int,
                 qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        wh, ww, wl = window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * wh - 1) * (2 * ww - 1) * (2 * wl - 1), num_heads)
        )
        coords_h = torch.arange(wh)
        coords_w = torch.arange(ww)
        coords_l = torch.arange(wl)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, coords_l, indexing="ij"))
        coords_flat = torch.flatten(coords, 1)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += wh - 1
        rel[:, :, 1] += ww - 1
        rel[:, :, 2] += wl - 1
        rel[:, :, 0] *= (2 * ww - 1) * (2 * wl - 1)
        rel[:, :, 1] *= (2 * wl - 1)
        rel_idx = rel.sum(-1)
        self.register_buffer("relative_position_index", rel_idx)
        trunc_normal_(self.relative_position_bias_table, std=0.02)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        rel_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            N, N, -1
        ).permute(2, 0, 1).contiguous()
        attn = attn + rel_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.attn_drop(F.softmax(attn, dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


class SwinTransformerBlock3D(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: Tuple[int, int, int] = (4, 4, 4),
                 shift_size: Tuple[int, int, int] = (0, 0, 0), mlp_ratio: float = 4.0,
                 drop: float = 0.0, attn_drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(dim, window_size, num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor, mask_matrix: torch.Tensor = None) -> torch.Tensor:
        B, H, W, L, C = x.shape
        wh, ww, wl = self.window_size
        sh, sw, sl = self.shift_size

        shortcut = x
        x = self.norm1(x)

        pad_l = (wl - L % wl) % wl
        pad_w = (ww - W % ww) % ww
        pad_h = (wh - H % wh) % wh
        if pad_h > 0 or pad_w > 0 or pad_l > 0:
            x = F.pad(x, (0, 0, 0, pad_l, 0, pad_w, 0, pad_h))
        _, Hp, Wp, Lp, _ = x.shape

        if sh > 0 or sw > 0 or sl > 0:
            shifted_x = torch.roll(x, shifts=(-sh, -sw, -sl), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        x_win = window_partition_3d(shifted_x, self.window_size)
        attn_win = self.attn(x_win, mask=attn_mask)
        shifted_x = window_reverse_3d(attn_win, self.window_size, Hp, Wp, Lp)

        if sh > 0 or sw > 0 or sl > 0:
            x = torch.roll(shifted_x, shifts=(sh, sw, sl), dims=(1, 2, 3))
        else:
            x = shifted_x

        if pad_h > 0 or pad_w > 0 or pad_l > 0:
            x = x[:, :H, :W, :L, :].contiguous()

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchMerging3D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(8 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, L, C = x.shape
        pad_h, pad_w, pad_l = H % 2, W % 2, L % 2
        if pad_h or pad_w or pad_l:
            x = F.pad(x, (0, 0, 0, pad_l, 0, pad_w, 0, pad_h))
        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 0::2, 0::2, 1::2, :]
        x4 = x[:, 1::2, 1::2, 0::2, :]
        x5 = x[:, 0::2, 1::2, 1::2, :]
        x6 = x[:, 1::2, 0::2, 1::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], dim=-1)
        return self.reduction(self.norm(x))


class BasicLayer3D(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: Tuple[int, int, int],
                 drop_path: list, downsample: bool = True, use_checkpoint: bool = False):
        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(w // 2 for w in window_size)
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=(0, 0, 0) if (i % 2 == 0) else self.shift_size,
                drop_path=drop_path[i],
            )
            for i in range(depth)
        ])
        self.downsample = PatchMerging3D(dim) if downsample else None

    def _make_mask(self, Hp: int, Wp: int, Lp: int, device: torch.device) -> torch.Tensor:
        wh, ww, wl = self.window_size
        sh, sw, sl = self.shift_size
        img_mask = torch.zeros((1, Hp, Wp, Lp, 1), device=device)
        h_slices = (slice(0, -wh), slice(-wh, -sh), slice(-sh, None))
        w_slices = (slice(0, -ww), slice(-ww, -sw), slice(-sw, None))
        l_slices = (slice(0, -wl), slice(-wl, -sl), slice(-sl, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                for l in l_slices:
                    img_mask[:, h, w, l, :] = cnt
                    cnt += 1
        mask_win = window_partition_3d(img_mask, self.window_size).squeeze(-1)
        attn_mask = mask_win.unsqueeze(1) - mask_win.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, W, L, C = x.shape
        wh, ww, wl = self.window_size
        Hp = int((H + wh - 1) // wh) * wh
        Wp = int((W + ww - 1) // ww) * ww
        Lp = int((L + wl - 1) // wl) * wl
        attn_mask = self._make_mask(Hp, Wp, Lp, x.device)
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(blk, x, attn_mask, use_reentrant=False)
            else:
                x = blk(x, attn_mask)
        x_out = x
        if self.downsample is not None:
            x = self.downsample(x)
        return x_out, x


class Conv3dReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__(
            nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )


class DecoderBlock3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = Conv3dReLU(in_ch + skip_ch, out_ch)
        self.conv2 = Conv3dReLU(out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class TransMorph3D(nn.Module):
    """3D TransMorph (Chen et al., MedIA 2022) producing dense full-res voxel DVF (B, 3, X, Y, Z)."""

    def __init__(
        self,
        in_channels: int = 2,
        embed_dim: int = 48,
        depths: Tuple[int, int, int, int] = (2, 2, 4, 2),
        num_heads: Tuple[int, int, int, int] = (4, 4, 8, 8),
        window_size: Tuple[int, int, int] = (4, 4, 4),
        reg_head_chan: int = 16,
        drop_path_rate: float = 0.1,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Full-res and half-res convolutional skip encoders (as in official TransMorph)
        self.c1 = Conv3dReLU(in_channels, reg_head_chan, 3, 1, 1)
        self.c2 = Conv3dReLU(reg_head_chan, embed_dim // 2, 3, 2, 1)  # /2

        # Patch embedding /4 for 3D Swin-Transformer encoder
        self.patch_embed = nn.Conv3d(in_channels, embed_dim, kernel_size=4, stride=4)
        self.patch_norm = nn.LayerNorm(embed_dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        cur = 0
        for i_layer, depth in enumerate(depths):
            dim = embed_dim * (2 ** i_layer)
            self.layers.append(
                BasicLayer3D(
                    dim=dim,
                    depth=depth,
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    drop_path=dpr[cur:cur + depth],
                    downsample=(i_layer < len(depths) - 1),
                    use_checkpoint=use_checkpoint,
                )
            )
            self.norms.append(nn.LayerNorm(dim))
            cur += depth

        # Decoder: /32 -> /16 -> /8 -> /4 -> /2 -> /1
        d = embed_dim
        self.up1 = DecoderBlock3D(d * 8, d * 4, d * 4)       # /16
        self.up2 = DecoderBlock3D(d * 4, d * 2, d * 2)       # /8
        self.up3 = DecoderBlock3D(d * 2, d, d)               # /4
        self.up4 = DecoderBlock3D(d, d // 2, d // 2)         # /2
        self.up5 = DecoderBlock3D(d // 2, reg_head_chan, reg_head_chan)  # /1

        self.reg_head = nn.Conv3d(reg_head_chan, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.reg_head.weight, mean=0.0, std=1e-5)
        nn.init.zeros_(self.reg_head.bias)

    def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        x_in = torch.cat([moving, fixed], dim=1)
        orig_shape = x_in.shape[2:]

        # Fine conv skip features
        s1 = self.c1(x_in)  # /1
        s2 = self.c2(s1)    # /2

        # Pad input to multiple of 4 for patch_embed
        px = (4 - orig_shape[0] % 4) % 4
        py = (4 - orig_shape[1] % 4) % 4
        pz = (4 - orig_shape[2] % 4) % 4
        x_pad = F.pad(x_in, (0, pz, 0, py, 0, px)) if (px or py or pz) else x_in

        x = self.patch_embed(x_pad)  # (B, C, H/4, W/4, L/4)
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        x = self.patch_norm(x)

        feats = []
        for layer, norm in zip(self.layers, self.norms):
            x_out, x = layer(x)
            x_out = norm(x_out).permute(0, 4, 1, 2, 3).contiguous()
            feats.append(x_out)

        # feats: [/4 (d), /8 (2d), /16 (4d), /32 (8d)]
        y = self.up1(feats[3], feats[2])
        y = self.up2(y, feats[1])
        y = self.up3(y, feats[0])
        y = self.up4(y, s2)
        y = self.up5(y, s1)
        flow = self.reg_head(y)
        if flow.shape[2:] != orig_shape:
            flow = F.interpolate(flow, size=orig_shape, mode="trilinear", align_corners=False)
        return flow
