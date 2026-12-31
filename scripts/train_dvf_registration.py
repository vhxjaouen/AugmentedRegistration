# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Train a supervised deformable registration network (MONAI VoxelMorph) for the downstream task.

Supports the paper ablation with one script:
- --data_mode pseudo:    real INSP/EXP pairs + registration pseudo-gt DVFs (noisy gt baseline)
- --data_mode synthetic: generated (moving, fixed, DVF) triplets from the joint CT+DVF model
- --dvf_weight 0:        pure unsupervised NCC baseline (no DVF supervision)

Volumes are resampled by --resample_factor (default 0.5) for memory; displacement fields are
given in voxel units of the working grid, so they scale with the factor.

All displacement fields use backward-mapping semantics on the fixed grid: fixed(x) ~ moving(x + u(x)).
"""

import argparse
import itertools
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import LocalNormalizedCrossCorrelationLoss
from monai.networks.blocks import Warp
from monai.networks.nets import VoxelMorph
from scipy.ndimage import map_coordinates
from torch.amp import GradScaler, autocast

from scripts.diff_model_setting import setup_logging


class SafeLNCC3D(torch.nn.Module):
    """Numerically safe 3D Local Normalized Cross-Correlation loss (3x3x3 rectangular window),
    mathematically identical to MONAI's LocalNormalizedCrossCorrelationLoss(spatial_dims=3)
    but clamping local variances >= 0 and squared correlation to [0, 1] so flat background
    patches can never trigger float-cancellation blow-ups (ncc = -27 / -31)."""

    def __init__(self, win: int = 3, eps: float = 1e-5):
        super().__init__()
        self.win = win
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        w = self.win
        pad = w // 2
        I, J = pred.float(), target.float()
        I_mean = F.avg_pool3d(I, w, stride=1, padding=pad)
        J_mean = F.avg_pool3d(J, w, stride=1, padding=pad)
        I2_mean = F.avg_pool3d(I * I, w, stride=1, padding=pad)
        J2_mean = F.avg_pool3d(J * J, w, stride=1, padding=pad)
        IJ_mean = F.avg_pool3d(I * J, w, stride=1, padding=pad)
        cross = IJ_mean - I_mean * J_mean
        I_var = (I2_mean - I_mean * I_mean).clamp_min(0.0)
        J_var = (J2_mean - J_mean * J_mean).clamp_min(0.0)
        cc = (cross * cross) / (I_var * J_var + self.eps)
        return -cc.clamp(0.0, 1.0).mean()


class PairDataset(torch.utils.data.Dataset):
    """Loads (moving, fixed, dvf-voxel) triplets from real pseudo-gt pairs or synthetic triplets."""

    def __init__(
        self,
        data_mode: str,
        items: list[dict],
        resample_factor: float,
        limit: int | None = None,
        augment: bool = False,
        ram_cache: bool = False,
    ):
        self.mode = data_mode
        self.factor = resample_factor
        self.items = items
        self.augment = augment
        self.ram_cache = ram_cache
        self.spacing_mm = 1.5
        self._cache: dict = {}
        if limit:
            self.items = self.items[:limit]

    def __len__(self):
        return len(self.items)

    def _load_triplet(self, moving_path: str, fixed_path: str, dvf_path: str, dvf_mm_to_voxel: float | None):
        key = (moving_path, fixed_path, dvf_path, self.factor)
        if self.ram_cache and key in self._cache:
            return self._cache[key]
        moving = np.asarray(nib.load(moving_path).dataobj, dtype=np.float32)
        fixed = np.asarray(nib.load(fixed_path).dataobj, dtype=np.float32)
        self.spacing_mm = float(np.mean(nib.load(fixed_path).header.get_zooms()[:3]))
        # window to [0,1] for cross-arm consistency (synthetic arms produce windowed volumes)
        moving = np.clip((moving + 1000.0) / 2000.0, 0.0, 1.0)
        fixed = np.clip((fixed + 1000.0) / 2000.0, 0.0, 1.0)
        dvf = np.asarray(nib.load(dvf_path).dataobj, dtype=np.float32)
        if dvf_mm_to_voxel:  # dvf stored in mm -> voxel units. Truthy check: False means
            # voxel-stored (no conversion). NOTE: the historical factory pools stored
            # mm-stored fields under dvf_in_mm=False and relied on the old `is not None`
            # check (which converted on False); those pools must now be marked True.
            spacing = np.asarray(nib.load(fixed_path).header.get_zooms()[:3], dtype=np.float32)
            dvf = dvf / spacing[None, None, None, :]
        if self.factor != 1.0:
            orig_shape = dvf.shape[:3]
            shape = [int(round(s * self.factor)) for s in orig_shape]
            moving = F.interpolate(torch.from_numpy(moving)[None, None], size=shape, mode="trilinear", align_corners=True).squeeze().numpy()
            fixed = F.interpolate(torch.from_numpy(fixed)[None, None], size=shape, mode="trilinear", align_corners=True).squeeze().numpy()
            # resampled-grid displacement: u_new(i) = f * u_orig(i / f)
            gz, gy, gx = np.meshgrid(
                *[np.linspace(0, s - 1, sn) for s, sn in zip(orig_shape, shape)],
                indexing="ij",
            )
            u = [map_coordinates(dvf[..., i], [gz, gy, gx], order=1, mode="nearest") * self.factor for i in range(3)]
            dvf = np.stack(u, axis=-1).astype(np.float32)
        if self.ram_cache:
            # store windowed fp16 volumes + fp32 field: ~15 GB for 157 full-res cases
            self._cache[key] = (moving.astype(np.float16), fixed.astype(np.float16), dvf)
            return moving.astype(np.float16), fixed.astype(np.float16), dvf
        return moving, fixed, dvf

    def __getitem__(self, idx: int):
        item = self.items[idx]
        if self.mode == "synthetic":
            moving, fixed, dvf = self._load_triplet(item["moving"], item["fixed"], item["dvf"], dvf_mm_to_voxel=item.get("dvf_in_mm", True))
        else:  # pseudo: real L2R pairs, dvf stored in voxel units
            moving, fixed, dvf = self._load_triplet(item["moving"], item["fixed"], item["dvf"], dvf_mm_to_voxel=None)
        a = item.get("amplify_alpha", 1.0)
        if a != 1.0:  # amplitude-extrapolated supervision: label = alpha * u (voxel units)
            dvf = dvf * a
        scl = item.get("dvf_scale")
        if scl is not None:  # stored-scaled labels (e.g. int16 x100)
            dvf = dvf * scl
        moving, fixed, dvf = self._augment(moving, fixed, dvf)
        return {
            "moving": moving.astype(np.float32)[None],
            "fixed": fixed.astype(np.float32)[None],
            "dvf": dvf.transpose(3, 0, 1, 2).astype(np.float32),  # (3, X, Y, Z) channels first
        }

    def _augment(self, moving, fixed, dvf):
        """Random left-right / anterior-posterior flips. dvf is channels-last (X,Y,Z,3):
        flipping axis k negates displacement component k."""
        if not self.augment:
            return moving, fixed, dvf
        for axis in (0, 1):
            if np.random.rand() < 0.5:
                moving = np.flip(moving, axis=axis).copy()
                fixed = np.flip(fixed, axis=axis).copy()
                dvf = np.flip(dvf, axis=axis).copy()
                dvf[..., axis] *= -1.0
        return moving, fixed, dvf


def build_data_list(args: argparse.Namespace) -> dict:
    """Returns {"training": [...], "validation": [...]} with moving/fixed/dvf paths."""
    # TRE-test cases are held out from every arm's training data
    tre_test = set()
    if Path(args.splits).exists():
        tre_test = set(json.load(open(args.splits))["tre_test"])

    def case_of(path: str) -> str:
        return "_".join(Path(path).name.split("_")[:2])

    if args.data_mode == "synthetic":
        with open(args.synthetic_list) as f:
            lst = json.load(f)
        if isinstance(lst, dict):  # {"training": [...], "validation": [...]}
            train_raw, val_raw = lst.get("training", []), lst.get("validation", [])
        else:
            train_raw, val_raw = lst, []

        def resolve(raw):
            base = Path(args.synthetic_dir)
            out = []
            for it in raw:
                it = dict(it)
                if case_of(it["fixed"]) in tre_test:
                    continue  # anchored triplets must not use TRE-test anatomy
                for k in ("moving", "fixed", "dvf"):
                    # resolve robustly: absolute paths as-is; otherwise try the raw path,
                    # then base-relative (entries may or may not include the base dir)
                    p = Path(it[k])
                    if not p.is_absolute():
                        cand = base / p
                        if cand.exists():
                            p = cand
                    it[k] = str(p)
                out.append(it)
            return out

        resolved_train = resolve(train_raw)
        resolved_val = resolve(val_raw)
        if resolved_val:
            return {"training": resolved_train, "validation": resolved_val}
        # fall back to the real NLST validation pairs (cross-dataset transfer metric)
        pseudo_args = argparse.Namespace(**{**vars(args), "data_mode": "pseudo"})
        return {"training": resolved_train, "validation": build_data_list(pseudo_args)["validation"]}
    # pseudo: real pairs from the registration output dir
    cases = sorted({"_".join(p.name.split("_")[:2]) for p in Path(args.pseudo_dir).glob("*_INSP_DVF.nii.gz")})
    excluded = set(args.exclude.split(",")) if args.exclude else set()
    cases = [c for c in cases if c not in excluded and c not in tre_test]
    val_cases = set(cases[-args.num_val :])
    items = {"training": [], "validation": []}
    for c in cases:
        it = {
            "moving": str(Path(args.pseudo_dir) / f"{c}_INSP.nii.gz"),
            "fixed": str(Path(args.pseudo_dir) / f"{c}_EXP.nii.gz"),
            "dvf": str(Path(args.pseudo_dir) / f"{c}_INSP_DVF.nii.gz"),
        }
        items["validation" if c in val_cases else "training"].append(it)
    return items


class L2GradientLoss(torch.nn.Module):
    """Vanilla VoxelMorph/LapIRN smoothness: L2 of the spatial gradients of the field
    (component-separable, quadratic) --- the baseline regularizer that iso-TV is
    compared against. Quadratic penalties under-penalize large strains relative to
    small oscillations, so edges are smoothed rather than preserved."""

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        dx = u[:, :, 1:, :, :] - u[:, :, :-1, :, :]
        dy = u[:, :, :, 1:, :] - u[:, :, :, :-1, :]
        dz = u[:, :, :, :, 1:] - u[:, :, :, :, :-1]
        return dx.pow(2).mean() + dy.pow(2).mean() + dz.pow(2).mean()


class CharbonnierLoss(torch.nn.Module):
    """sqrt(diff^2 + eps^2): smooth L1 with error-proportional gradients.
    Large errors get pushed harder; already-correct voxels get vanishing
    gradients — gradient concentration that plain L1 lacks (constant
    gradient regardless of error magnitude)."""
    def __init__(self, eps=1.0):
        super().__init__()
        self.eps = eps
    def forward(self, u_pred, u_gt):
        diff = u_pred - u_gt
        return torch.sqrt(diff * diff + self.eps * self.eps).mean()


class CosineFieldLoss(torch.nn.Module):
    """1 - cosine similarity between the flattened predicted and gt fields.
    Direction-focused, scale-invariant: penalizes angular misalignment without
    penalizing magnitude differences (which the anisotropic voxel grid makes
    axis-dependent anyway)."""
    def forward(self, u_pred, u_gt):
        b = u_pred.shape[0]
        up = u_pred.reshape(b, -1)
        ug = u_gt.reshape(b, -1)
        cos = torch.nn.functional.cosine_similarity(up, ug, dim=1)
        return (1.0 - cos).mean()


class IsotropicTVLoss(torch.nn.Module):
    """Coupled isotropic total variation on displacement knots, with a Charbonnier
    (pseudo-Huber) smoothing for differentiability.

    Re-implementation of the regularization of pTVreg (Vishnevskiy et al., "Isotropic
    Total Variation Regularization of Displacements in Parametric Image Registration",
    IEEE TMI 2017, Eq. 10), self-contained: for a dense displacement field u, knots are
    obtained by average-pooling with stride `grid_spacing`; the penalty is

        mean_knots sqrt( sum_{c=1..3} sum_{axis} (Delta_axis k_c / grid_spacing)^2 + csqrt )

    where the sum couples the 3 displacement components and the 3 difference directions
    before a single sqrt (isotropic, edge-preserving: large strains are penalized
    sublinearly so sliding discontinuities survive), and `csqrt` inside the sqrt makes
    the penalty smooth at zero strain.
    """

    def __init__(self, grid_spacing: int = 4, csqrt: float = 5e-3, pool: bool = True):
        super().__init__()
        self.grid_spacing = grid_spacing
        self.csqrt = csqrt
        self.pool = pool

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        gs = self.grid_spacing
        knots = torch.nn.functional.avg_pool3d(u, kernel_size=gs) if self.pool else u  # (N, 3, Xk, Yk, Zk)
        # forward differences along each spatial axis, zero-padded to the knot shape
        dx = torch.nn.functional.pad(knots[:, :, :, :, 1:] - knots[:, :, :, :, :-1], (0, 1, 0, 0, 0, 0))
        dy = torch.nn.functional.pad(knots[:, :, :, 1:, :] - knots[:, :, :, :-1, :], (0, 0, 0, 1, 0, 0))
        dz = torch.nn.functional.pad(knots[:, :, 1:, :, :] - knots[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
        # (N, 3 components, 3 axes, Xk, Yk, Zk) -> coupled isotropic magnitude
        dk = torch.stack([dx, dy, dz], dim=2) / float(gs)
        return torch.mean(torch.sqrt(dk.pow(2).sum(dim=(1, 2)) + self.csqrt))


# LapIRN field channels are ordered (z, y, x) relative to our array axes (x, y, z);
# verified empirically: warping INSP with the teacher field through the LapIRN transform
# reproduces the teacher's warped image at NCC 1.0000 (see runs/logs, Phase-A LapIRN pilot).
LAPIRN_CH2AXIS = (2, 1, 0)


def our_to_lapirn_unit(u_voxel: torch.Tensor) -> torch.Tensor:
    """(N,3,X,Y,Z) voxel units, our axis order -> LapIRN normalized-unit field."""
    dims = torch.tensor(u_voxel.shape[2:], device=u_voxel.device, dtype=u_voxel.dtype)
    scale = ((dims - 1) / 2.0).view(1, 3, 1, 1, 1)
    out = torch.empty_like(u_voxel)
    for c, ax in enumerate(LAPIRN_CH2AXIS):
        out[:, c] = u_voxel[:, ax] / scale[0, ax]
    return out


def lapirn_unit_to_our(f_unit: torch.Tensor) -> torch.Tensor:
    dims = torch.tensor(f_unit.shape[2:], device=f_unit.device, dtype=f_unit.dtype)
    scale = ((dims - 1) / 2.0).view(1, 3, 1, 1, 1)
    out = torch.empty_like(f_unit)
    for c, ax in enumerate(LAPIRN_CH2AXIS):
        out[:, ax] = f_unit[:, c] * scale[0, ax]
    return out


def perlevel_tv_loss(out, stage: int, tv_dense, weight: float) -> torch.Tensor:
    """Scale-separated iso-TV for the LapIRN pyramid: iso-TV on each level's own
    displacement field at its native resolution (lvl1 @ /4, lvl2 @ /2, lvl3 @ full),
    instead of a single penalty on the composed field. Regularizes each scale's
    increment independently --- the pTVreg x LapIRN fusion."""
    idx = {0: [0], 1: [4, 3], 2: [4, 5, 3]}[stage]  # level fields in the train-mode tuple
    total = 0.0
    for i in idx:
        if i < len(out) and torch.is_tensor(out[i]) and out[i].dim() == 5:
            total = total + tv_dense(lapirn_unit_to_our(out[i]))
    return total * weight


def run_lapirn(args, train_items, val_items, device, logger):
    """Staged LapIRN training (3 conditional pyramid levels) with supervised field L1,
    LNCC, and pTVreg isotropic TV on the composed field. Follows the official 3-stage
    schedule (train new level per stage, freeze coarser levels) and the LapIRN_TV
    loss assembly (isoTV on the composed field, grad clip)."""
    import time

    from torch.utils.data import DataLoader

    from scripts.lapirn import (
        Miccai2020_LDR_laplacian_unit_disp_add_lvl1,
        Miccai2020_LDR_laplacian_unit_disp_add_lvl2,
        Miccai2020_LDR_laplacian_unit_disp_add_lvl3,
        set_device,
    )

    set_device(str(device))
    imgshape = tuple(int(s) for s in args.imgshape.split(","))
    s2 = tuple(s // 2 for s in imgshape)
    s4 = tuple(s // 4 for s in imgshape)
    logger.info(f"lapirn imgshape {imgshape}")
    train_ds = PairDataset(args.data_mode, train_items, args.resample_factor, args.limit_train, args.augment, args.ram_cache)
    val_ds = PairDataset("pseudo", val_items, args.resample_factor, ram_cache=args.ram_cache)
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.num_workers > 0,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=2)
    if args.ram_cache:
        t0 = time.time()
        for ds in [train_ds, val_ds]:
            for i in range(len(ds)):
                ds[i]
        logger.info(f"RAM cache built in {time.time() - t0:.0f}s")

    ncc_loss = SafeLNCC3D(win=getattr(args, "ncc_win", 3), eps=1e-5)
    if args.dvf_loss == "cosine":
        dvf_loss = CosineFieldLoss()
    elif args.dvf_loss == "charbonnier":
        dvf_loss = CharbonnierLoss(eps=1.0)
    else:
        dvf_loss = torch.nn.L1Loss()
    if args.tv_type == "l2":
        tv_loss = L2GradientLoss()
    else:
        tv_loss = IsotropicTVLoss(grid_spacing=1, csqrt=args.tv_csqrt, pool=False)
    tv_dense = IsotropicTVLoss(grid_spacing=1, csqrt=args.tv_csqrt, pool=False)
    warp_layer = Warp().to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    def gt_at(dvf_gt, shape):
        return torch.nn.functional.interpolate(dvf_gt, size=shape, mode="trilinear", align_corners=True)

    stage_iters = [int(s) for s in args.stage_iters.split(",")]
    assert len(stage_iters) == 3
    build = [
        lambda: Miccai2020_LDR_laplacian_unit_disp_add_lvl1(2, 3, args.start_channel, is_train=True, imgshape=s4),
        lambda prev: Miccai2020_LDR_laplacian_unit_disp_add_lvl2(2, 3, args.start_channel, is_train=True, imgshape=s2, model_lvl1=prev),
        lambda prev: Miccai2020_LDR_laplacian_unit_disp_add_lvl3(2, 3, args.start_channel, is_train=True, imgshape=imgshape, model_lvl2=prev),
    ]

    start_stage = max(1, args.start_stage)
    init_sd = None
    if args.init_lapirn_from:
        ckpt = torch.load(args.init_lapirn_from, map_location="cpu", weights_only=False)
        init_sd = ckpt["model_state_dict"]
        logger.info(f"resuming lapirn chain from {args.init_lapirn_from} (stage {start_stage})")

    if args.finetune_full and init_sd is not None:
        # joint finetuning: full pyramid at the target resolution, pretrained conv weights,
        # all levels trained jointly with per-level deep supervision
        m1 = build[0]()
        m2 = build[1](m1)
        model = build[2](m2)
        model.load_state_dict(init_sd, strict=True)
        model.to(device)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        n_iters = stage_iters[2]
        logger.info(f"lapirn joint finetune: {n_iters} iterations at imgshape {imgshape}")
        model.train()
        best_val = float("inf")
        it = 0
        while it < n_iters:
            for batch in train_loader:
                moving = batch["moving"].to(device)
                fixed = batch["fixed"].to(device)
                dvf_gt = batch["dvf"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=args.amp):
                    out = model(moving, fixed)
                f_composed, warped = out[0].float(), out[1].float()
                u_our = lapirn_unit_to_our(f_composed)
                loss_ncc = ncc_loss(warped, fixed)
                loss_dvf = dvf_loss(u_our, gt_at(dvf_gt, u_our.shape[2:]))
                loss_tv = tv_loss(u_our)
                loss = args.ncc_weight * loss_ncc + args.dvf_weight * loss_dvf + args.tv_weight * loss_tv
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
                scaler.step(optimizer)
                scaler.update()
                it += 1
                # val check INSIDE the batch loop: with batch_size 1, epochs are only
                # ~150 (NLST) or ~1000 (pools) iters; the old epoch-boundary check
                # fired vals only at LCM(150, val_iters) -> 3-13x sparser milestones
                # than requested (bug: 24k @ val_iters 2000 produced 4, not 12).
                if it % args.val_iters == 0:
                    break
            if it % args.val_iters == 0 or it >= n_iters:
                model.eval()
                val_metrics = {"ncc": 0.0, "dvf_err_mm": 0.0}
                spacing_mm = getattr(val_ds, "spacing_mm", 1.5)
                with torch.no_grad():
                    for batch in val_loader:
                        moving = batch["moving"].to(device)
                        fixed = batch["fixed"].to(device)
                        dvf_gt = batch["dvf"].to(device)
                        o = model(moving, fixed)
                        u_our = lapirn_unit_to_our(o[0])
                        u_full = torch.nn.functional.interpolate(u_our, size=imgshape, mode="trilinear", align_corners=True)
                        warped = warp_layer(moving, u_full)
                        val_metrics["ncc"] += ncc_loss(warped, fixed).item()
                        val_metrics["dvf_err_mm"] += (u_full - dvf_gt).abs().mean().item() * spacing_mm
                for k in val_metrics:
                    val_metrics[k] /= max(len(val_loader), 1)
                logger.info(f"finetune val @{it}: { ({k: round(v, 4) for k, v in val_metrics.items()}) }")
                # milestone snapshot: saved UNCONDITIONALLY. The surrogate (pseudo-gt-proxy
                # val) is unreliable late in training -- three replications show landmark
                # TRE improving while val saturates or degrades -- so late milestones must
                # exist to be TRE-arbitrated post hoc. Only TRE selects checkpoints.
                total = args.total_base + it
                ms_path = args.output.replace(".pt", f"_it{total}.pt")
                torch.save(
                    {
                        "epoch": 2,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "it": it,
                        "total_iters": total,
                        "arch": "lapirn",
                        "knot_spacing": args.knot_spacing,
                        "channels": args.channels,
                        "resample_factor": 1.0,
                        "imgshape": args.imgshape,
                        "args": vars(args),
                    },
                    ms_path,
                )
                if val_metrics["dvf_err_mm"] < best_val:
                    best_val = val_metrics["dvf_err_mm"]
                    torch.save(
                        {
                            "epoch": 2,
                            "model_state_dict": model.state_dict(),
                            "arch": "lapirn",
                            "knot_spacing": args.knot_spacing,
                            "channels": args.channels,
                            "resample_factor": 1.0,
                            "imgshape": args.imgshape,
                            "total_iters": total,
                            "args": vars(args),
                        },
                        args.output,
                    )
                    logger.info(f"new best val dvf_err {best_val:.4f} mm; saved {args.output}")
                model.train()
        logger.info(f"lapirn joint finetune done. best val dvf_err {best_val:.4f} mm -> {args.output}")
        return

    prev_model = None
    best_val = float("inf")
    global_step = 0
    for stage in range(start_stage - 1, 3):
        if init_sd is not None and stage == 2:
            # resume: rebuild the full pyramid chain and load the trained weights
            m1 = build[0]()
            m2 = build[1](m1)
            model = build[2](m2)
            model.load_state_dict(init_sd, strict=True)
            model.to(device)
            for p in itertools.chain(m1.parameters(), m2.parameters()):
                p.requires_grad = False
            init_sd = None
        else:
            model = build[stage](prev_model) if stage > 0 else build[0]()
            model.to(device)
            if stage > 0:
                # freeze the coarser levels (they are submodules of the new model)
                for p in prev_model.parameters():
                    p.requires_grad = False
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        n_iters = stage_iters[stage]
        logger.info(
            f"lapirn stage {stage + 1}/3: training {n_iters} iterations "
            f"({sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M trainable)"
        )
        model.train()
        t0, it, running = time.time(), 0, {"ncc": 0.0, "dvf": 0.0, "tv": 0.0}

        val_spacing = getattr(val_ds, "spacing_mm", 1.5)

        def validate_and_save(model, val_loader, warp_layer, ncc_loss, imgshape, device, logger, best_val, args, stage):
            model.eval()
            metrics = {"ncc": 0.0, "dvf_err_mm": 0.0}
            with torch.no_grad():
                for batch in val_loader:
                    moving = batch["moving"].to(device)
                    fixed = batch["fixed"].to(device)
                    dvf_gt = batch["dvf"].to(device)
                    out = model(moving, fixed)
                    u_our = lapirn_unit_to_our(out[0])
                    # upsample coarse-level fields to full res so validation is
                    # stage-comparable (always vs the full-resolution gt and warp)
                    u_full = torch.nn.functional.interpolate(u_our, size=imgshape, mode="trilinear", align_corners=True)
                    warped = warp_layer(moving, u_full)
                    metrics["ncc"] += ncc_loss(warped, fixed).item()
                    metrics["dvf_err_mm"] += (u_full - dvf_gt).abs().mean().item() * val_spacing
            for k in metrics:
                metrics[k] /= max(len(val_loader), 1)
            logger.info(f"stage {stage + 1} val @{it} iters: { ({k: round(v, 4) for k, v in metrics.items()}) }")
            # milestone snapshot: saved unconditionally so the TRE-vs-budget curve can be
            # measured on true milestone weights (TRE, not val, is the decision metric)
            ms_path = args.output.replace(".pt", f"_it{args.total_base + it}.pt")
            torch.save(
                {
                    "epoch": stage,
                    "model_state_dict": model.state_dict(),
                    "arch": "lapirn",
                    "knot_spacing": args.knot_spacing,
                    "channels": args.channels,
                    "resample_factor": 1.0,
                    "total_iters": args.total_base + it,
                    "args": vars(args),
                },
                ms_path,
            )
            if metrics["dvf_err_mm"] < best_val:
                best_val = metrics["dvf_err_mm"]
                torch.save(
                    {
                        "epoch": stage,
                        "model_state_dict": model.state_dict(),
                        "arch": "lapirn",
                        "knot_spacing": args.knot_spacing,
                        "channels": args.channels,
                        "resample_factor": 1.0,
                        "args": vars(args),
                    },
                    args.output,
                )
                logger.info(f"new best val dvf_err {best_val:.4f} mm; saved {args.output}")
            model.train()
            return best_val

        while it < n_iters:
            for batch in train_loader:
                if it >= n_iters:
                    break
                moving = batch["moving"].to(device)
                fixed = batch["fixed"].to(device)
                dvf_gt = batch["dvf"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=args.amp):
                    out = model(moving, fixed)
                f_unit, warped = out[0].float(), out[1].float()
                u_our = lapirn_unit_to_our(f_unit)  # (N,3,Lx,Ly,Lz) voxel units
                y_res = torch.nn.functional.interpolate(fixed, size=u_our.shape[2:], mode="trilinear", align_corners=True)
                loss_ncc = ncc_loss(warped, y_res)
                loss_dvf = dvf_loss(u_our, gt_at(dvf_gt, u_our.shape[2:]))
                if args.tv_type == "perlevel":
                    loss_tv = perlevel_tv_loss(out, stage, tv_dense, args.perlevel_tv_weight)
                else:
                    loss_tv = tv_loss(u_our)
                loss = args.ncc_weight * loss_ncc + args.dvf_weight * loss_dvf + args.tv_weight * loss_tv
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
                scaler.step(optimizer)
                scaler.update()
                it += 1
                global_step += 1
                for k, v in zip(("ncc", "dvf", "tv"), (loss_ncc, loss_dvf, loss_tv)):
                    running[k] += v.item()
                if it % args.val_iters == 0 or it == n_iters:
                    best_val = validate_and_save(model, val_loader, warp_layer, ncc_loss, imgshape, device, logger, best_val, args, stage)
                    t0 = time.time()  # exclude val time from the stage timing
            if it % 200 == 0 or it >= n_iters:
                pass
        for k in running:
            running[k] /= max(it, 1)
        logger.info(f"stage {stage + 1}: {it} iters in {time.time() - t0:.0f}s | train { ({k: round(v, 4) for k, v in running.items()}) }")

        prev_model = model
    logger.info(f"lapirn training done. best val dvf_err {best_val:.4f} mm -> {args.output}")


def run_transmorph(args, train_items, val_items, device, logger):
    """Iteration-based 3D TransMorph training (matched protocol to run_lapirn):
    unconditional milestone saves every --val_iters, fp32 L1/LNCC + L2 losses,
    warm-start via --init_lapirn_from (reused for generic init checkpoint)."""
    import time
    from torch.utils.data import DataLoader
    from scripts.transmorph import TransMorph3D

    imgshape = tuple(int(s) for s in args.imgshape.split(","))
    embed_dim = int(args.channels[0]) if len(args.channels) == 1 else 48
    logger.info(f"transmorph imgshape {imgshape} embed_dim {embed_dim}")
    train_ds = PairDataset(args.data_mode, train_items, args.resample_factor, args.limit_train, args.augment, args.ram_cache)
    val_ds = PairDataset("pseudo", val_items, args.resample_factor, ram_cache=args.ram_cache)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.num_workers > 0,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=2)
    if args.ram_cache:
        t0 = time.time()
        for ds in [train_ds, val_ds]:
            for i in range(len(ds)):
                ds[i]
        logger.info(f"RAM cache built in {time.time() - t0:.0f}s")

    model = TransMorph3D(in_channels=2, embed_dim=embed_dim, use_checkpoint=True).to(device)
    if args.init_lapirn_from:
        ckpt = torch.load(args.init_lapirn_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        logger.info(f"resuming transmorph from {args.init_lapirn_from}")

    ncc_loss = SafeLNCC3D(win=getattr(args, "ncc_win", 3), eps=1e-5)
    if args.dvf_loss == "cosine":
        dvf_loss = CosineFieldLoss()
    elif args.dvf_loss == "charbonnier":
        dvf_loss = CharbonnierLoss(eps=1.0)
    else:
        dvf_loss = torch.nn.L1Loss()
    tv_loss = L2GradientLoss() if args.tv_type == "l2" else IsotropicTVLoss(grid_spacing=1, csqrt=args.tv_csqrt, pool=False)
    warp_layer = Warp().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    stage_iters = [int(s) for s in args.stage_iters.split(",")]
    n_iters = stage_iters[-1]
    logger.info(f"transmorph training: {n_iters} iterations | dvf_weight={args.dvf_weight} ncc_weight={args.ncc_weight} tv_weight={args.tv_weight}")

    best_val = float("inf")
    it = 0
    t0 = time.time()
    model.train()
    while it < n_iters:
        for batch in train_loader:
            moving = batch["moving"].to(device)
            fixed = batch["fixed"].to(device)
            dvf_gt = batch["dvf"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=args.amp):
                u_pred = model(moving, fixed)
            u_pred = u_pred.float()
            loss = torch.tensor(0.0, device=device)
            if args.ncc_weight > 0:
                warped = warp_layer(moving, u_pred)
                loss = loss + args.ncc_weight * ncc_loss(warped, fixed)
            if args.dvf_weight > 0:
                loss = loss + args.dvf_weight * dvf_loss(u_pred, dvf_gt)
            if args.tv_weight > 0:
                loss = loss + args.tv_weight * tv_loss(u_pred)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            it += 1
            if it % args.val_iters == 0 or it >= n_iters:
                break
        if it % args.val_iters == 0 or it >= n_iters:
            model.eval()
            val_metrics = {"ncc": 0.0, "dvf_err_mm": 0.0}
            spacing_mm = getattr(val_ds, "spacing_mm", 1.5)
            with torch.no_grad():
                for batch in val_loader:
                    moving = batch["moving"].to(device)
                    fixed = batch["fixed"].to(device)
                    dvf_gt = batch["dvf"].to(device)
                    u_pred = model(moving, fixed).float()
                    warped = warp_layer(moving, u_pred)
                    val_metrics["ncc"] += ncc_loss(warped, fixed).item()
                    val_metrics["dvf_err_mm"] += (u_pred - dvf_gt).abs().mean().item() * spacing_mm
            for k in val_metrics:
                val_metrics[k] /= max(len(val_loader), 1)
            logger.info(f"transmorph val @{it} ({time.time()-t0:.0f}s): { ({k: round(v, 4) for k, v in val_metrics.items()}) }")
            total = args.total_base + it
            ms_path = args.output.replace(".pt", f"_it{total}.pt")
            payload = {
                "epoch": 2,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "it": it,
                "total_iters": total,
                "arch": "transmorph",
                "channels": [embed_dim],
                "knot_spacing": args.knot_spacing,
                "resample_factor": 1.0,
                "imgshape": args.imgshape,
                "args": vars(args),
            }
            torch.save(payload, ms_path)
            score = val_metrics["dvf_err_mm"] if args.dvf_weight > 0 else val_metrics["ncc"]
            if score < best_val:
                best_val = score
                torch.save({k: v for k, v in payload.items() if "optimizer" not in k and "scaler" not in k}, args.output)
            model.train()
            t0 = time.time()
    logger.info(f"transmorph training done. best val {best_val:.4f} -> {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoxelMorph registration with optional DVF supervision.")
    parser.add_argument("--data_mode", type=str, default="pseudo", choices=["pseudo", "synthetic"])
    parser.add_argument("--pseudo_dir", type=str, default="data/NLST")
    parser.add_argument("--exclude", type=str, default="0266,0288")
    parser.add_argument("--num_val", type=int, default=10)
    parser.add_argument(
        "--splits", type=str, default="./data/dvf_pairs/splits_tre.json", help="Splits file; tre_test cases are held out from every arm's training."
    )
    parser.add_argument("--synthetic_dir", type=str, default="./output/dvf_triplets")
    parser.add_argument("--synthetic_list", type=str, default="./output/dvf_triplets/triplets.json")
    parser.add_argument("--resample_factor", type=float, default=0.5)
    parser.add_argument(
        "--arch",
        type=str,
        default="knots_full",
        choices=["dense", "knots_full", "lapirn", "transmorph"],
        help="dense: VoxelMorph dense field @0.5 res; knots_full: FFD knot head @full res; "
        "lapirn: conditional Laplacian-pyramid network (staged training); "
        "transmorph: 3D Swin-Transformer registration network (Chen et al. 2022)",
    )
    parser.add_argument("--stage_iters", type=str, default="2000,4000,10000", help="Iterations per LapIRN pyramid stage.")
    parser.add_argument("--val_iters", type=int, default=2000, help="Validation interval in LapIRN iterations.")
    parser.add_argument("--total_base", type=int, default=0, help="Stage-3 iterations already done before this run (for milestone naming).")
    parser.add_argument("--start_channel", type=int, default=7, help="LapIRN initial UNet channels.")
    parser.add_argument("--imgshape", type=str, default="224,192,224", help="LapIRN full-res input shape.")
    parser.add_argument("--start_stage", type=int, default=1, help="LapIRN: first stage to train (3 = continue final level).")
    parser.add_argument(
        "--init_lapirn_from", type=str, default=None, help="LapIRN checkpoint to resume the pyramid chain from (used with --start_stage 3)."
    )
    parser.add_argument("--finetune_full", action="store_true", help="Joint finetuning of all pyramid levels from --init_lapirn_from.")
    parser.add_argument("--perlevel_tv_weight", type=float, default=0.2, help="Weight for each pyramid level's iso-TV when --tv_type perlevel.")
    parser.add_argument("--knot_spacing", type=int, default=8, help="Knot spacing in working voxels (knots_full).")
    parser.add_argument("--channels", type=int, nargs="+", default=[16, 32, 32, 32])
    parser.add_argument("--ncc_weight", type=float, default=1.0)
    parser.add_argument("--ncc_win", type=int, default=3, help="Local NCC window size (voxels; must be odd, e.g. 3 or 5).")
    parser.add_argument("--dvf_weight", type=float, default=1.0, help="0 = unsupervised NCC-only baseline")
    parser.add_argument("--dvf_loss", type=str, default="l1", choices=["l1", "cosine", "charbonnier"],
                        help="Field-regression loss: l1 = L1(u_pred, u_gt); cosine = 1 - cos_sim(flat(u_pred), flat(u_gt)).")
    parser.add_argument("--tv_weight", type=float, default=0.15, help="Isotropic-TV weight on predicted-field knots, a la pTVreg (0 disables).")
    parser.add_argument("--tv_grid_spacing", type=int, default=4, help="Knot spacing (working-res voxels) for the TV loss.")
    parser.add_argument("--tv_csqrt", type=float, default=5e-3, help="Charbonnier smoothing inside the TV sqrt.")
    parser.add_argument(
        "--tv_type",
        type=str,
        default="isotv",
        choices=["isotv", "l2", "perlevel"],
        help="isotv: pTVreg coupled Charbonnier TV; l2: vanilla LapIRN/VM quadratic smoothness.",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--ram_cache", action="store_true", help="Preload windowed volumes into RAM (fp16).")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--val_interval", type=int, default=5)
    parser.add_argument("--limit_train", type=int, default=None)
    parser.add_argument("--output", type=str, default="./models/registration_vxm.pt")
    parser.add_argument("--augment", action="store_true", help="Random LR/AP flips (with field-component negation).")
    parser.add_argument("--amp", action="store_true", help="Mixed-precision training.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logger = setup_logging("dvf registration training")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_list = build_data_list(args)
    train_ds = PairDataset(args.data_mode, data_list["training"], args.resample_factor, args.limit_train, args.augment, args.ram_cache)
    if args.data_mode == "synthetic":
        # cross-arm comparability: synthetic arms validate on the same 10 real val pairs
        pseudo_args = argparse.Namespace(**{**vars(args), "data_mode": "pseudo"})
        val_items = build_data_list(pseudo_args)["validation"]
        val_ds = PairDataset("pseudo", val_items, args.resample_factor, ram_cache=args.ram_cache)
    else:
        val_ds = PairDataset(args.data_mode, data_list["validation"], args.resample_factor, ram_cache=args.ram_cache)
    logger.info(f"train {len(train_ds)} / val {len(val_ds)} | mode {args.data_mode} | dvf_weight {args.dvf_weight}")
    if args.ram_cache and args.arch not in ("lapirn", "transmorph"):
        # lapirn/transmorph run at full resolution and build their own cache inside their runners;
        # caching here at the (possibly wrong) default resolution is pure waste
        import time

        t0 = time.time()
        for ds in [train_ds, val_ds]:
            logger.info(f"caching {len(ds)} volumes in RAM...")
            for i in range(len(ds)):
                ds[i]
        logger.info(f"RAM cache built in {time.time() - t0:.0f}s")
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=1, num_workers=2)

    if args.arch in ("lapirn", "transmorph"):
        if args.resample_factor != 1.0:
            logger.info(f"{args.arch} operates at full resolution; forcing resample_factor=1.0")
            args.resample_factor = 1.0
            # rebuild datasets at full res
            data_list = build_data_list(args)
            train_ds = PairDataset(args.data_mode, data_list["training"], args.resample_factor, args.limit_train, args.augment, args.ram_cache)
            if args.data_mode == "synthetic":
                # prefer the synthetic list's own validation split (dataset-matched
                # resolution); fall back to NLST only for flat-file lists
                with open(args.synthetic_list) as f:
                    lst = json.load(f)
                if isinstance(lst, dict) and lst.get("validation"):
                    base = Path(args.synthetic_dir)
                    val_items = []
                    for it in lst["validation"]:
                        it = dict(it)
                        for k in ("moving", "fixed", "dvf"):
                            p = Path(it[k])
                            if not p.is_absolute():
                                cand = base / p
                                if cand.exists():
                                    p = cand
                            it[k] = str(p)
                        val_items.append(it)
                else:
                    pseudo_args = argparse.Namespace(**{**vars(args), "data_mode": "pseudo"})
                    val_items = build_data_list(pseudo_args)["validation"]
            else:
                val_items = data_list["validation"]
            val_ds = PairDataset(args.data_mode, val_items, args.resample_factor, ram_cache=args.ram_cache)
        elif args.data_mode == "synthetic":
            # same resolution-matched val preference at factor 1.0 (e.g. 4DCT at native res)
            with open(args.synthetic_list) as f:
                lst = json.load(f)
            if isinstance(lst, dict) and lst.get("validation"):
                base = Path(args.synthetic_dir)
                val_items = []
                for it in lst["validation"]:
                    it = dict(it)
                    for k in ("moving", "fixed", "dvf"):
                        p = Path(it[k])
                        if not p.is_absolute():
                            cand = base / p
                            if cand.exists():
                                p = cand
                        it[k] = str(p)
                    val_items.append(it)
                val_ds = PairDataset(args.data_mode, val_items, args.resample_factor, ram_cache=args.ram_cache)
        if args.arch == "lapirn":
            run_lapirn(args, data_list["training"], val_ds.items, device, logger)
        else:
            run_transmorph(args, data_list["training"], val_ds.items, device, logger)
        return

    example = train_ds[0]
    inshape = example["fixed"].shape[1:]
    logger.info(f"working grid: {inshape}")

    from monai.networks.nets import VoxelMorphUNet

    if args.arch == "knots_full":

        class KnotNet(torch.nn.Module):
            """UNet backbone -> knot grid (FFD control points) -> trilinear upsample.

            The dense field is a pure upsampling of the knots, so the network
            parameterization matches the pTVreg teacher: iso-TV and any knot-space
            reasoning apply to the same control-point grid the teacher optimizes
            (grid spacing 8 native voxels = 12 mm at 1.5 mm spacing).
            """

            def __init__(self, inshape, knot_spacing, channels):
                super().__init__()
                self.inshape = inshape
                self.knot_shape = [max(3, -(-s // knot_spacing) + 1) for s in inshape]
                self.unet = VoxelMorphUNet(
                    spatial_dims=3,
                    in_channels=2,
                    unet_out_channels=3,
                    channels=channels,
                    final_conv_channels=[],
                    final_conv_act=None,
                )
                # the MONAI UNet exposes a 3-channel dense feature map; reduce to knots on
                # the pooled grid with a 1x1 conv (cheap head, capacity lives in the UNet)
                self.pool = torch.nn.AdaptiveAvgPool3d(self.knot_shape)
                self.head = torch.nn.Conv3d(3, 3, kernel_size=1)

            def forward(self, moving: torch.Tensor, fixed: torch.Tensor):
                x = self.unet(torch.cat([moving, fixed], dim=1))
                knots = self.head(self.pool(x))
                dense = torch.nn.functional.interpolate(knots, size=self.inshape, mode="trilinear", align_corners=True)
                return knots, dense

        model = KnotNet(inshape, args.knot_spacing, args.channels).to(device)
        tv_operates_on_knots = True
    else:
        model = VoxelMorph(
            backbone=VoxelMorphUNet(
                spatial_dims=3,
                in_channels=2,
                unet_out_channels=3,
                channels=args.channels,
                final_conv_channels=[],
                final_conv_act=None,
            ),
            integration_steps=0,
            half_res=True,
            spatial_dims=3,
        ).to(device)
        tv_operates_on_knots = False

    ncc_loss = SafeLNCC3D(win=getattr(args, "ncc_win", 3), eps=1e-5)
    if args.dvf_loss == "cosine":
        dvf_loss = CosineFieldLoss()
    elif args.dvf_loss == "charbonnier":
        dvf_loss = CharbonnierLoss(eps=1.0)
    else:
        dvf_loss = torch.nn.L1Loss()
    if args.tv_type == "l2":
        tv_loss = L2GradientLoss()
    elif tv_operates_on_knots:
        tv_loss = IsotropicTVLoss(grid_spacing=args.knot_spacing, csqrt=args.tv_csqrt, pool=False)
    else:
        tv_loss = IsotropicTVLoss(grid_spacing=args.tv_grid_spacing, csqrt=args.tv_csqrt)
    warp_layer = Warp().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = GradScaler("cuda", enabled=args.amp)

    best_val = float("inf")
    for epoch in range(args.n_epochs):
        model.train()
        totals = {"ncc": 0.0, "dvf": 0.0, "tv": 0.0}
        for batch in train_loader:
            moving = batch["moving"].to(device)
            fixed = batch["fixed"].to(device)
            dvf_gt = batch["dvf"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=args.amp):
                if tv_operates_on_knots:
                    knots, dvf_pred = model(moving, fixed)
                else:
                    warped, dvf_pred = model(moving, fixed)
            # losses in fp32 outside autocast: LNCC variances underflow in fp16
            if tv_operates_on_knots:
                knots, dvf_pred = knots.float(), dvf_pred.float()
                warped = warp_layer(moving, dvf_pred)
                loss_tv = tv_loss(knots)
            else:
                warped, dvf_pred = warped.float(), dvf_pred.float()
                loss_tv = tv_loss(dvf_pred)
            loss_ncc = ncc_loss(warped, fixed)
            loss_dvf = dvf_loss(dvf_pred, dvf_gt)
            loss = args.ncc_weight * loss_ncc + args.dvf_weight * loss_dvf + args.tv_weight * loss_tv
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            totals["ncc"] += loss_ncc.item()
            totals["dvf"] += loss_dvf.item()
            totals["tv"] += loss_tv.item()
        for k in totals:
            totals[k] /= max(len(train_loader), 1)
        logger.info(f"epoch {epoch}: train { ({k: round(v, 5) for k, v in totals.items()}) }")

        if epoch % args.val_interval == 0 or epoch == args.n_epochs - 1:
            model.eval()
            val_totals = {"ncc": 0.0, "dvf": 0.0, "dvf_err_mm": 0.0}
            with torch.no_grad():
                for batch in val_loader:
                    moving = batch["moving"].to(device)
                    fixed = batch["fixed"].to(device)
                    dvf_gt = batch["dvf"].to(device)
                    if tv_operates_on_knots:
                        _, dvf_pred = model(moving, fixed)
                        warped = warp_layer(moving, dvf_pred)
                    else:
                        warped, dvf_pred = model(moving, fixed)
                    val_totals["ncc"] += ncc_loss(warped, fixed).item()
                    val_totals["dvf"] += dvf_loss(dvf_pred, dvf_gt).item()
                    # pseudo-gt stored in voxel units of the original grid: err in voxels * 1.5mm
                    spacing_mm = 1.5 / args.resample_factor
                    val_totals["dvf_err_mm"] += (dvf_pred - dvf_gt).abs().mean().item() * spacing_mm
            for k in val_totals:
                val_totals[k] /= max(len(val_loader), 1)
            logger.info(f"val: { ({k: round(v, 5) for k, v in val_totals.items()}) }")
            score = val_totals["dvf"] if args.dvf_weight > 0 else -val_totals["ncc"]
            if score < best_val:
                best_val = score
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "arch": args.arch,
                        "knot_spacing": args.knot_spacing,
                        "channels": args.channels,
                        "resample_factor": args.resample_factor,
                        "args": vars(args),
                    },
                    args.output,
                )
                logger.info(f"new best val score {score:.5f}; saved {args.output}")
    logger.info(f"done. best val score {best_val:.5f} -> {args.output}")


if __name__ == "__main__":
    main()
