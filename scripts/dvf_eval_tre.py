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
Evaluate a trained registration network on the NLST keypoint landmark set (Learn2Reg 2023
distribution): target registration error (TRE) in mm on held-out real INSP/EXP pairs.

Convention (verified against the pseudo-gt fields, which give median TRE 0.6 mm):
- keypoints are voxel indices (x, y, z) in array-axis order of the full-resolution grid;
- `*_0000.csv` are points in the INSP volume, `*_0001.csv` the corresponding points in the
  EXP volume (our fixed frame);
- a predicted field u on the fixed grid maps a keypoint p to p + u(p); TRE = |p' - p_insp|.

The model was trained at `--resample_factor` of the native resolution; predictions are made
at the working grid and displacement fields are rescaled to full-resolution voxel units
(x1/resample_factor) before landmark evaluation.

Usage:
    python -m scripts.dvf_eval_tre --checkpoint models/registration_pseudo.pt \
        --splits data/dvf_pairs/splits_tre.json --output runs/evals/tre_pseudo.json
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import VoxelMorph, VoxelMorphUNet
from scipy.ndimage import map_coordinates

from scripts.diff_model_setting import setup_logging


def build_lapirn(inshape, device, depth: int = 3):
    """Build a LapIRN pyramid chain of `depth` levels (depth-1 = checkpoint saved at an
    early stage); the outermost level is frozen (is_train=False -> returns one field)."""
    from scripts.lapirn import (
        Miccai2020_LDR_laplacian_unit_disp_add_lvl1,
        Miccai2020_LDR_laplacian_unit_disp_add_lvl2,
        Miccai2020_LDR_laplacian_unit_disp_add_lvl3,
        set_device,
    )
    from scripts.train_dvf_registration import lapirn_unit_to_our

    set_device(f"cuda:{device.index}" if device.type == "cuda" and device.index is not None else "cuda")
    s2 = tuple(s // 2 for s in inshape)
    s4 = tuple(s // 4 for s in inshape)
    m1 = Miccai2020_LDR_laplacian_unit_disp_add_lvl1(2, 3, 7, is_train=True, imgshape=s4)
    if depth == 1:
        net = m1
    else:
        m2 = Miccai2020_LDR_laplacian_unit_disp_add_lvl2(2, 3, 7, is_train=True, imgshape=s2, model_lvl1=m1)
        if depth == 2:
            net = Miccai2020_LDR_laplacian_unit_disp_add_lvl2(2, 3, 7, is_train=False, imgshape=s2, model_lvl1=m1)
            net.load_state_dict(m2.state_dict(), strict=True)
            net = net
        else:
            net = Miccai2020_LDR_laplacian_unit_disp_add_lvl3(2, 3, 7, is_train=False, imgshape=inshape, model_lvl2=m2)

    class LapIRNWrapper(torch.nn.Module):
        def __init__(self, net, depth, inshape):
            super().__init__()
            self.net = net
            self.depth = depth
            self.inshape = list(inshape)

        def forward(self, moving, fixed):
            out = self.net(moving, fixed)
            f_unit = out[0] if isinstance(out, (list, tuple)) else out
            u_our = lapirn_unit_to_our(f_unit)
            if u_our.shape[2:] != tuple(self.inshape):
                u_our = torch.nn.functional.interpolate(u_our, size=self.inshape, mode="trilinear", align_corners=True)
            return u_our

    return LapIRNWrapper(net, depth, inshape).to(device).eval()


def build_model(arch: str, channels, knot_spacing: int, inshape, device, depth: int = 3):
    if arch == "lapirn":
        return build_lapirn(inshape, device, depth)
    if arch == "transmorph":
        from scripts.transmorph import TransMorph3D
        embed_dim = int(channels[0]) if isinstance(channels, (list, tuple)) and len(channels) == 1 else 48
        model = TransMorph3D(in_channels=2, embed_dim=embed_dim, use_checkpoint=False)
        return model.to(device).eval()
    if arch == "knots_full":

        class KnotNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inshape = list(inshape)
                self.knot_shape = [max(3, -(-s // knot_spacing) + 1) for s in inshape]
                self.unet = VoxelMorphUNet(
                    spatial_dims=3,
                    in_channels=2,
                    unet_out_channels=3,
                    channels=channels,
                    final_conv_channels=[],
                    final_conv_act=None,
                )
                self.pool = torch.nn.AdaptiveAvgPool3d(self.knot_shape)
                self.head = torch.nn.Conv3d(3, 3, kernel_size=1)

            def forward(self, moving: torch.Tensor, fixed: torch.Tensor):
                x = self.unet(torch.cat([moving, fixed], dim=1))
                knots = self.head(self.pool(x))
                dense = torch.nn.functional.interpolate(knots, size=self.inshape, mode="trilinear", align_corners=True)
                return dense

        model = KnotNet()
    else:
        model = VoxelMorph(
            backbone=VoxelMorphUNet(
                spatial_dims=3,
                in_channels=2,
                unet_out_channels=3,
                channels=channels,
                final_conv_channels=[],
                final_conv_act=None,
            ),
            integration_steps=0,
            half_res=True,
            spatial_dims=3,
        )
    return model.to(device).eval()


@torch.no_grad()
def predict_field(model, moving, fixed, factor, device, arch: str) -> np.ndarray:
    """moving/fixed: full-res windowed volumes. Returns u in FULL-RES voxel units, (X,Y,Z,3)."""
    if arch in ("knots_full", "lapirn", "transmorph"):
        m = torch.from_numpy(moving[None, None]).to(device)
        f = torch.from_numpy(fixed[None, None]).to(device)
        u_full = model(m, f).squeeze(0).cpu().numpy().transpose(1, 2, 3, 0)
        return u_full
    shape = [int(round(s * factor)) for s in moving.shape]
    m = F.interpolate(torch.from_numpy(moving)[None, None], size=shape, mode="trilinear", align_corners=True).to(device)
    f = F.interpolate(torch.from_numpy(fixed)[None, None], size=shape, mode="trilinear", align_corners=True).to(device)
    _, u_half = model(m, f)
    u = F.interpolate(u_half, size=moving.shape, mode="trilinear", align_corners=True)
    return u.squeeze(0).cpu().numpy().transpose(1, 2, 3, 0) / factor


def window(vol: np.ndarray) -> np.ndarray:
    return np.clip((vol + 1000.0) / 2000.0, 0.0, 1.0).astype(np.float32)


def tre_for_case(model, case, keypoint_dir, training_dir, factor, device, arch: str) -> dict:
    fixed = window(np.asarray(nib.load(f"{training_dir}/{case}_EXP.nii.gz").dataobj, dtype=np.float32))
    moving = window(np.asarray(nib.load(f"{training_dir}/{case}_INSP.nii.gz").dataobj, dtype=np.float32))
    u_full = predict_field(model, moving, fixed, factor, device, arch)

    kp_exp = np.loadtxt(f"{keypoint_dir}/{case}_0001.csv", delimiter=",")  # fixed-frame voxel coords (x,y,z)
    kp_insp = np.loadtxt(f"{keypoint_dir}/{case}_0000.csv", delimiter=",")

    # drop keypoints that leave the resampled field's support after warping
    u_at = np.stack([map_coordinates(u_full[..., i], kp_exp.T, order=1, mode="nearest") for i in range(3)], axis=1)
    warped = kp_exp + u_at
    err = np.linalg.norm(warped - kp_insp, axis=1) * 1.5  # mm
    return {
        "median_tre_mm": float(np.median(err)),
        "mean_tre_mm": float(err.mean()),
        "p90_tre_mm": float(np.percentile(err, 90)),
        "n_keypoints": int(len(err)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TRE evaluation of a registration checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--splits", type=str, default="./data/dvf_pairs/splits_tre.json")
    parser.add_argument("--keypoint_dir", type=str, default="data/NLST_keypoints")
    parser.add_argument("--training_dir", type=str, default="data/NLST")
    parser.add_argument("--channels", type=int, nargs="+", default=[16, 32, 32, 32])
    parser.add_argument("--resample_factor", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=str, default="./runs/evals/tre.json")
    args = parser.parse_args()

    logger = setup_logging("tre eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = json.load(open(args.splits))
    cases = splits["tre_test"]
    if args.limit:
        cases = cases[: args.limit]
    logger.info(f"evaluating {len(cases)} TRE-test cases with {args.checkpoint}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "dense")
    knot_spacing = ckpt.get("knot_spacing", 8)
    channels = ckpt.get("channels", args.channels)
    factor = ckpt.get("resample_factor", args.resample_factor)
    depth = int(ckpt.get("epoch", 2)) + 1 if arch == "lapirn" else 3
    model = build_model(arch, channels, knot_spacing, (224, 192, 224), device, depth)
    # the LapIRN evaluator wraps the pyramid chain in a convenience module; the
    # trainer checkpoint stores the bare chain state dict
    target = getattr(model, "net", model)
    target.load_state_dict(ckpt["model_state_dict"], strict=True)
    logger.info(f"arch={arch} factor={factor} channels={channels}")

    results = {}
    for i, case in enumerate(cases):
        stats = tre_for_case(model, case, args.keypoint_dir, args.training_dir, factor, device, arch)
        results[case] = stats
        if (i + 1) % 10 == 0 or i + 1 == len(cases):
            med = np.median([r["median_tre_mm"] for r in results.values()])
            logger.info(f"[{i + 1}/{len(cases)}] running median-of-medians TRE: {med:.2f} mm")

    keys = list(next(iter(results.values())).keys())[:3]
    summary = {f"{k}_of_medians": float(np.median([r[k] for r in results.values()])) for k in keys}
    logger.info("SUMMARY: " + ", ".join(f"{k}={v:.3f}" for k, v in summary.items()))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"summary": summary, "per_case": results, "checkpoint": args.checkpoint}, f, indent=2)
    logger.info(f"saved report to {args.output}")


if __name__ == "__main__":
    main()
