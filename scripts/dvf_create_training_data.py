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
Create 4-channel (fixed CT + normalized displacement field) training volumes for the
joint image+DVF VAE and the downstream joint latent diffusion model.

Input (per case, in --data_dir):
    <case>_EXP.nii.gz        fixed image (expiration CT)
    <case>_INSP.nii.gz       moving image (inspiration CT, kept for reference only)
    <case>_INSP_DVF.nii.gz   displacement field produced by the registration pipeline,
                             defined on the fixed grid with backward-mapping semantics:
                             warped(x) = INSP(x + u(x)), components in array-axis order,
                             stored in VOXEL units.

Output (per case, in --out_dir):
    <case>_pair.nii.gz       float32 volume with 4 channels in the last dim:
                             ch0: fixed CT, HU windowed to [0, 1] (a_min=-1000, a_max=1000)
                             ch1-3: displacement in mm, normalized by --dvf_max_mm, clipped to [-1, 1]
    <case>_pair.nii.gz.json  sidecar metadata (spacing, region indices, modality, QC stats)
    dataset_dvf.json         data list with "training" and "validation" splits, compatible with
                             both scripts.diff_model_train and VAE training ("class" key included)
    dvf_qc_stats.csv         per-case QC statistics
"""

import argparse
import csv
import json
import logging
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from monai.transforms import ScaleIntensityRanged

from scripts.config import NLST

# Cases whose registration diverged (max |u| > 100 mm or folding rate > 2%), from the QC pass.
DEFAULT_EXCLUDE = ["0288", "0266"]

# Body-region conditioning defaults for thoracic CT, matching configs/config_maisi_diff_model_rflow-ct.json.
DEFAULT_TOP_REGION_INDEX = [0, 1, 0, 0]
DEFAULT_BOTTOM_REGION_INDEX = [0, 0, 1, 0]


def setup_logging() -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    return logging.getLogger(__name__)


def compute_folding_rate(dvf_voxel: np.ndarray) -> float:
    """Fraction of voxels with det(I + du/dx) <= 0. Displacement in voxel units."""
    grads = [np.gradient(dvf_voxel[..., i]) for i in range(3)]
    gx, gy, gz = grads[0], grads[1], grads[2]
    det = (
        (1 + gx[0]) * ((1 + gy[1]) * (1 + gz[2]) - gy[2] * gz[1])
        - gx[1] * (gy[0] * (1 + gz[2]) - gy[2] * gz[0])
        + gx[2] * (gy[0] * gz[1] - gy[1] * gz[0])
    )
    return float((det <= 0).mean())


def load_case(data_dir: str, case: str, logger: logging.Logger) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load fixed CT, moving CT and DVF (converted to mm). Returns (fixed, moving, dvf_mm, spacing)."""
    fixed_img = nib.load(os.path.join(data_dir, f"{case}_EXP.nii.gz"))
    fixed = np.asarray(fixed_img.dataobj, dtype=np.float32)
    moving_img = nib.load(os.path.join(data_dir, f"{case}_INSP.nii.gz"))
    moving = np.asarray(moving_img.dataobj, dtype=np.float32)
    dvf_img = nib.load(os.path.join(data_dir, f"{case}_INSP_DVF.nii.gz"))
    dvf_voxel = np.asarray(dvf_img.dataobj, dtype=np.float32)

    if fixed.shape != moving.shape or fixed.shape != dvf_voxel.shape[:3]:
        raise ValueError(f"shape mismatch for {case}: fixed {fixed.shape}, moving {moving.shape}, dvf {dvf_voxel.shape}")
    if dvf_voxel.ndim != 4 or dvf_voxel.shape[3] != 3:
        raise ValueError(f"expected DVF with 3 components in last dim for {case}, got {dvf_voxel.shape}")

    spacing = np.asarray(fixed_img.header.get_zooms()[:3], dtype=np.float32)
    if not np.allclose(spacing, dvf_img.header.get_zooms()[:3], atol=1e-4):
        raise ValueError(f"spacing mismatch between fixed image and DVF for {case}")

    # DVF is stored in voxel units; convert to mm.
    dvf_mm = dvf_voxel * spacing[None, None, None, :]
    if not np.allclose(fixed_img.affine, moving_img.affine, atol=1e-4):
        logger.warning(f"affine mismatch between fixed and moving for {case}; using fixed affine.")
    return fixed, moving, dvf_mm, spacing, fixed_img.affine


def process_case(data_dir: str, case: str, out_dir: str, dvf_max_mm: float, hu_min: float, hu_max: float, logger: logging.Logger) -> dict | None:
    """Build the 4-channel pair volume + sidecar for one case. Returns QC stats or None if skipped."""
    fixed, moving, dvf_mm, spacing, affine = load_case(data_dir, case, logger)

    magnitude = np.linalg.norm(dvf_mm, axis=-1)
    folding_rate = compute_folding_rate(dvf_mm / spacing[None, None, None, :])
    stats = {
        "case": case,
        "mean_disp_mm": float(magnitude.mean()),
        "p95_disp_mm": float(np.percentile(magnitude, 95)),
        "max_disp_mm": float(magnitude.max()),
        "folding_rate": folding_rate,
        "clip_fraction": float((magnitude > dvf_max_mm).mean()),
    }

    if stats["max_disp_mm"] > 100.0 or folding_rate > 0.02:
        logger.warning(f"skipping {case}: registration looks diverged (max |u| {stats['max_disp_mm']:.1f} mm, folds {folding_rate:.4f})")
        return None

    # ch0: fixed CT, HU windowed to [0, 1] with the MAISI CT intensity transform.
    ct_norm = ScaleIntensityRanged(keys="image", a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True)({"image": fixed})["image"]

    # ch1-3: displacement in mm normalized by dvf_max_mm, clipped to [-1, 1].
    dvf_norm = np.clip(dvf_mm / dvf_max_mm, -1.0, 1.0).astype(np.float32)

    pair = np.concatenate([ct_norm[..., None].astype(np.float32), dvf_norm], axis=-1)
    pair_path = os.path.join(out_dir, f"{case}_pair.nii.gz")
    nib.save(nib.Nifti1Image(pair, affine), pair_path)

    sidecar = {
        "spacing": [float(s) for s in spacing],
        "top_region_index": DEFAULT_TOP_REGION_INDEX,
        "bottom_region_index": DEFAULT_BOTTOM_REGION_INDEX,
        "modality": "ct",
        "dvf_max_mm": dvf_max_mm,
        "hu_min": hu_min,
        "hu_max": hu_max,
        "source_fixed": f"{case}_EXP.nii.gz",
        "source_moving": f"{case}_INSP.nii.gz",
        "source_dvf": f"{case}_INSP_DVF.nii.gz",
        "qc": {k: v for k, v in stats.items() if k != "case"},
    }
    with open(pair_path + ".json", "w") as f:
        json.dump(sidecar, f, indent=2)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Create 4-channel CT+DVF pair volumes for joint VAE/diffusion training.")
    parser.add_argument(
        "--data_dir", type=str, default=str(NLST), help="Directory with <case>_EXP/INSP/DVF nii.gz files."
    )
    parser.add_argument("--out_dir", type=str, default="./data/dvf_pairs", help="Output directory for pair volumes and dataset list.")
    parser.add_argument("--dvf_max_mm", type=float, default=80.0, help="Displacement normalization bound in mm.")
    parser.add_argument("--hu_min", type=float, default=-1000.0, help="CT window lower bound in HU.")
    parser.add_argument("--hu_max", type=float, default=1000.0, help="CT window upper bound in HU.")
    parser.add_argument("--num_val", type=int, default=10, help="Number of final (sorted) cases held out for validation.")
    parser.add_argument("--exclude", type=str, default=",".join(DEFAULT_EXCLUDE), help="Comma-separated case ids to exclude.")
    parser.add_argument("--force", action="store_true", help="Keep cases that fail the divergence QC instead of skipping them.")
    args = parser.parse_args()

    logger = setup_logging()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted({"_".join(f.name.split("_")[:2]) for f in Path(args.data_dir).glob("*_INSP_DVF.nii.gz")})
    excluded = set(args.exclude.split(",")) if args.exclude else set()
    cases = [c for c in cases if c not in excluded]
    logger.info(f"found {len(cases)} cases in {args.data_dir} (excluded: {sorted(excluded)})")

    all_stats, skipped = [], []
    for i, case in enumerate(cases):
        try:
            stats = process_case(args.data_dir, case, str(out_dir), args.dvf_max_mm, args.hu_min, args.hu_max, logger)
        except Exception as e:  # noqa: BLE001
            logger.error(f"failed on {case}: {e}")
            skipped.append(case)
            continue
        if stats is None:
            skipped.append(case)
            continue
        all_stats.append(stats)
        if (i + 1) % 20 == 0 or i + 1 == len(cases):
            logger.info(f"processed {i + 1}/{len(cases)} cases")

    # Splits: last num_val sorted cases for validation, rest for training.
    val_cases = {s["case"] for s in all_stats[-args.num_val :]} if args.num_val > 0 else set()
    data_list = {"training": [], "validation": []}
    for s in all_stats:
        pair_rel = f"{s['case']}_pair.nii.gz"
        item = {
            "image": pair_rel,
            "spacing": pair_rel + ".json",
            "top_region_index": pair_rel + ".json",
            "bottom_region_index": pair_rel + ".json",
            "modality": pair_rel + ".json",
            "class": "ct",
        }
        split = "validation" if s["case"] in val_cases else "training"
        data_list[split].append(item)

    with open(out_dir / "dataset_dvf.json", "w") as f:
        json.dump(data_list, f, indent=2)

    if all_stats:
        with open(out_dir / "dvf_qc_stats.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_stats[0].keys()))
            writer.writeheader()
            writer.writerows(all_stats)

    logger.info(
        f"done: {len(all_stats)} cases written, {len(skipped)} skipped {skipped} | "
        f"train {len(data_list['training'])} / val {len(data_list['validation'])} | out_dir {out_dir}"
    )


if __name__ == "__main__":
    main()
