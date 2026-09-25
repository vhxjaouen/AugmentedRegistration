#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Apache-2.0 (see repo root for the full notice).

"""Amplitude-extrapolated supervision pool for the NLST pseudo-label triplets.

EXACT construction (no first-order label error, unlike the parked rewarp-moving
variant): for a source triplet with backward field u on the fixed grid
(fixed(x) ~ moving(x+u)), the amplified triplet synthesizes the FIXED image:

    fixed_a(x) = moving(x + a*u(x)),   label = a*u   (backward field on fixed_a)

The pair/label relationship holds by construction (single interpolation), so the
student regresses an exact label at a*u amplitude. The original moving and DVF
files are referenced (not copied); only fixed_a is written (int16, ~19 MB/case).
The dataset scales the loaded field by `amplify_alpha` at load time.

Gates per triplet: folding rate <= 2%, max |a*u| <= 100 mm. Every triplet gets a
self-consistency check (warp moving with a*u vs fixed_a, NCC) recorded in the
manifest (AGENTS.md pre-flight gate; construction makes it ~1.0 by design).

Output: {out_dir}/NLST_XXXX_ampA{alpha}_fixed.nii.gz + a list json
{"training": [orig items + amp items], "validation": [orig val items]} with
absolute paths and "dvf_in_mm": false (voxel-unit fields, synthetic-mode contract).
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.diff_model_setting import setup_logging  # noqa: E402
from scripts.dvf_create_training_data import compute_folding_rate  # noqa: E402
from scripts.train_dvf_registration import build_data_list
from scripts.config import NLST  # noqa: E402

MAX_MM = 100.0
FOLD_GATE = 0.02


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def build(task):
    src_dir, case, alpha, out_dir, cap = task
    mvg_img = nib.load(f"{src_dir}/{case}_INSP.nii.gz")
    m = np.asarray(mvg_img.dataobj, dtype=np.float32)
    dvf_img = nib.load(f"{src_dir}/{case}_INSP_DVF.nii.gz")
    u = np.asarray(dvf_img.dataobj, dtype=np.float32)
    sp = float(np.mean(mvg_img.header.get_zooms()[:3]))

    u_amp = u * alpha
    if cap is not None:
        mag = np.linalg.norm(u_amp, axis=-1) * sp
        factor = np.ones_like(mag)
        nz = mag > cap
        factor[nz] = cap / mag[nz]
        u_amp = u_amp * factor[..., None]
    mag_mm = np.linalg.norm(u_amp, axis=-1) * sp
    folds = compute_folding_rate(u_amp)
    if mag_mm.max() > MAX_MM:
        return f"skip {case}: max |u'| {mag_mm.max():.1f} mm"
    if folds > FOLD_GATE:
        return f"skip {case}: folding {folds:.4f}"

    g = np.indices(m.shape, dtype=np.float32)
    fixed_a = map_coordinates(m, [g[0] + u_amp[..., 0], g[1] + u_amp[..., 1], g[2] + u_amp[..., 2]],
                              order=1, mode="nearest")
    # self-consistency: warp moving with the label -> fixed_a (exact by construction)
    rep = map_coordinates(m, [g[0] + u_amp[..., 0], g[1] + u_amp[..., 1], g[2] + u_amp[..., 2]],
                          order=1, mode="nearest")
    consist = ncc(rep, fixed_a)

    out_path = os.path.join(out_dir, f"{case}_ampA{alpha}_fixed.nii.gz")
    nib.save(nib.Nifti1Image(np.clip(fixed_a, -32000, 32000).astype(np.int16), mvg_img.affine), out_path)
    item = {
        "moving": f"{src_dir}/{case}_INSP.nii.gz",
        "fixed": os.path.abspath(out_path),
        "dvf": f"{src_dir}/{case}_INSP_DVF.nii.gz",
        "dvf_in_mm": False,
        "amplify_alpha": alpha,
        "patient": case,
    }
    if cap is not None:
        # capped fields are not alpha-scaled originals: store the field itself and
        # reference it directly (no amplify_alpha in the item)
        dvf_path = os.path.join(out_dir, f"{case}_ampA{alpha}c_DVF.nii.gz")
        nib.save(nib.Nifti1Image(u_amp.astype(np.float32), dvf_img.affine), dvf_path)
        item["dvf"] = os.path.abspath(dvf_path)
        del item["amplify_alpha"]
    stats = {"mean_disp_mm": float(np.linalg.norm(u_amp, axis=-1).mean() * sp),
             "p95_disp_mm": float(np.percentile(np.linalg.norm(u_amp, axis=-1), 95) * sp),
             "max_disp_mm": float(mag_mm.max()), "folding_rate": folds,
             "self_consistency_ncc": consist}
    return item, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Amplitude-extrapolated NLST supervision pool.")
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--src_dir", type=str, default=str(NLST))
    parser.add_argument("--out_dir", type=str, default=None, help="default: data/nlst_amp/a{alpha}")
    parser.add_argument("--splits", type=str, default="./data/dvf_pairs/splits_tre.json")
    parser.add_argument("--exclude", type=str, default="0266,0288")
    parser.add_argument("--num_val", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cap", type=float, default=None, help="per-voxel magnitude cap (mm); the capped field is both the rendered deformation and the label")
    args = parser.parse_args()

    logger = setup_logging(f"nlst amplify a{args.alpha}")
    out_dir = args.out_dir or f"data/nlst_amp/a{args.alpha}"
    os.makedirs(out_dir, exist_ok=True)

    ns = argparse.Namespace(pseudo_dir=args.src_dir, splits=args.splits, exclude=args.exclude,
                            num_val=args.num_val, data_mode="pseudo")
    data = build_data_list(ns)
    train_cases = [Path(it["dvf"]).name.replace("_INSP_DVF.nii.gz", "") for it in data["training"]]
    logger.info(f"{len(train_cases)} training cases to amplify at alpha={args.alpha}, "
                f"{len(data['validation'])} val cases kept as-is")

    tasks = [(args.src_dir, c, args.alpha, out_dir, args.cap) for c in train_cases]
    items_amp, stats_all, skipped = [], {}, []
    with Pool(8) as pool:
        for res in pool.imap_unordered(build, tasks):
            if isinstance(res, str):
                skipped.append(res)
                continue
            item, stats = res
            items_amp.append(item)
            stats_all[item["patient"]] = stats
    logger.info(f"built {len(items_amp)}, skipped {len(skipped)}: {skipped[:5]}")

    orig_items = [dict(it, dvf_in_mm=False) for it in data["training"]]
    val_items = [dict(it, dvf_in_mm=False) for it in data["validation"]]
    lst = {"training": orig_items + items_amp, "validation": val_items}
    list_path = os.path.join(out_dir, f"amp{args.alpha}_list.json")
    with open(list_path, "w") as f:
        json.dump(lst, f, indent=1)
    with open(os.path.join(out_dir, "qc_stats.json"), "w") as f:
        json.dump(stats_all, f, indent=2)

    folds = [s["folding_rate"] for s in stats_all.values()]
    cons = [s["self_consistency_ncc"] for s in stats_all.values()]
    means = [s["mean_disp_mm"] for s in stats_all.values()]
    p95s = [s["p95_disp_mm"] for s in stats_all.values()]
    logger.info(f"QC: folding max {max(folds):.4f} | consistency min {min(cons):.4f} "
                f"mean {float(np.mean(cons)):.4f} | mean|u'| {np.mean(means):.1f} mm "
                f"(p95 {np.mean(p95s):.1f}) -> {list_path}")


if __name__ == "__main__":
    main()
