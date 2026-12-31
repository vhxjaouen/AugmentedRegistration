#!/usr/bin/env python3
"""Unified deep evaluator for Option B (standardized shared-per-patient lung-BB models).

Evaluates any LapIRN or TransMorph lung-BB checkpoint on:
  - NLST (40 held-out cases in lung-BB frame)
  - DIR-Lab 4DCT (10 cases in shared union lung-BB frame) — 1-pass, 2-pass, AND 3-pass!
  - DIR-Lab COPD (10 cases in shared union lung-BB frame) — 1-pass, 2-pass, AND 3-pass!

Records per-case TRE (med/mean/p90), per-landmark strata & cranio-caudal thirds,
body/lung Jacobian regularity, HU MAE, and inference latency.
"""

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import map_coordinates

from scripts.diff_model_setting import setup_logging
from scripts.dvf_eval_tre import build_model, predict_field, window
from scripts.trpms_deep_eval import aggregate_benchmark, compute_field_regularity, compute_intensity_mae, load_ckpt_meta


def compose_backward(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    g = np.indices(u1.shape[:3], dtype=np.float32)
    coords = [g[0] + u2[..., 0], g[1] + u2[..., 1], g[2] + u2[..., 2]]
    u1_at = np.stack([map_coordinates(u1[..., a], coords, order=1, mode="nearest") for a in range(3)], axis=-1)
    return u2 + u1_at


def warp_np(vol: np.ndarray, u: np.ndarray) -> np.ndarray:
    g = np.indices(vol.shape, dtype=np.float32)
    return map_coordinates(vol, [g[0] + u[..., 0], g[1] + u[..., 1], g[2] + u[..., 2]], order=1, mode="nearest")


def eval_bb_suite(model, arch, device, case_list, logger, suite_tag: str, max_passes: int = 3):
    pass_results = {p: {"per_case": {}, "landmarks": {}} for p in range(1, max_passes + 1)}
    for tag, p_mov, p_fix, meta in case_list:
        m_hu = np.asarray(nib.load(p_mov).dataobj, dtype=np.float32)
        f_hu = np.asarray(nib.load(p_fix).dataobj, dtype=np.float32)
        m_w, f_w = window(m_hu), window(f_hu)
        kp_mov = np.asarray(meta["kp_mov_w"], dtype=np.float32)
        kp_fix = np.asarray(meta["kp_fix_w"], dtype=np.float32)
        sp_w = np.asarray(meta["sp_w"], dtype=np.float32)
        zn = meta.get("z_norm")

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            u = predict_field(model, m_w, f_w, 1.0, device, arch)
            us = {1: u}
            t_pass = {1: (time.perf_counter() - t0) * 1000.0}
            for p in range(2, max_passes + 1):
                du = predict_field(model, warp_np(m_w, u), f_w, 1.0, device, arch)
                u = compose_backward(u, du)
                us[p] = u
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_pass[p] = (time.perf_counter() - t0) * 1000.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

        for p in range(1, max_passes + 1):
            up = us[p]
            disp = np.stack([map_coordinates(up[..., a], kp_fix.T, order=1, mode="nearest") for a in range(3)], axis=1)
            err = np.linalg.norm((kp_fix + disp - kp_mov) * sp_w, axis=1)
            ident = np.linalg.norm((kp_fix - kp_mov) * sp_w, axis=1)
            reg = compute_field_regularity(up, f_hu)
            mae = compute_intensity_mae(m_hu, f_hu, up)
            pass_results[p]["per_case"][tag] = {
                "median_tre_mm": round(float(np.median(err)), 4),
                "mean_tre_mm": round(float(err.mean()), 4),
                "p90_tre_mm": round(float(np.percentile(err, 90)), 4),
                "n_keypoints": int(len(err)),
                "regularity": reg,
                "intensity_mae_hu": round(mae, 3),
                "infer_ms": round(t_pass[p], 2),
                "peak_vram_mb": round(peak_mb, 1),
            }
            if zn is not None:
                pass_results[p]["landmarks"][tag] = {
                    "err": [round(float(x), 4) for x in err],
                    "ident": [round(float(x), 4) for x in ident],
                    "z_norm": [round(float(x), 4) for x in zn],
                }

    out = {}
    for p in range(1, max_passes + 1):
        s = aggregate_benchmark(pass_results[p]["per_case"])
        out[f"{p}pass"] = {"summary": s, **pass_results[p]}
        logger.info(
            f"FINAL [{suite_tag} {p}-pass]: med={s['median_of_medians_mm']:.3f} "
            f"mean={s['mean_of_means_mm']:.2f} p90={s['mean_of_p90s_mm']:.2f} "
            f"Lfold={s['lung_fold_pct_mean']:.3f}% mae={s['intensity_mae_hu_mean']:.1f}HU ({s['infer_ms_median']:.0f}ms)"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--bb_root", default="data/lung_roi")
    ap.add_argument("--splits", default="manifests/splits_tre.json")
    ap.add_argument("--benchmarks", default="nlst,4dct,copd")
    ap.add_argument("--work_shape", default="224,192,224")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    logger = setup_logging("lung_bb_eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_shape = tuple(int(x) for x in args.work_shape.split(","))
    bb = Path(args.bb_root)

    ckpt, arch, channels, knot_spacing, _, depth = load_ckpt_meta(args.checkpoint)
    model = build_model(arch, channels, knot_spacing, work_shape, device, depth)
    getattr(model, "net", model).load_state_dict(ckpt["model_state_dict"], strict=True)
    logger.info(f"loaded {args.checkpoint} (arch={arch}, work_shape={work_shape})")

    benches = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    res = {"checkpoint": args.checkpoint, "arch": arch, "work_shape": list(work_shape), "benchmarks": {}}

    if "nlst" in benches:
        cases = json.load(open(args.splits))["tre_test"]
        items = [
            (c, bb / f"nlst_real/{c}_INSP.nii.gz", bb / f"nlst_real/{c}_EXP.nii.gz",
             json.load(open(bb / f"nlst_real/{c}_meta.json")))
            for c in cases if (bb / f"nlst_real/{c}_meta.json").exists()
        ]
        res["benchmarks"]["nlst"] = eval_bb_suite(model, arch, device, items, logger, "nlst", max_passes=2)

    if "4dct" in benches:
        items = [
            (f"4DCT{c}", bb / f"dirlab_4DCT/4DCT{c}_moving.nii.gz", bb / f"dirlab_4DCT/4DCT{c}_fixed.nii.gz",
             json.load(open(bb / f"dirlab_4DCT/4DCT{c}_meta.json")))
            for c in range(1, 11)
        ]
        res["benchmarks"]["4dct"] = eval_bb_suite(model, arch, device, items, logger, "4dct", max_passes=3)

    if "copd" in benches:
        items = [
            (f"copd{i}", bb / f"dirlab_COPD/copd{i}_moving.nii.gz", bb / f"dirlab_COPD/copd{i}_fixed.nii.gz",
             json.load(open(bb / f"dirlab_COPD/copd{i}_meta.json")))
            for i in range(1, 11)
        ]
        res["benchmarks"]["copd"] = eval_bb_suite(model, arch, device, items, logger, "copd", max_passes=3)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(res, indent=1))
    logger.info(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
