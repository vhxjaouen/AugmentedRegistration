#!/usr/bin/env python3
"""Unified deep evaluation for TRPMS journal extension.

For any registration checkpoint (LapIRN, TransMorph, VoxelMorph/knots_full), evaluates on
NLST (in-domain, 40 held-out), DIR-Lab 4DCT (zero-shot, 10 cases / 3000 landmarks), and
DIR-Lab COPD (zero-shot, 10 cases / 3000 landmarks):
  - Per-case TRE: median, mean, p90
  - Per-landmark arrays (4DCT & COPD): err_mm, ident_mm, z_raw_norm (0=apical, 1=basal)
  - Predicted-field Jacobian regularity (body-masked and lung-masked):
      fold_pct (%|J| <= 0), log_jac_std (std(log|J|) on |J|>0), grad_mag_mean (|du/dx|)
  - Image-space body-masked intensity MAE (HU) between warped moving and fixed
  - Synchronized CUDA inference latency (ms) and peak GPU memory (MB)

All conventions match scripts/dvf_eval_tre.py, scripts/dvf_eval_4dct.py, and
scripts/dvf_eval_copd.py identically.
"""

import argparse
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import map_coordinates, zoom

from scripts.diff_model_setting import setup_logging
from scripts.dvf_eval_tre import build_model, predict_field, window


D4CT_SP = {
    c: np.array([0.97, 0.97, 2.5], np.float32) if c >= 6 else
    np.array([[0.97, 0.97, 2.5], [1.16, 1.16, 2.5], [1.15, 1.15, 2.5],
              [1.13, 1.13, 2.5], [1.10, 1.10, 2.5]][c - 1], np.float32)
    for c in range(1, 11)
}
COPD_WORK_SHAPE = (224, 224, 192)


def compute_field_regularity(u: np.ndarray, fixed_hu: np.ndarray) -> dict:
    """Compute Jacobian determinant and gradient metrics on backward voxel field u (X,Y,Z,3)."""
    # Forward differences on interior grid [:-1, :-1, :-1] (Learn2Reg convention)
    dux_dx = u[1:, :-1, :-1, 0] - u[:-1, :-1, :-1, 0]
    dux_dy = u[:-1, 1:, :-1, 0] - u[:-1, :-1, :-1, 0]
    dux_dz = u[:-1, :-1, 1:, 0] - u[:-1, :-1, :-1, 0]

    duy_dx = u[1:, :-1, :-1, 1] - u[:-1, :-1, :-1, 1]
    duy_dy = u[:-1, 1:, :-1, 1] - u[:-1, :-1, :-1, 1]
    duy_dz = u[:-1, :-1, 1:, 1] - u[:-1, :-1, :-1, 1]

    duz_dx = u[1:, :-1, :-1, 2] - u[:-1, :-1, :-1, 2]
    duz_dy = u[:-1, 1:, :-1, 2] - u[:-1, :-1, :-1, 2]
    duz_dz = u[:-1, :-1, 1:, 2] - u[:-1, :-1, :-1, 2]

    j00, j01, j02 = 1.0 + dux_dx, dux_dy, dux_dz
    j10, j11, j12 = duy_dx, 1.0 + duy_dy, duy_dz
    j20, j21, j22 = duz_dx, duz_dy, 1.0 + duz_dz

    det = (
        j00 * (j11 * j22 - j12 * j21)
        - j01 * (j10 * j22 - j12 * j20)
        + j02 * (j10 * j21 - j11 * j20)
    )
    grad_mag = np.sqrt(
        dux_dx**2 + dux_dy**2 + dux_dz**2
        + duy_dx**2 + duy_dy**2 + duy_dz**2
        + duz_dx**2 + duz_dy**2 + duz_dz**2
    )

    hu_int = fixed_hu[:-1, :-1, :-1]
    body = hu_int > -500.0
    # Approximate parenchymal lung mask inside body: aerated tissue (-950 < HU < -250)
    # Exclude exterior air by checking bounding box of body along x,y,z (trimmed 10% margin)
    lung = (hu_int > -950.0) & (hu_int < -250.0)
    if body.any():
        bx, by, bz = np.where(body)
        in_bbox = np.zeros_like(body)
        in_bbox[bx.min():bx.max() + 1, by.min():by.max() + 1, bz.min():bz.max() + 1] = True
        lung = lung & in_bbox

    def mask_stats(mask: np.ndarray) -> dict:
        if not mask.any():
            return {"fold_pct": 0.0, "log_jac_std": 0.0, "grad_mag_mean": 0.0}
        d = det[mask]
        fold_pct = float((d <= 0.0).mean() * 100.0)
        pos = d[d > 1e-6]
        log_jac_std = float(np.std(np.log(pos))) if len(pos) > 10 else 0.0
        gmean = float(grad_mag[mask].mean())
        return {
            "fold_pct": round(fold_pct, 5),
            "log_jac_std": round(log_jac_std, 5),
            "grad_mag_mean": round(gmean, 5),
        }

    return {"body": mask_stats(body), "lung": mask_stats(lung)}


def compute_intensity_mae(moving_hu: np.ndarray, fixed_hu: np.ndarray, u: np.ndarray) -> float:
    """Body-masked intensity MAE (HU) between warped moving and fixed."""
    g = np.indices(fixed_hu.shape, dtype=np.float32)
    warped = map_coordinates(
        np.clip(moving_hu, -1000.0, 1000.0),
        [g[0] + u[..., 0], g[1] + u[..., 1], g[2] + u[..., 2]],
        order=1,
        mode="nearest",
    )
    f_clip = np.clip(fixed_hu, -1000.0, 1000.0)
    body = f_clip > -500.0
    if not body.any():
        return 0.0
    return float(np.abs(warped[body] - f_clip[body]).mean())


def timed_predict(model, moving_w: np.ndarray, fixed_w: np.ndarray, factor: float, device, arch: str):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    u = predict_field(model, moving_w, fixed_w, factor, device, arch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    else:
        peak_mb = 0.0
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return u, dt_ms, peak_mb


def aggregate_benchmark(per_case: dict) -> dict:
    meds = np.array([v["median_tre_mm"] for v in per_case.values()])
    means = np.array([v["mean_tre_mm"] for v in per_case.values()])
    p90s = np.array([v["p90_tre_mm"] for v in per_case.values()])
    bfold = np.array([v["regularity"]["body"]["fold_pct"] for v in per_case.values()])
    lfold = np.array([v["regularity"]["lung"]["fold_pct"] for v in per_case.values()])
    blogj = np.array([v["regularity"]["body"]["log_jac_std"] for v in per_case.values()])
    llogj = np.array([v["regularity"]["lung"]["log_jac_std"] for v in per_case.values()])
    bgrad = np.array([v["regularity"]["body"]["grad_mag_mean"] for v in per_case.values()])
    maes = np.array([v["intensity_mae_hu"] for v in per_case.values()])
    times = np.array([v["infer_ms"] for v in per_case.values()])
    mems = np.array([v["peak_vram_mb"] for v in per_case.values()])
    return {
        "n_cases": int(len(per_case)),
        "median_of_medians_mm": round(float(np.median(meds)), 4),
        "mean_of_means_mm": round(float(means.mean()), 4),
        "mean_of_p90s_mm": round(float(p90s.mean()), 4),
        "mean_of_medians_mm": round(float(meds.mean()), 4),
        "body_fold_pct_mean": round(float(bfold.mean()), 5),
        "body_fold_pct_median": round(float(np.median(bfold)), 5),
        "lung_fold_pct_mean": round(float(lfold.mean()), 5),
        "lung_fold_pct_median": round(float(np.median(lfold)), 5),
        "body_log_jac_std_mean": round(float(blogj.mean()), 5),
        "lung_log_jac_std_mean": round(float(llogj.mean()), 5),
        "body_grad_mag_mean": round(float(bgrad.mean()), 5),
        "intensity_mae_hu_mean": round(float(maes.mean()), 3),
        "infer_ms_median": round(float(np.median(times)), 2),
        "peak_vram_mb_max": round(float(mems.max()), 1),
    }


def load_ckpt_meta(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "dense")
    channels = ckpt.get("channels", [16, 32, 32, 32])
    knot_spacing = ckpt.get("knot_spacing", 8)
    factor = ckpt.get("resample_factor", 1.0 if arch in ("lapirn", "transmorph") else 0.5)
    depth = int(ckpt.get("epoch", 2)) + 1 if arch == "lapirn" else 3
    return ckpt, arch, channels, knot_spacing, factor, depth


def eval_nlst(ckpt_meta, splits_path, training_dir, keypoint_dir, device, logger, limit=None):
    ckpt, arch, channels, knot_spacing, factor, depth = ckpt_meta
    cases = json.load(open(splits_path))["tre_test"]
    if limit:
        cases = cases[:limit]
    model = build_model(arch, channels, knot_spacing, (224, 192, 224), device, depth)
    getattr(model, "net", model).load_state_dict(ckpt["model_state_dict"], strict=True)

    per_case = {}
    for i, case in enumerate(cases):
        fixed_hu = np.asarray(nib.load(f"{training_dir}/{case}_EXP.nii.gz").dataobj, dtype=np.float32)
        moving_hu = np.asarray(nib.load(f"{training_dir}/{case}_INSP.nii.gz").dataobj, dtype=np.float32)
        u, dt_ms, peak_mb = timed_predict(model, window(moving_hu), window(fixed_hu), factor, device, arch)

        kp_exp = np.loadtxt(f"{keypoint_dir}/{case}_0001.csv", delimiter=",")
        kp_insp = np.loadtxt(f"{keypoint_dir}/{case}_0000.csv", delimiter=",")
        u_at = np.stack([map_coordinates(u[..., a], kp_exp.T, order=1, mode="nearest") for a in range(3)], axis=1)
        err = np.linalg.norm(kp_exp + u_at - kp_insp, axis=1) * 1.5
        reg = compute_field_regularity(u, fixed_hu)
        mae = compute_intensity_mae(moving_hu, fixed_hu, u)

        per_case[case] = {
            "median_tre_mm": round(float(np.median(err)), 4),
            "mean_tre_mm": round(float(err.mean()), 4),
            "p90_tre_mm": round(float(np.percentile(err, 90)), 4),
            "n_keypoints": int(len(err)),
            "regularity": reg,
            "intensity_mae_hu": round(mae, 3),
            "infer_ms": round(dt_ms, 2),
            "peak_vram_mb": round(peak_mb, 1),
        }
        if (i + 1) % 10 == 0 or (i + 1) == len(cases):
            s = aggregate_benchmark(per_case)
            logger.info(
                f"  [NLST {i+1}/{len(cases)}] med={s['median_of_medians_mm']:.3f} "
                f"mean={s['mean_of_means_mm']:.2f} body_fold={s['body_fold_pct_mean']:.3f}% "
                f"lung_fold={s['lung_fold_pct_mean']:.3f}%"
            )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"summary": aggregate_benchmark(per_case), "per_case": per_case}


def eval_4dct(ckpt_meta, data_dir: Path, device, logger, limit=None):
    ckpt, arch, channels, knot_spacing, factor, depth = ckpt_meta
    cases = list(range(1, 11))[:limit] if limit else list(range(1, 11))
    per_case = {}
    landmarks = {}

    for case in cases:
        t00_raw = np.asarray(nib.load(data_dir / "NIFTI" / f"case{case}_T00.nii.gz").dataobj, dtype=np.float32)
        t50_raw = np.asarray(nib.load(data_dir / "NIFTI" / f"case{case}_T50.nii.gz").dataobj, dtype=np.float32)
        k0_raw = np.loadtxt(data_dir / "LANDMARKS" / f"Case{case}_300_T00_xyz.txt")
        k5_raw = np.loadtxt(data_dir / "LANDMARKS" / f"Case{case}_300_T50_xyz.txt")
        sp = D4CT_SP[case]
        N = np.array(t00_raw.shape)
        work = tuple(max(8, round(N[a] * sp[a] / 1.5 / 8) * 8) for a in range(3))
        zf = np.asarray(work, dtype=np.float32) / N
        k0_w = ((N - 1) - k0_raw) * zf
        k5_w = ((N - 1) - k5_raw) * zf
        sp_w = sp / zf

        t00_w_hu = zoom(t00_raw - 1024.0, zf, order=1).astype(np.float32)
        t50_w_hu = zoom(t50_raw - 1024.0, zf, order=1).astype(np.float32)

        model = build_model(arch, channels, knot_spacing, work, device, depth)
        getattr(model, "net", model).load_state_dict(ckpt["model_state_dict"], strict=True)
        u, dt_ms, peak_mb = timed_predict(model, window(t00_w_hu), window(t50_w_hu), 1.0, device, arch)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        disp = np.stack([map_coordinates(u[..., a], k5_w.T, order=1, mode="nearest") for a in range(3)], axis=1)
        err = np.linalg.norm((k5_w + disp - k0_w) * sp_w, axis=1)
        ident = np.linalg.norm((k5_w - k0_w) * sp_w, axis=1)
        # Raw z: verified high-z = diaphragm/basal, low-z = apical
        z = k5_raw[:, 2]
        z_norm = (z - z.min()) / max(float(z.max() - z.min()), 1e-6)

        reg = compute_field_regularity(u, t50_w_hu)
        mae = compute_intensity_mae(t00_w_hu, t50_w_hu, u)

        tag = f"4DCT{case}"
        per_case[tag] = {
            "median_tre_mm": round(float(np.median(err)), 4),
            "mean_tre_mm": round(float(err.mean()), 4),
            "p90_tre_mm": round(float(np.percentile(err, 90)), 4),
            "n_keypoints": int(len(err)),
            "regularity": reg,
            "intensity_mae_hu": round(mae, 3),
            "infer_ms": round(dt_ms, 2),
            "peak_vram_mb": round(peak_mb, 1),
        }
        landmarks[tag] = {
            "err": [round(float(x), 4) for x in err],
            "ident": [round(float(x), 4) for x in ident],
            "z_norm": [round(float(x), 4) for x in z_norm],
        }
        logger.info(
            f"  [{tag}] med={per_case[tag]['median_tre_mm']:.2f} mean={per_case[tag]['mean_tre_mm']:.2f} "
            f"p90={per_case[tag]['p90_tre_mm']:.2f} body_fold={reg['body']['fold_pct']:.3f}% "
            f"lung_fold={reg['lung']['fold_pct']:.3f}% mae={mae:.1f}HU"
        )
    return {"summary": aggregate_benchmark(per_case), "per_case": per_case, "landmarks": landmarks}


def eval_copd(ckpt_meta, data_dir: Path, device, logger, limit=None):
    ckpt, arch, channels, knot_spacing, factor, depth = ckpt_meta
    cases = [f"copd{i}" for i in range(1, 11)][:limit] if limit else [f"copd{i}" for i in range(1, 11)]
    model = build_model(arch, channels, knot_spacing, COPD_WORK_SHAPE, device, depth)
    getattr(model, "net", model).load_state_dict(ckpt["model_state_dict"], strict=True)

    per_case = {}
    landmarks = {}
    for case in cases:
        i_img = nib.load(data_dir / "NIFTI" / f"{case}_iBHCT.nii.gz")
        e_img = nib.load(data_dir / "NIFTI" / f"{case}_eBHCT.nii.gz")
        sp = np.asarray(i_img.header.get_zooms()[:3], dtype=np.float32)
        mi = np.asarray(i_img.dataobj, dtype=np.float32)
        me = np.asarray(e_img.dataobj, dtype=np.float32)
        N = np.array(mi.shape)

        kp_i_raw = np.loadtxt(data_dir / "LANDMARKS" / f"{case}_300_iBH_xyz_r1.txt")
        kp_e_raw = np.loadtxt(data_dir / "LANDMARKS" / f"{case}_300_eBH_xyz_r1.txt")
        zf = np.asarray(COPD_WORK_SHAPE, dtype=np.float32) / np.asarray(mi.shape, dtype=np.float32)
        m_w_hu = zoom(mi - 1024.0, zf, order=1).astype(np.float32)
        f_w_hu = zoom(me - 1024.0, zf, order=1).astype(np.float32)
        kp_i_w = ((N - 1) - kp_i_raw) * zf
        kp_e_w = ((N - 1) - kp_e_raw) * zf
        sp_w = sp / zf

        u, dt_ms, peak_mb = timed_predict(model, window(m_w_hu), window(f_w_hu), 1.0, device, arch)
        disp = np.stack([map_coordinates(u[..., a], kp_e_w.T, order=1, mode="nearest") for a in range(3)], axis=1)
        err = np.linalg.norm((kp_e_w + disp - kp_i_w) * sp_w, axis=1)
        ident = np.linalg.norm((kp_e_w - kp_i_w) * sp_w, axis=1)
        z = kp_e_raw[:, 2]
        z_norm = (z - z.min()) / max(float(z.max() - z.min()), 1e-6)

        reg = compute_field_regularity(u, f_w_hu)
        mae = compute_intensity_mae(m_w_hu, f_w_hu, u)

        per_case[case] = {
            "median_tre_mm": round(float(np.median(err)), 4),
            "mean_tre_mm": round(float(err.mean()), 4),
            "p90_tre_mm": round(float(np.percentile(err, 90)), 4),
            "n_keypoints": int(len(err)),
            "regularity": reg,
            "intensity_mae_hu": round(mae, 3),
            "infer_ms": round(dt_ms, 2),
            "peak_vram_mb": round(peak_mb, 1),
        }
        landmarks[case] = {
            "err": [round(float(x), 4) for x in err],
            "ident": [round(float(x), 4) for x in ident],
            "z_norm": [round(float(x), 4) for x in z_norm],
        }
        logger.info(
            f"  [{case}] med={per_case[case]['median_tre_mm']:.2f} mean={per_case[case]['mean_tre_mm']:.2f} "
            f"p90={per_case[case]['p90_tre_mm']:.2f} body_fold={reg['body']['fold_pct']:.3f}% "
            f"lung_fold={reg['lung']['fold_pct']:.3f}% mae={mae:.1f}HU"
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"summary": aggregate_benchmark(per_case), "per_case": per_case, "landmarks": landmarks}


def main():
    ap = argparse.ArgumentParser(description="Unified TRPMS deep evaluation (TRE + strata + z-zones + Jacobian + MAE + timing).")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--benchmarks", default="nlst,4dct,copd", help="Comma-separated subset of nlst,4dct,copd")
    ap.add_argument("--splits", default="./data/dvf_pairs/splits_tre.json")
    ap.add_argument("--training_dir", default=os.environ.get("NLST_TRAINING_DIR", "data/NLST"))
    ap.add_argument("--keypoint_dir", default=os.environ.get("NLST_KEYPOINT_DIR", "data/NLST_keypoints"))
    ap.add_argument("--dirlab_4dct", default=os.environ.get("DIRLAB_4DCT_DIR", "data/dirlab_4DCT"))
    ap.add_argument("--dirlab_copd", default=os.environ.get("DIRLAB_COPD_DIR", "data/dirlab_COPDgene"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    logger = setup_logging("trpms deep eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_meta = load_ckpt_meta(args.checkpoint)
    logger.info(f"ckpt={args.checkpoint} arch={ckpt_meta[1]} device={device}")

    benches = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    out = {"checkpoint": args.checkpoint, "arch": ckpt_meta[1], "benchmarks": {}}

    if "nlst" in benches:
        out["benchmarks"]["nlst"] = eval_nlst(
            ckpt_meta, args.splits, args.training_dir, args.keypoint_dir, device, logger, args.limit
        )
    if "4dct" in benches:
        out["benchmarks"]["4dct"] = eval_4dct(
            ckpt_meta, Path(args.dirlab_4dct), device, logger, args.limit
        )
    if "copd" in benches:
        out["benchmarks"]["copd"] = eval_copd(
            ckpt_meta, Path(args.dirlab_copd), device, logger, args.limit
        )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=1)
    logger.info(f"saved -> {args.output}")
    for bname, bres in out["benchmarks"].items():
        logger.info(f"FINAL [{bname}]: " + json.dumps(bres["summary"]))


if __name__ == "__main__":
    main()
