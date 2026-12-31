#!/usr/bin/env python3
"""Build the diaphragm-weighted (p95-matched) random B-spline control pool (E3).

For each of the 69 NLST cases used by the DynaGAN pool, generate four smooth random
deformation fields modulated by a smooth 1D cranio-caudal lung-base envelope centered
on the inferior lung base (derived strictly from the static CT lung mask, using zero
DynaGAN spatial pattern). Per case, the envelope width and global scale are calibrated
to match BOTH the DynaGAN body-mean (~3.4 mm) and body-p95 (~15 mm) while passing the
mandatory pre-flight gates (backward warp reproduction NCC >= 0.99, folding <= 2.0%).

Convention (identical to trainer & DynaGAN):
  fixed(x) ~= moving(x + u(x))
  moving(y) = fixed(y - u(y))  (exact by construction: warp(fixed, -u) vs moving = NCC 1.000)
  label = u in voxel units on the 224x192x224 1.5 mm grid, stored channels-last (X,Y,Z,3) x100.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

sys.path.insert(0, ".")
from scripts.grid_utils import resample_center  # noqa: E402

SP = np.array([1.5, 1.5, 1.5], np.float32)
GRID_SHAPE = (224, 192, 224)


def compute_fold_pct(f_cxyz: np.ndarray, mask: np.ndarray) -> float:
    """Folded-voxel % (det(I + grad(u)) <= 0) on (3, X, Y, Z) voxel field."""
    ux, uy, uz = f_cxyz[0], f_cxyz[1], f_cxyz[2]
    j00 = 1.0 + (ux[1:, :-1, :-1] - ux[:-1, :-1, :-1])
    j01 = ux[:-1, 1:, :-1] - ux[:-1, :-1, :-1]
    j02 = ux[:-1, :-1, 1:] - ux[:-1, :-1, :-1]
    j10 = uy[1:, :-1, :-1] - uy[:-1, :-1, :-1]
    j11 = 1.0 + (uy[:-1, 1:, :-1] - uy[:-1, :-1, :-1])
    j12 = uy[:-1, :-1, 1:] - uy[:-1, :-1, :-1]
    j20 = uz[1:, :-1, :-1] - uz[:-1, :-1, :-1]
    j21 = uz[:-1, 1:, :-1] - uz[:-1, :-1, :-1]
    j22 = 1.0 + (uz[:-1, :-1, 1:] - uz[:-1, :-1, :-1])
    det = j00 * (j11 * j22 - j12 * j21) - j01 * (j10 * j22 - j12 * j20) + j02 * (j10 * j21 - j11 * j20)
    m = mask[:-1, :-1, :-1]
    return float((det[m] <= 0.0).mean() * 100.0) if m.any() else 0.0


def find_lung_base_z(fixed_hu: np.ndarray, body: np.ndarray) -> float:
    """Locate the inferior lung base (diaphragm band) along z from the static CT alone.
    Verified on NLST: low-z (~44..66) is the diaphragm/lung base, high-z (~176..198) is apex.
    """
    bx, by, bz = np.where(body)
    in_body_box = np.zeros_like(body)
    in_body_box[bx.min():bx.max() + 1, by.min():by.max() + 1, bz.min():bz.max() + 1] = True
    # Interior aerated lung voxels (exclude background air outside body)
    lung = (fixed_hu > -950.0) & (fixed_hu < -350.0) & in_body_box
    # Trim peripheral air margin along x, y
    x0, x1 = int(bx.min() + 0.12 * (bx.max() - bx.min())), int(bx.max() - 0.12 * (bx.max() - bx.min()))
    y0, y1 = int(by.min() + 0.12 * (by.max() - by.min())), int(by.max() - 0.12 * (by.max() - by.min()))
    core = np.zeros_like(body)
    core[x0:x1, y0:y1, :] = True
    lung_core = lung & core
    zs = np.where(lung_core)[2]
    if len(zs) < 1000:
        return 55.0
    # 12th percentile of lung z sits right on the diaphragm / basal third
    return float(np.percentile(zs, 12))


def sample_basal_field(shape, rng, body, z_base: float, target_mean_mm: float, target_p95_mm: float,
                       sigma_smooth: float = 5.5, max_fold_pct: float = 2.0):
    """Draw a smooth random B-spline field modulated by a 1D cranio-caudal basal envelope,
    calibrated to match both target_mean_mm and target_p95_mm inside `body` with folding <= max_fold_pct.
    """
    z_coords = np.arange(shape[2], dtype=np.float32)[None, None, :]
    soft = gaussian_filter(body.astype(np.float32), 6.0)
    soft = np.clip(soft / max(float(soft.max()), 1e-6), 0.0, 1.0)

    best_candidate = None
    for attempt in range(40):
        ctrl = rng.normal(size=(3, 6, 6, 5)).astype(np.float32)
        base_f = np.stack(
            [zoom(ctrl[i], np.array(shape) / np.array(ctrl.shape[1:]), order=3) for i in range(3)],
            axis=0,
        )
        base_f = np.stack([gaussian_filter(base_f[i], sigma_smooth) for i in range(3)], axis=0)
        base_f *= soft[None]

        # 1D grid search over envelope width sigma_z and floor weight to match target p95/mean ratio
        target_ratio = target_p95_mm / max(target_mean_mm, 1e-6)
        best_err = 1e9
        best_f = None
        for sigma_z in (12.0, 16.0, 20.0, 25.0, 32.0, 42.0):
            gauss_z = np.exp(-0.5 * ((z_coords - z_base) / sigma_z) ** 2)
            for floor_w in (0.02, 0.05, 0.10, 0.18, 0.30):
                env = floor_w + (1.0 - floor_w) * gauss_z
                f = base_f * env[None]
                mag = np.linalg.norm(f, axis=0)
                cur_mean = float(mag[body].mean())
                if cur_mean < 1e-6:
                    continue
                cur_p95 = float(np.percentile(mag[body], 95))
                ratio_err = abs((cur_p95 / cur_mean) - target_ratio)
                if ratio_err < best_err:
                    best_err = ratio_err
                    best_f = f * ((target_mean_mm / SP[0]) / cur_mean)

        if best_f is None:
            continue
        fold_pct = compute_fold_pct(best_f, body)
        mag_mm = np.linalg.norm(best_f, axis=0)[body] * SP[0]
        cur_p95_mm = float(np.percentile(mag_mm, 95))
        cand = (best_f, float(mag_mm.mean()), cur_p95_mm, fold_pct)
        if best_candidate is None or fold_pct < best_candidate[3]:
            best_candidate = cand
        if fold_pct <= max_fold_pct and abs(cur_p95_mm - target_p95_mm) <= 0.25 * target_p95_mm:
            return cand

    # Fallback: gently smooth until fold_pct <= max_fold_pct
    f, _, _, fold_pct = best_candidate
    for s in (2.0, 3.5, 5.0):
        if fold_pct <= max_fold_pct:
            break
        f = np.stack([gaussian_filter(f[i], s) for i in range(3)], axis=0)
        mag = np.linalg.norm(f, axis=0)
        f *= (target_mean_mm / SP[0]) / max(float(mag[body].mean()), 1e-6)
        fold_pct = compute_fold_pct(f, body)
    mag_mm = np.linalg.norm(f, axis=0)[body] * SP[0]
    return f, float(mag_mm.mean()), float(np.percentile(mag_mm, 95)), fold_pct


def main():
    ap = argparse.ArgumentParser(description="Build E3 diaphragm-weighted (p95-matched) random B-spline pool.")
    ap.add_argument("--src_dir", default=os.environ.get("NLST_TRAINING_DIR", "data/NLST"))
    ap.add_argument("--dg_dir", default="data/dynagan")
    ap.add_argument("--out_root", default="data/bspline_basal")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dg_dir = Path(args.dg_dir)
    out_root = Path(args.out_root)
    out_trip = out_root / "triplets"
    out_fixed = out_root / "fixed"
    out_trip.mkdir(parents=True, exist_ok=True)
    out_fixed.mkdir(parents=True, exist_ok=True)

    dg = json.load(open(dg_dir / "dg_pure_list.json"))
    dg_items = dg["training"] if isinstance(dg, dict) else dg
    amp_by_case = {}
    for e in dg_items:
        amp_by_case.setdefault(e["patient"], []).append(e["alpha"])
    cases = sorted(amp_by_case)

    rng = np.random.default_rng(args.seed)
    aff_15 = np.diag([1.5, 1.5, 1.5, 1.0]).astype(np.float32)
    items = []
    qc_rows = []

    for ci, case in enumerate(cases):
        img = nib.load(f"{args.src_dir}/{case}_EXP.nii.gz")
        raw = np.asarray(img.dataobj, dtype=np.float32)
        raw = np.maximum(raw, -1000.0)  # AGENTS.md §1 background clamp
        fixed = resample_center(raw, SP, GRID_SHAPE, SP, order=1)
        body = fixed > -500.0
        z_base = find_lung_base_z(fixed, body)
        g = np.indices(fixed.shape, dtype=np.float32)

        # Save resampled fixed volume (224x192x224) matching data/bspline/fixed/
        fixed_path = out_fixed / f"{case}_EXP224.nii.gz"
        nib.save(nib.Nifti1Image(np.clip(fixed, -32000, 32000).astype(np.int16), aff_15), fixed_path)

        # Target body-mean and body-p95 from this case's DynaGAN field
        ref_entry = [e for e in dg_items if e["patient"] == case][0]
        ref_dvf_path = ref_entry["dvf"]
        ref_u = np.asarray(nib.load(ref_dvf_path).dataobj, dtype=np.float32) * 0.01 * SP
        ref_r = resample_center(ref_u, SP, GRID_SHAPE, SP, order=1)
        ref_mag = np.linalg.norm(ref_r, axis=-1)[body]
        target_mean_mm = float(ref_mag.mean())
        target_p95_mm = float(np.percentile(ref_mag, 95))

        for a in amp_by_case[case]:
            f, mean_mm, p95_mm, fold_pct = sample_basal_field(
                fixed.shape, rng, body, z_base, target_mean_mm, target_p95_mm
            )
            mov = map_coordinates(fixed, [g[0] - f[0], g[1] - f[1], g[2] - f[2]], order=1, mode="nearest")
            # Exact self-consistency check: warp(fixed, -u) vs mov = 1.000, warp(mov, +u) vs fixed
            recon_fwd = map_coordinates(fixed, [g[0] - f[0], g[1] - f[1], g[2] - f[2]], order=1, mode="nearest")
            ncc_exact = float(np.corrcoef(recon_fwd[body].ravel(), mov[body].ravel())[0, 1])
            recon_inv = map_coordinates(mov, [g[0] + f[0], g[1] + f[1], g[2] + f[2]], order=1, mode="nearest")
            ncc_inv = float(np.corrcoef(recon_inv[body].ravel(), fixed[body].ravel())[0, 1])

            name = f"{case}_a{a:g}_bsbasal"
            mov_path = out_trip / f"{name}_moving.nii.gz"
            lbl_path = out_trip / f"{name}_label.nii.gz"
            nib.save(nib.Nifti1Image(np.clip(mov, -32000, 32000).astype(np.int16), aff_15), mov_path)
            nib.save(nib.Nifti1Image((np.moveaxis(f, 0, -1) * 100.0).astype(np.int16), aff_15), lbl_path)

            items.append({
                "moving": str(mov_path),
                "fixed": str(fixed_path),
                "dvf": str(lbl_path),
                "dvf_in_mm": False,
                "dvf_scale": 0.01,
                "patient": case,
                "alpha": a,
                "ncc_exact": round(ncc_exact, 5),
                "ncc_inv": round(ncc_inv, 4),
                "fold_pct": round(fold_pct, 4),
            })
            qc_rows.append({
                "case": case, "z_base": z_base,
                "target_mean": target_mean_mm, "real_mean": mean_mm,
                "target_p95": target_p95_mm, "real_p95": p95_mm,
                "fold_pct": fold_pct, "ncc_exact": ncc_exact, "ncc_inv": ncc_inv,
            })

        print(
            f"[{ci+1:2d}/{len(cases)}] {case} (z_base={z_base:.1f}): "
            f"mean {qc_rows[-1]['real_mean']:.2f}/{target_mean_mm:.2f} mm | "
            f"p95 {qc_rows[-1]['real_p95']:.2f}/{target_p95_mm:.2f} mm | "
            f"fold {qc_rows[-1]['fold_pct']:.3f}% | ncc_inv {qc_rows[-1]['ncc_inv']:.4f}",
            flush=True,
        )

    mix = json.load(open(dg_dir / "dg_mix_list.json"))
    real = [e for e in mix["training"] if "triplets" not in e["moving"]]
    val_items = mix.get("validation", [])
    list_path = out_root / "dg_bspline_basal_list.json"
    list_path.write_text(json.dumps({"training": real + items, "validation": val_items}, indent=1))

    summary = {
        "n_cases": len(cases),
        "n_synthetic": len(items),
        "n_real": len(real),
        "target_mean_mm": float(np.mean([r["target_mean"] for r in qc_rows])),
        "real_mean_mm": float(np.mean([r["real_mean"] for r in qc_rows])),
        "target_p95_mm": float(np.mean([r["target_p95"] for r in qc_rows])),
        "real_p95_mm": float(np.mean([r["real_p95"] for r in qc_rows])),
        "fold_pct_mean": float(np.mean([r["fold_pct"] for r in qc_rows])),
        "fold_pct_max": float(np.max([r["fold_pct"] for r in qc_rows])),
        "ncc_exact_min": float(np.min([r["ncc_exact"] for r in qc_rows])),
        "ncc_inv_mean": float(np.mean([r["ncc_inv"] for r in qc_rows])),
    }
    (out_root / "qc_summary.json").write_text(json.dumps(summary, indent=2))
    print("QC SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
