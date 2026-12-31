"""COPD (DIR-Lab COPDgene) TRE evaluation — external domain-robustness judge. v2.

Frame resolution (2026-09-14, forensics with the user's reference fields):
- `LANDMARKS/copdN_300_{iBH,eBH}_xyz_r1.txt` are **raw-frame VOXEL coordinates**
  (0-based, RL/AP/SI array order) — validated: their per-axis-scaled pairwise
  displacement = 25.7 mm for copd1, matching Data_details.csv's 25.90 mm.
- `NIFTI/copdN_{iBH,eBH}CT.nii.gz` = the raw arrays **flipped on all three axes**
  (NIfTI vox = (N-1) - raw vox) with RAW scanner intensities (HU = raw - 1024).
- Working grid: corner-anchored zoom of the NIfTI volumes; landmarks transform
  kp_work = ((N-1) - kp_raw) * zf. All spacing handling is per-axis (no isotropic
  approximation — the v1 isotropic mean-spacing inflated y-dominant cases 2.4x).

Modes: identity | model (any dvf_eval_tre-style checkpoint, zero-shot) | field
(external .nii.gz backward field on the NIfTI grid, e.g. the reference DVF/ fields).
"""

import argparse
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates, zoom

from scripts.diff_model_setting import setup_logging
from scripts.dvf_eval_tre import build_model, predict_field

DATA = Path(os.environ.get("DIRLAB_COPD_DIR", "data/dirlab_COPDgene"))
WORK_SHAPE = (224, 224, 192)
CASES = [f"copd{i}" for i in range(1, 11)]


def window_raw(x):
    hu = x - 1024.0
    return np.clip((hu + 1000.0) / 2000.0, 0.0, 1.0).astype(np.float32)


def load_case(case: str):
    i_img = nib.load(DATA / "NIFTI" / f"{case}_iBHCT.nii.gz")
    e_img = nib.load(DATA / "NIFTI" / f"{case}_eBHCT.nii.gz")
    sp = np.asarray(i_img.header.get_zooms()[:3], dtype=np.float32)
    mi = np.asarray(i_img.dataobj, dtype=np.float32)
    me = np.asarray(e_img.dataobj, dtype=np.float32)
    N = np.array(mi.shape)

    kp_i_raw = np.loadtxt(DATA / "LANDMARKS" / f"{case}_300_iBH_xyz_r1.txt")
    kp_e_raw = np.loadtxt(DATA / "LANDMARKS" / f"{case}_300_eBH_xyz_r1.txt")
    kp_i_nifti = (N - 1) - kp_i_raw
    kp_e_nifti = (N - 1) - kp_e_raw

    zf = np.asarray(WORK_SHAPE, dtype=np.float32) / np.asarray(mi.shape, dtype=np.float32)
    m_w = zoom(mi, zf, order=1)
    f_w = zoom(me, zf, order=1)
    kp_i_w = kp_i_nifti * zf
    kp_e_w = kp_e_nifti * zf
    sp_w = sp / zf
    return dict(m_w=m_w, f_w=f_w, kp_i_w=kp_i_w, kp_e_w=kp_e_w, sp_w=sp_w, zf=zf, N=N)


def main():
    parser = argparse.ArgumentParser(description="COPD external TRE evaluation v2.")
    parser.add_argument("--mode", choices=["identity", "model", "field"], required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--field", type=str, default=None, help="backward field .nii.gz on the NIfTI grid (mm, xyz)")
    parser.add_argument("--output", type=str, default="./runs/evals/copd_eval_v2.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logger = setup_logging(f"copd eval v2 [{args.mode}]")
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if args.mode == "model":
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        arch = ckpt.get("arch", "dense")
        depth = int(ckpt.get("epoch", 2)) + 1 if arch == "lapirn" else 3
        model = build_model(arch, ckpt.get("channels", [16, 32, 32, 32]),
                            ckpt.get("knot_spacing", 8), WORK_SHAPE, device, depth)
        target = getattr(model, "net", model)
        target.load_state_dict(ckpt["model_state_dict"], strict=True)

    cases = CASES[: args.limit] if args.limit else CASES
    results = {}
    for case in cases:
        c = load_case(case)
        m_w, f_w = window_raw(c["m_w"]), window_raw(c["f_w"])
        sp_w = c["sp_w"]
        if args.mode == "identity":
            disp = np.zeros_like(c["kp_e_w"])
        elif args.mode == "model":
            import torch as th

            with th.no_grad():
                u = predict_field(model, m_w, f_w, 1.0, device, arch)
            disp = np.stack(
                [map_coordinates(u[..., ax], c["kp_e_w"].T, order=1, mode="nearest") for ax in range(3)],
                axis=1,
            )
        else:  # field: external backward field on the NIfTI grid, mm, xyz
            u_img = nib.load(args.field.replace("copdN", case))
            u = np.asarray(u_img.dataobj, dtype=np.float32)
            kp_e_nifti = c["kp_e_w"] / c["zf"]
            disp_nifti = np.stack(
                [map_coordinates(u[..., ax], kp_e_nifti.T, order=1, mode="nearest") for ax in range(3)],
                axis=1,
            )
            disp = disp_nifti * c["zf"]  # mm -> working voxels

        warped = c["kp_e_w"] + disp
        err = np.linalg.norm((warped - c["kp_i_w"]) * sp_w, axis=1)
        results[case] = {
            "median_tre_mm": float(np.median(err)),
            "mean_tre_mm": float(err.mean()),
            "p90_tre_mm": float(np.percentile(err, 90)),
            "n_keypoints": int(len(err)),
        }
        logger.info(f"  {case}: median {results[case]['median_tre_mm']:.2f} "
                    f"mean {results[case]['mean_tre_mm']:.2f} p90 {results[case]['p90_tre_mm']:.2f}")

    meds = [r["median_tre_mm"] for r in results.values()]
    means = [r["mean_tre_mm"] for r in results.values()]
    summary = {
        "median_tre_mm_of_medians": float(np.median(meds)),
        "mean_tre_mm_of_medians": float(np.mean(meds)),
        "p90_tre_mm_of_medians": float(np.percentile(meds, 90)),
        "mean_of_case_means": float(np.mean(means)),
        "n_cases": len(results),
    }
    logger.info("SUMMARY: " + json.dumps({k: round(v, 3) for k, v in summary.items()}))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"summary": summary, "per_case": results, "mode": args.mode,
                   "checkpoint": args.checkpoint, "field": args.field}, f, indent=2)
    logger.info(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
