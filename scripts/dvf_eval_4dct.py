"""DIR-Lab 4DCT TRE evaluation — external judge v4. Frame conventions RESOLVED.

Proven 2026-09-15 (NCC=1.0000 vs WARPED/ + landmark forensics):
- `NIFTI/caseN_T00..T50.nii.gz`: converted volumes = raw arrays **flipped on all 3
  axes** (NIfTI vox = (N-1) - raw vox), raw scanner intensities (HU = raw - 1024).
- `LANDMARKS/CaseN_300_T00/T50_xyz.txt`: **raw-frame VOXEL coordinates** (0-based) —
  validated: per-axis-scaled identity displacement matches the published values
  (3.89 vs 4.01 ... 14.99 vs 15.16) and COPD1 25.7 vs 25.90 on the COPDgene set.
- `DVFs/caseN_T50_DVF.nii.gz`: user-performed pTVreg warps — backward field on the
  T00 (fixed) grid, in the **NIfTI frame**, values in T00-voxel units, +sign —
  proven: warping NIFTI/T50 by the as-read field reproduces
  `WARPED/caseN_T50_pTVreg.nii.gz` at NCC = 1.0000.
- pTVreg direction: fixed = T00 (inspiration), moving = T50 (expiration) — the
  OPPOSITE of our models (fixed = T50 expiration, moving = T00 inspiration). Both
  are reported; the TRE between the phases is direction-symmetric.

v4: landmark transform = (N-1) - kp_raw -> x zf for the working grid, everywhere
(the missing flip invalidated the v1-v3 model/field rows; identity was
flip-invariant and unaffected).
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

DATA = Path(os.environ.get("DIRLAB_4DCT_DIR", "data/dirlab_4DCT"))
CASES = list(range(1, 11))
DIMS = {1: (256, 256, 94), 2: (256, 256, 112), 3: (256, 256, 104), 4: (256, 256, 99),
        5: (256, 256, 106), 6: (512, 512, 128), 7: (512, 512, 136), 8: (512, 512, 128),
        9: (512, 512, 128), 10: (512, 512, 120)}
SP = {c: np.array([0.97, 0.97, 2.5], np.float32) if c >= 6 else
      np.array([[0.97, 0.97, 2.5], [1.16, 1.16, 2.5], [1.15, 1.15, 2.5],
                [1.13, 1.13, 2.5], [1.10, 1.10, 2.5]][c - 1], np.float32) for c in CASES}
PUB_IDENTITY = {1: 4.01, 2: 4.65, 3: 6.73, 4: 9.42, 5: 7.10, 6: 11.10, 7: 11.59,
                8: 15.16, 9: 7.82, 10: 7.63}


def window_raw(x):
    hu = x - 1024.0
    return np.clip((hu + 1000.0) / 2000.0, 0.0, 1.0).astype(np.float32)


def load_nifti(case, phase):
    img = nib.load(DATA / "NIFTI" / f"case{case}_{phase}.nii.gz")
    return np.asarray(img.dataobj, dtype=np.float32)


def load_landmarks(case):
    return (np.loadtxt(DATA / "LANDMARKS" / f"Case{case}_300_T00_xyz.txt"),
            np.loadtxt(DATA / "LANDMARKS" / f"Case{case}_300_T50_xyz.txt"))


def main():
    parser = argparse.ArgumentParser(description="DIR-Lab 4DCT TRE evaluation v4.")
    parser.add_argument("--mode", choices=["identity", "model", "field"], required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default="./runs/evals/d4ct_eval_v4.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logger = setup_logging(f"4dct eval v4 [{args.mode}]")
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = CASES[: args.limit] if args.limit else CASES
    results = {}

    for case in cases:
        t00 = load_nifti(case, "T00")
        t50 = load_nifti(case, "T50")
        k0_raw, k5_raw = load_landmarks(case)
        sp = SP[case]
        N = np.array(t00.shape)
        # raw-frame landmarks -> NIfTI frame (all-axes flip), -> near-ISO working grid
        ISO = 1.5
        work = tuple(max(8, round(N[a] * sp[a] / ISO / 8) * 8) for a in range(3))
        zf = np.asarray(work, dtype=np.float32) / N
        k0_w = ((N - 1) - k0_raw) * zf
        k5_w = ((N - 1) - k5_raw) * zf
        sp_w = sp / zf

        if args.mode == "identity":
            err = np.linalg.norm((k0_raw - k5_raw) * sp, axis=1)
        elif args.mode == "field":
            u = np.asarray(nib.load(DATA / "DVFs" / f"case{case}_T50_DVF.nii.gz").dataobj,
                           dtype=np.float32)
            k0_nifti = (N - 1) - k0_raw
            disp = np.stack([map_coordinates(u[..., a], k0_nifti.T, order=1, mode="nearest")
                             for a in range(3)], axis=1)
            warped_nifti = k0_nifti + disp
            k5_nifti = (N - 1) - k5_raw
            err = np.linalg.norm((warped_nifti - k5_nifti) * sp, axis=1)
        else:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            arch = ckpt.get("arch", "dense")
            depth = int(ckpt.get("epoch", 2)) + 1 if arch == "lapirn" else 3
            model = build_model(arch, ckpt.get("channels", [16, 32, 32, 32]),
                                ckpt.get("knot_spacing", 8), work, device, depth)
            getattr(model, "net", model).load_state_dict(ckpt["model_state_dict"], strict=True)
            t50_w = zoom(t50, np.asarray(work, dtype=np.float32) / N, order=1)
            t00_w = zoom(t00, np.asarray(work, dtype=np.float32) / N, order=1)
            with torch.no_grad():
                u = predict_field(model, window_raw(t00_w), window_raw(t50_w), 1.0, device, arch)
            disp = np.stack([map_coordinates(u[..., a], k5_w.T, order=1, mode="nearest")
                             for a in range(3)], axis=1)
            err = np.linalg.norm((k5_w + disp - k0_w) * sp_w, axis=1)

        tag = f"4DCT{case}"
        results[tag] = {
            "median_tre_mm": float(np.median(err)),
            "mean_tre_mm": float(err.mean()),
            "p90_tre_mm": float(np.percentile(err, 90)),
            "n_keypoints": int(len(err)),
        }
        logger.info(f"  {tag}: median {results[tag]['median_tre_mm']:.2f} "
                    f"mean {results[tag]['mean_tre_mm']:.2f} p90 {results[tag]['p90_tre_mm']:.2f}")

    meds = [r["median_tre_mm"] for r in results.values()]
    means = [r["mean_tre_mm"] for r in results.values()]
    summary = {
        "median_tre_mm_of_medians": float(np.median(meds)),
        "mean_tre_mm_of_medians": float(np.mean(meds)),
        "p90_tre_mm_of_medians": float(np.percentile(meds, 90)),
        "mean_of_case_means": float(np.mean(means)),
        "n_cases": len(results),
    }
    if args.mode == "identity":
        pub = [PUB_IDENTITY[c] for c in cases]
        mine = [results[f"4DCT{c}"]["mean_tre_mm"] for c in cases]
        summary["convention_check_max_abs_diff_vs_published"] = float(np.max(np.abs(np.array(mine) - np.array(pub))))
    logger.info("SUMMARY: " + json.dumps({k: round(v, 3) for k, v in summary.items()}))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"summary": summary, "per_case": results, "mode": args.mode,
                   "checkpoint": args.checkpoint}, f, indent=2)
    logger.info(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
