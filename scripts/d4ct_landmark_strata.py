"""Per-landmark 4DCT TRE stratified by per-landmark identity (T00<->T50) displacement.

For each DIR-Lab case: predict the field with a checkpoint, compute per-landmark
TRE AND each landmark's identity displacement (mm). Dumps both arrays so the
analysis can bin landmarks by deformation magnitude ("maximum phase distance")
and compare models within bins.
"""

import argparse
import json

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import zoom, map_coordinates

from scripts.diff_model_setting import setup_logging
from scripts.dvf_eval_4dct import SP, DATA, load_nifti, load_landmarks, window_raw
from scripts.dvf_eval_tre import build_model, predict_field


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--mode", choices=["model", "field"], default="model")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    logger = setup_logging("d4ct landmark strata")
    device = torch.device("cuda")
    out = {"checkpoint": args.checkpoint, "mode": args.mode, "cases": {}}

    for case in range(1, 11):
        t00 = load_nifti(case, "T00")
        t50 = load_nifti(case, "T50")
        k0_raw, k5_raw = load_landmarks(case)
        sp = SP[case]
        N = np.array(t00.shape)
        work = tuple(max(8, round(N[a] * sp[a] / 1.5 / 8) * 8) for a in range(3))
        zf = np.asarray(work, np.float32) / N
        k0_w = ((N - 1) - k0_raw) * zf
        k5_w = ((N - 1) - k5_raw) * zf
        sp_w = sp / zf
        if args.mode == "field":
            # reference pTVreg warps: backward field on the T00 grid, warps k0 toward k5
            from scipy.ndimage import map_coordinates as mc
            u = np.asarray(nib.load(DATA / "DVFs" / f"case{case}_T50_DVF.nii.gz").dataobj, np.float32)
            k0_nifti = (N - 1) - k0_raw
            disp = np.stack([mc(u[..., a], k0_nifti.T, order=1, mode="nearest") for a in range(3)], axis=1)
            warped_nifti = k0_nifti + disp
            k5_nifti = (N - 1) - k5_raw
            err = np.linalg.norm((warped_nifti - k5_nifti) * sp, axis=1)
            ident = np.linalg.norm((k0_nifti - k5_nifti) * sp, axis=1)
        else:
            t00_w = zoom(t00, zf, order=1).astype(np.float32)
            t50_w = zoom(t50, zf, order=1).astype(np.float32)
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            arch = ckpt.get("arch", "lapirn")
            model = build_model(arch, ckpt.get("channels", [16, 32, 32, 32]),
                                ckpt.get("knot_spacing", 8), work, device, int(ckpt.get("epoch", 2)) + 1)
            getattr(model, "net", model).load_state_dict(ckpt["model_state_dict"], strict=True)
            u = predict_field(model, window_raw(t00_w), window_raw(t50_w), 1.0, device, arch)
            del model
            torch.cuda.empty_cache()
            disp = np.stack([map_coordinates(u[..., a], k5_w.T, order=1, mode="nearest") for a in range(3)], axis=1)
            err = np.linalg.norm((k5_w + disp - k0_w) * sp_w, axis=1)
            ident = np.linalg.norm((k5_w - k0_w) * sp_w, axis=1)
        out["cases"][f"4DCT{case}"] = {"err": [round(float(e), 4) for e in err],
                                       "ident": [round(float(e), 4) for e in ident]}
        logger.info(f"4DCT{case}: median TRE {np.median(err):.2f} | ident median {np.median(ident):.2f} max {ident.max():.1f}")

    with open(args.output, "w") as f:
        json.dump(out, f)
    logger.info(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
