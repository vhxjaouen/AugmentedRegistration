#!/usr/bin/env python3
"""Build the random B-spline augmentation pool (the non-generative control).

For each of the 69 NLST cases used by the DynaGAN pool, generate four smooth random
deformation fields, scaled per case to the same body-mean amplitude as the generated
fields (mean 3.5 mm), render the moving volume on the native grid, and write triplets
in the same format as the DynaGAN pool. The training list keeps the same 150 real NLST
pairs, so the only difference with the generative arm is the synthetic deformation model.

Convention (same as the trainer): fixed(x) ~= moving(x + u(x)); moving = fixed sampled
at (y - u(y)); label = u in voxel units, stored x100.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
import sys
sys.path.insert(0, '.')
from scripts.grid_utils import resample_center  # noqa: E402

SRC = "data/NLST"
DG = Path("data/dynagan")
SP = np.array([1.5, 1.5, 1.5], np.float32)


def random_field(shape, rng, body, sigma_ctrl=6.0, sigma_smooth=6.0):
    """Smooth random displacement (3, X, Y, Z) in voxels, confined to a dilated body."""
    ctrl = rng.normal(size=(3, 6, 6, 5)).astype(np.float32)
    f = np.stack([zoom(ctrl[i], np.array(shape) / np.array(ctrl.shape[1:]), order=3)
                  for i in range(3)], axis=0)
    f = np.stack([gaussian_filter(f[i], sigma_smooth) for i in range(3)], axis=0)
    # confine to the body with a soft mask
    soft = gaussian_filter(body.astype(np.float32), 8.0)
    soft = np.clip(soft / max(soft.max(), 1e-6), 0, 1)
    f *= soft[None]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/bspline/triplets")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dg = json.load(open(DG / "dg_pure_list.json"))
    dg_items = dg["training"] if isinstance(dg, dict) else dg
    amp_by_case = {}
    for e in dg_items:
        amp_by_case.setdefault(e["patient"], []).append(e["alpha"])
    cases = sorted(amp_by_case)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    items = []
    for ci, case in enumerate(cases):
        img = nib.load(f"{SRC}/{case}_EXP.nii.gz")
        fixed = resample_center(np.asarray(img.dataobj, np.float32), SP,
                                (224, 192, 224), SP, order=1)
        body = fixed > -500
        g = np.indices(fixed.shape, dtype=np.float32)
        # per-case target body-mean, matched to the generated fields for this case
        ref = [np.asarray(nib.load(e["dvf"]).dataobj, np.float32) * 0.01 * SP
               for e in dg_items if e["patient"] == case][0]
        ref_r = resample_center(ref, SP, (224, 192, 224), SP, order=1)
        target_mm = float(np.linalg.norm(ref_r, axis=-1)[body].mean())
        for a in amp_by_case[case]:
            f = random_field(fixed.shape, rng, body)
            m = np.linalg.norm(f, axis=0)
            cur = float(m[body].mean())
            f *= (target_mm / SP[0]) / max(cur, 1e-6)      # voxels, body-mean = target
            mov = map_coordinates(fixed, [g[0] - f[0], g[1] - f[1], g[2] - f[2]],
                                  order=1, mode="nearest")
            # self-consistency of the construction
            recon = map_coordinates(mov, [g[0] + f[0], g[1] + f[1], g[2] + f[2]],
                                    order=1, mode="nearest")
            ncc = float(np.corrcoef(recon[body].ravel(), fixed[body].ravel())[0, 1])
            name = f"{case}_a{a:g}_bs"
            nib.save(nib.Nifti1Image(np.clip(mov, -32000, 32000).astype(np.int16), img.affine),
                     out / f"{name}_moving.nii.gz")
            nib.save(nib.Nifti1Image((np.moveaxis(f, 0, -1) * 100.0).astype(np.int16), img.affine),
                     out / f"{name}_label.nii.gz")
            items.append({"moving": str(out / f"{name}_moving.nii.gz"),
                          "fixed": f"{SRC}/{case}_EXP.nii.gz",
                          "dvf": str(out / f"{name}_label.nii.gz"),
                          "dvf_in_mm": False, "dvf_scale": 0.01,
                          "patient": case, "alpha": a, "ncc_self": round(ncc, 4)})
        print(f"[{ci+1}/{len(cases)}] {case}: {len(amp_by_case[case])} fields, target {target_mm:.2f} mm", flush=True)

    # training list = the same real pairs as the DynaGAN mix + these synthetic ones
    mix = json.load(open(DG / "dg_mix_list.json"))
    real = [e for e in (mix["training"] if isinstance(mix, dict) else mix)
            if "triplets" not in e["moving"]]
    Path("data/bspline/dg_bspline_list.json").write_text(
        json.dumps({"training": real + items}, indent=1))
    print(f"real {len(real)} + synthetic {len(items)} -> data/bspline/dg_bspline_list.json")


if __name__ == "__main__":
    main()
