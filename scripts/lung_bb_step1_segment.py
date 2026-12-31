#!/usr/bin/env python3
"""Option B Step 1 — Automated TotalSegmentator shared per-patient/per-series lung masks & bboxes.

HARD RULE (consistent crop per patient/series, NEVER per phase):
  - DIR-Lab 4DCT (10 cases): union of TotalSegmentator(T00) | TotalSegmentator(T50)
  - DIR-Lab COPD (10 cases): union of TotalSegmentator(iBH) | TotalSegmentator(eBH)
  - NLST (200 cases):        union of TotalSegmentator(EXP) | TotalSegmentator(INSP)
  - CHRU Brest (206 pts):    union of TotalSegmentator(fixed) | TotalSegmentator(deepest_gate)

All masks are returned in each cohort's exact native NIfTI voxel grid, saved as compact uint8
binary NIfTIs, and summarized in a single `bboxes.json` with exact voxel bounds, physical mm
extents, and lung volumes (liters) for QC.
"""

import argparse
import glob
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from totalsegmentator.python_api import totalsegmentator

LUNG_ROIS = [
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
]


def load_hu_nifti(path: str, subtract_1024: bool) -> tuple:
    img = nib.load(path)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if subtract_1024:
        arr = arr - 1024.0
    arr = np.clip(arr, -1024.0, 3000.0)
    hu_img = nib.Nifti1Image(arr, img.affine, img.header)
    sp = np.asarray(img.header.get_zooms()[:3], dtype=np.float32)
    return hu_img, img.affine, sp


def segment_lung_mask(hu_img: nib.Nifti1Image, fast: bool = True) -> np.ndarray:
    seg_img = totalsegmentator(
        hu_img,
        output=None,
        ml=True,
        fast=fast,
        roi_subset=LUNG_ROIS,
        device="gpu",
        quiet=True,
        skip_saving=True,
    )
    return (np.asarray(seg_img.dataobj) > 0)


def bbox_entry(mask: np.ndarray, sp: np.ndarray, extra: dict = None) -> dict:
    vox = int(mask.sum())
    vol_l = float(vox * np.prod(sp) / 1e6)
    if vox == 0:
        d = {"ok": False, "voxels": 0, "vol_liters": 0.0}
    else:
        pts = np.where(mask)
        lo = [int(pts[a].min()) for a in range(3)]
        hi = [int(pts[a].max()) + 1 for a in range(3)]  # exclusive upper bound
        ext_mm = [round(float((hi[a] - lo[a]) * sp[a]), 2) for a in range(3)]
        d = {
            "ok": True,
            "shape": list(mask.shape),
            "spacing": [round(float(x), 4) for x in sp],
            "lo": lo,
            "hi": hi,
            "extent_mm": ext_mm,
            "voxels": vox,
            "vol_liters": round(vol_l, 3),
        }
    if extra:
        d.update(extra)
    return d


def process_pair(tag: str, p_fix: str, p_mov: str, sub1024: bool, mask_out: Path, fast: bool = True) -> dict:
    t0 = time.perf_counter()
    f_img, aff, sp = load_hu_nifti(p_fix, sub1024)
    m_img, _, _ = load_hu_nifti(p_mov, sub1024)
    mf = segment_lung_mask(f_img, fast=fast)
    mm = segment_lung_mask(m_img, fast=fast)
    union = mf | mm
    # Also save fixed mask (bit 1) + moving mask (bit 2) -> bitmask uint8 (1=fix, 2=mov, 3=both; >0 = union!)
    bitmask = (mf.astype(np.uint8) | (mm.astype(np.uint8) << 1))
    mask_out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(bitmask, aff), mask_out)
    ent = bbox_entry(union, sp, extra={
        "fix_vol_liters": round(float(mf.sum() * np.prod(sp) / 1e6), 3),
        "mov_vol_liters": round(float(mm.sum() * np.prod(sp) / 1e6), 3),
        "mask_file": str(mask_out.name),
        "sec": round(time.perf_counter() - t0, 1),
    })
    return ent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Root containing dirlab_4DCT, dirlab_COPDgene, L2R2026/training, CHRU_train_grid128")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cohorts", default="4dct,copd,nlst,chru")
    ap.add_argument("--limit", type=int, default=None, help="Limit cases per cohort (for quick sanity test)")
    args = ap.parse_args()

    root = Path(args.data_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cohorts = [c.strip().lower() for c in args.cohorts.split(",") if c.strip()]

    bbox_path = out / "bboxes.json"
    all_bb = json.load(open(bbox_path)) if bbox_path.exists() else {}

    def save_bb():
        bbox_path.write_text(json.dumps(all_bb, indent=1))

    if "4dct" in cohorts:
        all_bb.setdefault("4dct", {})
        cases = list(range(1, 11))[:args.limit] if args.limit else list(range(1, 11))
        for c in cases:
            tag = f"4DCT{c}"
            if tag in all_bb["4dct"] and all_bb["4dct"][tag].get("ok"):
                continue
            p_fix = str(root / f"dirlab_4DCT/NIFTI/case{c}_T50.nii.gz")
            p_mov = str(root / f"dirlab_4DCT/NIFTI/case{c}_T00.nii.gz")
            ent = process_pair(tag, p_fix, p_mov, True, out / "masks/4dct" / f"{tag}_bitmask.nii.gz")
            all_bb["4dct"][tag] = ent
            print(f"[4DCT {tag}] fix={ent['fix_vol_liters']}L mov={ent['mov_vol_liters']}L union={ent['vol_liters']}L ext={ent.get('extent_mm')} ({ent['sec']}s)", flush=True)
            save_bb()

    if "copd" in cohorts:
        all_bb.setdefault("copd", {})
        cases = [f"copd{i}" for i in range(1, 11)][:args.limit] if args.limit else [f"copd{i}" for i in range(1, 11)]
        for c in cases:
            if c in all_bb["copd"] and all_bb["copd"][c].get("ok"):
                continue
            p_fix = str(root / f"dirlab_COPDgene/NIFTI/{c}_eBHCT.nii.gz")
            p_mov = str(root / f"dirlab_COPDgene/NIFTI/{c}_iBHCT.nii.gz")
            ent = process_pair(c, p_fix, p_mov, True, out / "masks/copd" / f"{c}_bitmask.nii.gz")
            all_bb["copd"][c] = ent
            print(f"[COPD {c}] fix={ent['fix_vol_liters']}L mov={ent['mov_vol_liters']}L union={ent['vol_liters']}L ext={ent.get('extent_mm')} ({ent['sec']}s)", flush=True)
            save_bb()

    if "nlst" in cohorts:
        all_bb.setdefault("nlst", {})
        exp_files = sorted(glob.glob(str(root / "L2R2026/training/NLST_*_EXP.nii.gz")))
        if args.limit:
            exp_files = exp_files[:args.limit]
        for idx, pf in enumerate(exp_files):
            case = Path(pf).name.replace("_EXP.nii.gz", "")
            if case in all_bb["nlst"] and all_bb["nlst"][case].get("ok"):
                continue
            pm = pf.replace("_EXP.nii.gz", "_INSP.nii.gz")
            if not Path(pm).exists():
                continue
            ent = process_pair(case, pf, pm, False, out / "masks/nlst" / f"{case}_bitmask.nii.gz")
            all_bb["nlst"][case] = ent
            if (idx + 1) % 10 == 0 or idx < 3 or (idx + 1) == len(exp_files):
                print(f"[NLST {idx+1}/{len(exp_files)} {case}] fix={ent['fix_vol_liters']}L mov={ent['mov_vol_liters']}L ext={ent.get('extent_mm')} ({ent['sec']}s)", flush=True)
            save_bb()

    if "chru" in cohorts:
        all_bb.setdefault("chru", {})
        chru_dir = root / "CHRU_train_grid128"
        split = json.load(open(chru_dir / "triplets_split.json"))
        by_pt = {}
        for item in split["training"] + split["validation"]:
            pt = item.get("patient") or item.get("case")
            by_pt.setdefault(pt, []).append(item)
        pts = sorted(by_pt)[:args.limit] if args.limit else sorted(by_pt)
        for idx, pt in enumerate(pts):
            if pt in all_bb["chru"] and all_bb["chru"][pt].get("ok"):
                continue
            items = by_pt[pt]
            # Pick fixed anchor + deepest-displacement moving gate for the series union mask
            p_fix = items[0]["fixed"].replace("data/CHRU", str(chru_dir))
            best_mov = items[0]["moving"].replace("data/CHRU", str(chru_dir))
            best_amp = -1.0
            for it in items:
                pdvf = it["dvf"].replace("data/CHRU", str(chru_dir))
                if Path(pdvf).exists():
                    u = np.asarray(nib.load(pdvf).dataobj, np.float32)
                    amp = float(np.linalg.norm(u[::4, ::4, ::4], axis=-1).mean())
                    if amp > best_amp:
                        best_amp = amp
                        best_mov = it["moving"].replace("data/CHRU", str(chru_dir))
            ent = process_pair(pt, p_fix, best_mov, False, out / "masks/chru" / f"{pt}_bitmask.nii.gz")
            all_bb["chru"][pt] = ent
            if (idx + 1) % 10 == 0 or idx < 3 or (idx + 1) == len(pts):
                print(f"[CHRU {idx+1}/{len(pts)} pt={pt}] fix={ent['fix_vol_liters']}L mov={ent['mov_vol_liters']}L ext={ent.get('extent_mm')} ({ent['sec']}s)", flush=True)
            save_bb()

    print("STEP1_SEGMENT_DONE", flush=True)


if __name__ == "__main__":
    main()
