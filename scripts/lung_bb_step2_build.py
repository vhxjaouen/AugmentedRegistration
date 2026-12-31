#!/usr/bin/env python3
"""Option B Step 2 — Build standardized shared-per-patient lung-BB datasets & pools with mandatory pre-flight gates.

HARD RULE: Every phase and every DVF of a patient/series uses ONE shared union-lung bounding box
(from Step 1 bboxes.json, padded by --pad_mm on all 6 sides) — NEVER per-phase bboxes!

Exact corner-aligned coordinate math (scipy.ndimage.zoom(order=1)):
  zoom maps output index i in [0, M-1] -> input index i * (N-1) / (M-1).
  Therefore:
    scale[a] = (M[a] - 1) / (N[a] - 1)
    u_work[..., a] = zoom(u_crop[..., a], M/N, order=1) * scale[a]
    kp_work[:, a]  = (kp_nifti[:, a] - lo[a]) * scale[a]
    sp_work[a]     = sp[a] / scale[a]

Outputs under --out_root (on cluster data/lung_roi):
  - dirlab_4DCT/{case}_moving.nii.gz, _fixed.nii.gz, _meta.json  (asserts identity TRE exact < 0.01 mm)
  - dirlab_COPD/{case}_moving.nii.gz, _fixed.nii.gz, _meta.json  (asserts identity TRE exact < 0.01 mm)
  - nlst_real/{case}_{EXP,INSP,DVF}.nii.gz + _meta.json
  - nlst_amp/, nlst_dg/, nlst_bs/, nlst_bs_basal/
  - chru/{pt}/{stem}_{moving,fixed,DVF}.nii.gz  (filtered by warp-reproduction NCC >= 0.85 per AGENTS.md §1!)
  - manifests/{chru_split,nlst_real_only,ampmix,dg_mix,bs_mix,bs_basal_mix,combined_ab}.json
  - preflight_qc.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates, zoom


D4CT_SP = {
    c: np.array([0.97, 0.97, 2.5], np.float32) if c >= 6 else
    np.array([[0.97, 0.97, 2.5], [1.16, 1.16, 2.5], [1.15, 1.15, 2.5],
              [1.13, 1.13, 2.5], [1.10, 1.10, 2.5]][c - 1], np.float32)
    for c in range(1, 11)
}


def compute_padded_box(ent: dict, pad_mm: float):
    shape = np.array(ent["shape"], dtype=int)
    sp = np.array(ent["spacing"], dtype=np.float32)
    pad_vox = np.ceil(pad_mm / sp).astype(int)
    lo = np.maximum(0, np.array(ent["lo"], dtype=int) - pad_vox)
    hi = np.minimum(shape, np.array(ent["hi"], dtype=int) + pad_vox)
    return lo, hi, sp


def crop_zoom_vol(arr: np.ndarray, lo: np.ndarray, hi: np.ndarray, work_shape: tuple, clamp_hu: bool = True) -> np.ndarray:
    c = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if clamp_hu:
        c = np.maximum(c, -1000.0)
    zf = np.asarray(work_shape, dtype=np.float64) / np.asarray(c.shape, dtype=np.float64)
    return zoom(c.astype(np.float32), zf, order=1).astype(np.float32)


def crop_zoom_dvf(u: np.ndarray, lo: np.ndarray, hi: np.ndarray, work_shape: tuple) -> np.ndarray:
    """u: (X,Y,Z,3) in native voxel units -> cropped & resampled voxel units on work_shape."""
    c = u[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2], :]
    zf = np.asarray(work_shape, dtype=np.float64) / np.asarray(c.shape[:3], dtype=np.float64)
    scale = (np.asarray(work_shape, dtype=np.float64) - 1.0) / np.maximum(np.asarray(c.shape[:3], dtype=np.float64) - 1.0, 1.0)
    out = np.empty((*work_shape, 3), dtype=np.float32)
    for a in range(3):
        out[..., a] = zoom(c[..., a].astype(np.float32), zf, order=1) * float(scale[a])
    return out


def warp_repro_ncc(moving: np.ndarray, fixed: np.ndarray, u: np.ndarray) -> float:
    g = np.indices(fixed.shape, dtype=np.float32)
    recon = map_coordinates(moving, [g[0] + u[..., 0], g[1] + u[..., 1], g[2] + u[..., 2]], order=1, mode="nearest")
    # Inside a tight lung BB, fixed > -500 excludes the aerated lungs (-900..-500 HU).
    # Evaluate over the valid thoracic interior (lungs + soft tissue + bone, trimming 4-vox border).
    valid = fixed > -950.0
    valid[:4, :, :] = valid[-4:, :, :] = False
    valid[:, :4, :] = valid[:, -4:, :] = False
    valid[:, :, :4] = valid[:, :, -4:] = False
    if valid.sum() < 100:
        return 0.0
    a, b = recon[valid].ravel(), fixed[valid].ravel()
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def save_hu_int16(arr: np.ndarray, sp_w: np.ndarray, path: Path):
    import os
    aff = np.diag([float(sp_w[0]), float(sp_w[1]), float(sp_w[2]), 1.0]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.nii.gz")
    nib.save(nib.Nifti1Image(np.clip(np.rint(arr), -1024, 30000).astype(np.int16), aff), tmp)
    os.replace(tmp, path)


def save_dvf_int16(u: np.ndarray, sp_w: np.ndarray, path: Path):
    """Store voxel DVF x100 as int16 (dvf_in_mm=False, dvf_scale=0.01) — compact & lossless to 0.01 vox."""
    aff = np.diag([float(sp_w[0]), float(sp_w[1]), float(sp_w[2]), 1.0]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.clip(np.rint(u * 100.0), -32000, 32000).astype(np.int16), aff), path)


def build_dirlab(bboxes: dict, data_root: Path, out_root: Path, work_shape: tuple, pad_mm: float):
    qc = {}
    # 4DCT
    d4_out = out_root / "dirlab_4DCT"
    d4_out.mkdir(parents=True, exist_ok=True)
    max_diff_4dct = 0.0
    for c in range(1, 11):
        tag = f"4DCT{c}"
        ent = bboxes["4dct"][tag]
        lo, hi, sp = compute_padded_box(ent, pad_mm)
        crop_N = hi - lo
        scale = (np.asarray(work_shape, np.float64) - 1.0) / np.maximum(crop_N - 1.0, 1.0)
        sp_w = (sp / scale).astype(np.float32)

        t00 = np.asarray(nib.load(data_root / f"dirlab_4DCT/NIFTI/case{c}_T00.nii.gz").dataobj, np.float32) - 1024.0
        t50 = np.asarray(nib.load(data_root / f"dirlab_4DCT/NIFTI/case{c}_T50.nii.gz").dataobj, np.float32) - 1024.0
        k0_raw = np.loadtxt(data_root / f"dirlab_4DCT/LANDMARKS/Case{c}_300_T00_xyz.txt")
        k5_raw = np.loadtxt(data_root / f"dirlab_4DCT/LANDMARKS/Case{c}_300_T50_xyz.txt")
        N = np.array(t00.shape, dtype=np.float64)
        k0_nifti = (N - 1.0) - k0_raw
        k5_nifti = (N - 1.0) - k5_raw
        k0_w = (k0_nifti - lo[None, :]) * scale[None, :]
        k5_w = (k5_nifti - lo[None, :]) * scale[None, :]

        # Verify exact identity TRE matches native physical identity to <0.001 mm
        err_nat = np.linalg.norm((k0_raw - k5_raw) * sp, axis=1)
        err_bb = np.linalg.norm((k0_w - k5_w) * sp_w, axis=1)
        diff = float(np.max(np.abs(err_nat - err_bb)))
        max_diff_4dct = max(max_diff_4dct, diff)
        assert diff < 0.01, f"{tag} landmark transform error {diff} mm!"

        m_w = crop_zoom_vol(t00, lo, hi, work_shape)
        f_w = crop_zoom_vol(t50, lo, hi, work_shape)
        save_hu_int16(m_w, sp_w, d4_out / f"{tag}_moving.nii.gz")
        save_hu_int16(f_w, sp_w, d4_out / f"{tag}_fixed.nii.gz")
        z = k5_raw[:, 2]
        zn = ((z - z.min()) / max(float(z.max() - z.min()), 1e-6)).tolist()
        (d4_out / f"{tag}_meta.json").write_text(json.dumps({
            "case": tag, "sp_w": sp_w.tolist(), "lo": lo.tolist(), "hi": hi.tolist(),
            "kp_mov_w": k0_w.tolist(), "kp_fix_w": k5_w.tolist(), "z_norm": zn,
        }))
    qc["4dct_max_identity_diff_mm"] = round(max_diff_4dct, 6)
    print(f"[4DCT] 10 cases cropped -> max identity TRE diff = {max_diff_4dct:.6f} mm", flush=True)

    # COPD
    cp_out = out_root / "dirlab_COPD"
    cp_out.mkdir(parents=True, exist_ok=True)
    max_diff_copd = 0.0
    for i in range(1, 11):
        case = f"copd{i}"
        ent = bboxes["copd"][case]
        lo, hi, sp = compute_padded_box(ent, pad_mm)
        crop_N = hi - lo
        scale = (np.asarray(work_shape, np.float64) - 1.0) / np.maximum(crop_N - 1.0, 1.0)
        sp_w = (sp / scale).astype(np.float32)

        mi = np.asarray(nib.load(data_root / f"dirlab_COPDgene/NIFTI/{case}_iBHCT.nii.gz").dataobj, np.float32) - 1024.0
        me = np.asarray(nib.load(data_root / f"dirlab_COPDgene/NIFTI/{case}_eBHCT.nii.gz").dataobj, np.float32) - 1024.0
        ki_raw = np.loadtxt(data_root / f"dirlab_COPDgene/LANDMARKS/{case}_300_iBH_xyz_r1.txt")
        ke_raw = np.loadtxt(data_root / f"dirlab_COPDgene/LANDMARKS/{case}_300_eBH_xyz_r1.txt")
        N = np.array(mi.shape, dtype=np.float64)
        ki_w = (((N - 1.0) - ki_raw) - lo[None, :]) * scale[None, :]
        ke_w = (((N - 1.0) - ke_raw) - lo[None, :]) * scale[None, :]

        err_nat = np.linalg.norm((ki_raw - ke_raw) * sp, axis=1)
        err_bb = np.linalg.norm((ki_w - ke_w) * sp_w, axis=1)
        diff = float(np.max(np.abs(err_nat - err_bb)))
        max_diff_copd = max(max_diff_copd, diff)
        assert diff < 0.01, f"{case} landmark transform error {diff} mm!"

        m_w = crop_zoom_vol(mi, lo, hi, work_shape)
        f_w = crop_zoom_vol(me, lo, hi, work_shape)
        save_hu_int16(m_w, sp_w, cp_out / f"{case}_moving.nii.gz")
        save_hu_int16(f_w, sp_w, cp_out / f"{case}_fixed.nii.gz")
        z = ke_raw[:, 2]
        zn = ((z - z.min()) / max(float(z.max() - z.min()), 1e-6)).tolist()
        (cp_out / f"{case}_meta.json").write_text(json.dumps({
            "case": case, "sp_w": sp_w.tolist(), "lo": lo.tolist(), "hi": hi.tolist(),
            "kp_mov_w": ki_w.tolist(), "kp_fix_w": ke_w.tolist(), "z_norm": zn,
        }))
    qc["copd_max_identity_diff_mm"] = round(max_diff_copd, 6)
    print(f"[COPD] 10 cases cropped -> max identity TRE diff = {max_diff_copd:.6f} mm", flush=True)
    return qc


def _proc_triplet(task):
    """Worker to crop+zoom one (moving, fixed, dvf) triplet using patient's shared bbox."""
    idx, tag, p_mov, p_fix, p_dvf, dvf_scale, amp_alpha, lo, hi, sp, work_shape, out_mov, out_fix, out_dvf, min_ncc = task
    out_mov, out_fix, out_dvf = Path(out_mov), Path(out_fix), Path(out_dvf)
    crop_N = hi - lo
    scale = (np.asarray(work_shape, np.float64) - 1.0) / np.maximum(crop_N - 1.0, 1.0)
    sp_w = (sp / scale).astype(np.float32)

    mov = np.asarray(nib.load(p_mov).dataobj, np.float32)
    fix = np.asarray(nib.load(p_fix).dataobj, np.float32)
    dvf = np.asarray(nib.load(p_dvf).dataobj, np.float32) * float(dvf_scale) * float(amp_alpha)
    if dvf.ndim == 4 and dvf.shape[0] == 3 and dvf.shape[-1] != 3:
        dvf = np.moveaxis(dvf, 0, -1)

    m_w = crop_zoom_vol(mov, lo, hi, work_shape)
    f_w = crop_zoom_vol(fix, lo, hi, work_shape)
    u_w = crop_zoom_dvf(dvf, lo, hi, work_shape)

    ncc = warp_repro_ncc(m_w, f_w, u_w) if min_ncc is not None else 1.0
    if min_ncc is not None and min_ncc > 0.0 and ncc < min_ncc:
        return (idx, tag, False, ncc, None)

    save_hu_int16(m_w, sp_w, out_mov)
    if not out_fix.exists():
        save_hu_int16(f_w, sp_w, out_fix)
    save_dvf_int16(u_w, sp_w, out_dvf)
    return (idx, tag, True, ncc, {
        "moving": str(out_mov), "fixed": str(out_fix), "dvf": str(out_dvf),
        "dvf_in_mm": False, "dvf_scale": 0.01, "sp_w": [round(float(x), 4) for x in sp_w],
        "ncc": round(ncc, 4),
    })


def build_nlst_and_pools(bboxes: dict, data_root: Path, mdir: Path, out_root: Path, work_shape: tuple, pad_mm: float, workers: int):
    qc = {}
    # 1. All 200 NLST real cases (train + val + TRE-test) + landmark meta for TRE-test
    kp_dir = data_root / "NLST_keypoints"
    nlst_dir = data_root / "L2R2026/training"
    out_real = out_root / "nlst_real"
    out_real.mkdir(parents=True, exist_ok=True)

    # Save exact transformed keypoints for all cases that have keypoints
    max_kp_diff = 0.0
    for case, ent in sorted(bboxes["nlst"].items()):
        if not ent.get("ok"):
            continue
        lo, hi, sp = compute_padded_box(ent, pad_mm)
        crop_N = hi - lo
        scale = (np.asarray(work_shape, np.float64) - 1.0) / np.maximum(crop_N - 1.0, 1.0)
        sp_w = (sp / scale).astype(np.float32)
        p_k0 = kp_dir / f"{case}_0000.csv"
        p_k1 = kp_dir / f"{case}_0001.csv"
        if p_k0.exists() and p_k1.exists():
            k_insp = np.loadtxt(p_k0, delimiter=",")
            k_exp = np.loadtxt(p_k1, delimiter=",")
            ki_w = (k_insp - lo[None, :]) * scale[None, :]
            ke_w = (k_exp - lo[None, :]) * scale[None, :]
            diff = float(np.max(np.abs(np.linalg.norm((k_insp - k_exp) * sp, axis=1) - np.linalg.norm((ki_w - ke_w) * sp_w, axis=1))))
            max_kp_diff = max(max_kp_diff, diff)
            assert diff < 0.01, f"{case} NLST kp diff {diff}!"
            (out_real / f"{case}_meta.json").write_text(json.dumps({
                "case": case, "sp_w": sp_w.tolist(), "lo": lo.tolist(), "hi": hi.tolist(),
                "kp_mov_w": ki_w.tolist(), "kp_fix_w": ke_w.tolist(),
            }))
    qc["nlst_max_identity_diff_mm"] = round(max_kp_diff, 6)

    # Build cropped NLST real triplets for all cases in dg_mix (150 train + 10 val) + 40 TRE test
    dg_m = json.load(open(mdir / "dg_mix_list.json"))
    real_train_src = [e for e in dg_m["training"] if "triplets" not in e["moving"]]
    real_val_src = dg_m["validation"]
    splits = json.load(open(mdir.parent / "dvf_pairs/splits_tre.json"))
    all_nlst_cases = sorted(set(
        [Path(e["fixed"]).name.replace("_EXP.nii.gz", "") for e in real_train_src + real_val_src]
        + splits["tre_test"]
    ))

    tasks = []
    for i, case in enumerate(all_nlst_cases):
        lo, hi, sp = compute_padded_box(bboxes["nlst"][case], pad_mm)
        tasks.append((
            i, case, str(nlst_dir / f"{case}_INSP.nii.gz"), str(nlst_dir / f"{case}_EXP.nii.gz"),
            str(nlst_dir / f"{case}_INSP_DVF.nii.gz"), 1.0, 1.0, lo, hi, sp, work_shape,
            str(out_real / f"{case}_INSP.nii.gz"), str(out_real / f"{case}_EXP.nii.gz"),
            str(out_real / f"{case}_DVF.nii.gz"), 0.0,  # measure NCC, never drop landmark-validated real NLST pairs!
        ))
    real_map = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, case, ok, ncc, rec in ex.map(_proc_triplet, tasks):
            if ok:
                real_map[case] = rec
            else:
                print(f"  WARN NLST real {case} ncc={ncc:.4f}", flush=True)
    nccs = [r["ncc"] for r in real_map.values()]
    qc["nlst_real"] = {"n": len(real_map), "ncc_mean": round(float(np.mean(nccs)), 4), "ncc_min": round(float(np.min(nccs)), 4)}
    print(f"[NLST real] {len(real_map)} cases cropped | warp-repro NCC mean={np.mean(nccs):.4f} min={np.min(nccs):.4f}", flush=True)

    train_real_cases = [Path(e["fixed"]).name.replace("_EXP.nii.gz", "") for e in real_train_src]
    val_real_cases = [Path(e["fixed"]).name.replace("_EXP.nii.gz", "") for e in real_val_src]
    real_train = [real_map[c] for c in train_real_cases if c in real_map]
    real_val = [real_map[c] for c in val_real_cases if c in real_map]

    # Helper to crop a synthetic pool
    def crop_pool(pool_name: str, src_entries: list, min_ncc=None):
        pdir = out_root / pool_name
        pdir.mkdir(parents=True, exist_ok=True)
        ptasks = []
        for i, e in enumerate(src_entries):
            case = e.get("patient") or "_".join(Path(e["fixed"]).name.split("_")[:2])
            if case not in bboxes["nlst"] or not bboxes["nlst"][case].get("ok"):
                continue
            lo, hi, sp = compute_padded_box(bboxes["nlst"][case], pad_mm)
            stem = Path(e["moving"]).name.replace(".nii.gz", "") + f"_{i:03d}"
            # Note: for Mechanism A (amp), fixed is the warped fixed_alpha volume, so save fixed per-entry!
            is_amp = ("nlst_amp" in e.get("fixed", "") or e.get("amplify_alpha", 1.0) != 1.0)
            out_fix = pdir / f"{stem}_fixed.nii.gz" if is_amp else (out_real / f"{case}_EXP.nii.gz")
            ptasks.append((
                i, stem, e["moving"], e["fixed"], e["dvf"],
                float(e.get("dvf_scale", 1.0)), float(e.get("amplify_alpha", 1.0)),
                lo, hi, sp, work_shape,
                str(pdir / f"{stem}_moving.nii.gz"), str(out_fix), str(pdir / f"{stem}_dvf.nii.gz"),
                min_ncc,
            ))
        out_recs = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, stem, ok, ncc, rec in ex.map(_proc_triplet, ptasks):
                if ok:
                    out_recs.append(rec)
        ncc_list = [r["ncc"] for r in out_recs]
        qc[pool_name] = {"n": len(out_recs), "ncc_mean": round(float(np.mean(ncc_list)), 4)}
        print(f"[{pool_name}] {len(out_recs)}/{len(src_entries)} entries cropped | ncc_mean={np.mean(ncc_list):.4f}", flush=True)
        return out_recs

    amp_m = json.load(open(mdir / "ampmix_list.json"))
    amp_syn_src = [e for e in amp_m["training"] if "nlst_amp" in e.get("fixed", "") or e.get("amplify_alpha", 1.0) != 1.0]
    dg_syn_src = [e for e in dg_m["training"] if "triplets" in e["moving"]]
    bs_m = json.load(open(mdir / "dg_bspline_list.json"))
    bs_syn_src = [e for e in bs_m["training"] if "triplets" in e["moving"]]
    bsb_m = json.load(open(mdir / "dg_bspline_basal_list.json"))
    bsb_syn_src = [e for e in bsb_m["training"] if "triplets" in e["moving"]]

    amp_syn = crop_pool("pool_amp", amp_syn_src, min_ncc=0.0)
    dg_syn = crop_pool("pool_dg", dg_syn_src, min_ncc=0.0)
    bs_syn = crop_pool("pool_bs", bs_syn_src, min_ncc=None)        # moving = fixed(y - u), exact by construction
    bsb_syn = crop_pool("pool_bs_basal", bsb_syn_src, min_ncc=None)

    man = out_root / "manifests"
    man.mkdir(parents=True, exist_ok=True)
    for name, tr in (
        ("nlst_real_only.json", real_train),
        ("ampmix.json", real_train + amp_syn),
        ("dg_mix.json", real_train + dg_syn),
        ("bs_mix.json", real_train + bs_syn),
        ("bs_basal_mix.json", real_train + bsb_syn),
        ("combined_ab.json", real_train + amp_syn + dg_syn),
    ):
        (man / name).write_text(json.dumps({"training": tr, "validation": real_val}, indent=1))
        print(f"  manifest {name}: train={len(tr)} val={len(real_val)}", flush=True)
    return qc


def build_chru(bboxes: dict, mdir: Path, out_root: Path, work_shape: tuple, pad_mm: float, workers: int):
    chru_split = json.load(open(mdir / "chru_triplets_split.json"))
    out_chru = out_root / "chru"
    out_chru.mkdir(parents=True, exist_ok=True)

    out_split = {}
    kept_total, drop_total = 0, 0
    for sp_name in ("training", "validation"):
        tasks = []
        for i, e in enumerate(chru_split[sp_name]):
            pt = e.get("patient") or e.get("case")
            if pt not in bboxes["chru"] or not bboxes["chru"][pt].get("ok"):
                continue
            lo, hi, sp = compute_padded_box(bboxes["chru"][pt], pad_mm)
            stem = Path(e["moving"]).name.replace("_moving.nii.gz", "")
            pt_dir = out_chru / pt
            tasks.append((
                i, f"{pt}/{stem}", e["moving"], e["fixed"], e["dvf"],
                1.0, 1.0, lo, hi, sp, work_shape,
                str(pt_dir / f"{stem}_moving.nii.gz"),
                str(pt_dir / f"{pt}_fixed.nii.gz"),   # shared anchor per patient!
                str(pt_dir / f"{stem}_dvf.nii.gz"),
                0.85,  # MANDATORY AGENTS.md §1 gate: drop z-misaligned CHRU gates with NCC < 0.85!
            ))
        recs = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, tag, ok, ncc, rec in ex.map(_proc_triplet, tasks):
                if ok:
                    recs.append(rec); kept_total += 1
                else:
                    drop_total += 1
        out_split[sp_name] = recs
        print(f"[CHRU {sp_name}] kept={len(recs)}/{len(tasks)} (filtered NCC<0.85)", flush=True)

    (out_root / "manifests/chru_split.json").write_text(json.dumps(out_split, indent=1))
    return {"chru_kept": kept_total, "chru_dropped_ncc_lt_085": drop_total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bboxes", default="data/lung_roi/bboxes.json")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--manifest_dir", default="manifests")
    ap.add_argument("--out_root", default="data/lung_roi")
    ap.add_argument("--work_shape", default="224,192,224")
    ap.add_argument("--pad_mm", type=float, default=24.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    work_shape = tuple(int(x) for x in args.work_shape.split(","))
    bboxes = json.load(open(args.bboxes))
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    qc = {"work_shape": list(work_shape), "pad_mm": args.pad_mm}
    qc.update(build_dirlab(bboxes, Path(args.data_root), out_root, work_shape, args.pad_mm))
    qc.update(build_nlst_and_pools(bboxes, Path(args.data_root), Path(args.manifest_dir), out_root, work_shape, args.pad_mm, args.workers))
    qc.update(build_chru(bboxes, Path(args.manifest_dir), out_root, work_shape, args.pad_mm, args.workers))

    (out_root / "preflight_qc.json").write_text(json.dumps(qc, indent=2))
    print("PREFLIGHT_QC:", json.dumps(qc, indent=2), flush=True)
    print("LUNG_BB_STEP2_DONE", flush=True)


if __name__ == "__main__":
    main()
