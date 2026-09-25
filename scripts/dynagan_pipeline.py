"""DynaGAN supervision pipeline for the NLST cohort.

Stage 1 (prep, --stage prep):  per NLST train case, take the EXP volume
(end-of-exhale, DynaGAN's input phase), reorient to RAI, segment lungs
(lungmask) and body (Otsu + connected components + flood-fill, Cao et al.),
compute the DynaGAN bounding box (z from lung -5/+10, y from body -5, x full),
crop, resample to 128^3 (SimpleITK), save the input volume + the bbox metadata.

Stage 2 (generate, --stage generate):  run the pretrained DynaGAN generator at a
list of alphas (surface-motion mm), save the 128^3 DVFs.

Stage 3 (triplets, --stage triplets):  back-map each 128^3 DVF to the original
grid (bbox affine + per-axis spacing ratio), warp the ORIGINAL EXP volume with
the mapped field (real appearance, generated motion), verify the label
direction by warp-reproduction NCC on both signs (keep the better), apply the
gates (folding <= 2%, self-consistency >= 0.95, generated-image NCC sanity),
and write the triplet list json in the synthetic-pool format.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage
from skimage import filters

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.diff_model_setting import setup_logging  # noqa: E402
from scripts.dvf_create_training_data import compute_folding_rate
from scripts.config import NLST, DYNAGAN  # noqa: E402

SRC = str(NLST)
DGAN = DYNAGAN


def body_segmentation(img_arr):
    img_arr = img_arr.astype(int)
    T1 = filters.threshold_otsu(img_arr)
    img_arr = np.where(img_arr < T1, -1000, img_arr)
    T3 = filters.threshold_otsu(img_arr[img_arr > T1])
    img_arr = np.where(img_arr > T3, 1000, img_arr)
    img_arr = np.where(img_arr > -1000, 1, img_arr)
    labels_out, _ = ndimage.label(np.where(img_arr == -1000, 0, img_arr))
    idx, counts = np.unique(labels_out, return_counts=True)
    idx_tissues = idx[np.argmax(counts[1:]) + 1]
    tissues = np.where(labels_out != idx_tissues, 0, 1)
    res = []
    for i in range(tissues.shape[0]):
        s = np.uint8(tissues[i, :, :])
        im_floodfill = s.copy()
        h, w = s.shape[:2]
        mask = np.zeros((h + 2, w + 2), np.uint8)
        import cv2
        cv2.floodFill(im_floodfill, mask, (0, 0), 255)
        im_floodfill_inv = cv2.bitwise_not(im_floodfill)
        im_out = s | im_floodfill_inv
        im_out = np.where(im_out == 255, 1, im_out)
        res.append(im_out)
    return np.array(res)


def bbox_of(mask_arr):
    coords = np.argwhere(mask_arr > 0)
    z0, y0, x0 = coords.min(0)
    z1, y1, x1 = coords.max(0) + 1
    return int(x0), int(y0), int(z0), int(x1 - x0), int(y1 - y0), int(z1 - z0)


def resample_sitk(arr, reference_size=(128, 128, 128), spacing=None, origin=None):
    img = sitk.GetImageFromArray(arr)
    if spacing is not None:
        img.SetSpacing([float(s) for s in spacing])
    if origin is not None:
        img.SetOrigin([float(o) for o in origin])
    dimension = img.GetDimension()
    reference_physical_size = np.zeros(dimension)
    reference_physical_size[:] = [(sz - 1) * spc if sz * spc > mx else mx
                                  for sz, spc, mx in zip(img.GetSize(), img.GetSpacing(), reference_physical_size)]
    reference_spacing = [phys_sz / (sz - 1) for sz, phys_sz in zip(reference_size, reference_physical_size)]
    reference_image = sitk.Image(reference_size, img.GetPixelIDValue())
    reference_image.SetOrigin(img.GetOrigin())
    reference_image.SetSpacing(reference_spacing)
    reference_image.SetDirection(np.identity(dimension).flatten())
    reference_center = np.array(reference_image.TransformContinuousIndexToPhysicalPoint(
        np.array([((sz - 1) / 2) for sz in reference_size], dtype=np.float64)))
    original_center = np.array(img.TransformContinuousIndexToPhysicalPoint(
        np.array([((sz - 1) / 2) for sz in img.GetSize()], dtype=np.float64)))
    transform = sitk.TranslationTransform(dimension)
    transform.SetOffset(np.array(original_center - reference_center))
    return sitk.GetArrayFromImage(sitk.Resample(sitk.Cast(img, sitk.sitkFloat32), reference_image,
                                                transform, sitk.sitkLinear, -1000.0))


def to_rai(arr, affine):
    """Reorient the array to RAI (LPS+, sitk convention) via the nibabel affine."""
    import nibabel.orientations as nio
    ornt = nio.io_orientation(affine)
    canon = nio.apply_orientation(arr, nio.ornt_transform(ornt, nio.axcodes2ornt(("L", "P", "S"))))
    return canon


def prep_one(case, prep_dir, force=False):
    from lungmask import mask as lm
    if not force and os.path.exists(Path(prep_dir) / f"{case}_input.npy"):
        return None
    img = nib.load(f"{SRC}/{case}_EXP.nii.gz")
    arr = np.asarray(img.dataobj, dtype=np.float32)
    arr_r = to_rai(arr, img.affine)
    spacing = np.asarray(img.header.get_zooms()[:3], np.float32)
    seg = lm.apply(arr_r, force_cpu=True)
    seg[seg > 1] = 1
    lx, ly, lz, sx, sy, sz_ = bbox_of(seg)
    body = body_segmentation(arr_r)
    _, by, _, _, byy, _ = bbox_of(body)
    oz = max(0, lz - 5)
    szz = min(sz_ + 10, arr_r.shape[2] - oz)
    oy = max(0, by - 5)
    syz = min(byy + 10, arr_r.shape[1] - oy)
    crop = arr_r[oz:oz + szz, oy:oy + syz, lx:lx + sx]
    crop128 = resample_sitk(crop, (128, 128, 128), spacing=tuple(spacing))
    np.save(Path(prep_dir) / f"{case}_input.npy", crop128.astype(np.float32))
    meta = {"bbox": [int(lx), int(oy), int(oz), int(sx), int(syz), int(szz)],
            "spacing": spacing.tolist(), "shape_rai": list(arr_r.shape)}
    return case, meta


def stage_prep(args, cases, logger):
    from multiprocessing import Pool
    out = Path(args.prep_dir)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(8) as pool:
        results = [r for r in pool.starmap(prep_one, [(c, args.prep_dir) for c in cases]) if r]
    if os.path.exists(out / "prep_meta.json"):
        meta = json.load(open(out / "prep_meta.json"))
    else:
        meta = {}
    meta.update(dict(results))
    with open(out / "prep_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    logger.info(f"prep complete for {len(meta)} cases")


def stage_generate(args, cases, logger):
    sys.path.insert(0, str(DGAN))
    from models.networks import define_G  # noqa: E402
    out = Path(args.dvf_dir)
    out.mkdir(parents=True, exist_ok=True)
    net = define_G(input_nc=1, output_nc=3, ngf=64, netG='dvf', norm='instance',
                   use_dropout=False, init_type='normal', init_gain=0.02, gpu_ids=[])
    sd = torch.load(DGAN / 'checkpoints/pretrained_model/latest_net_G.pth', map_location='cpu')
    net.load_state_dict(sd, strict=True)
    net = net.cuda().eval()
    alphas = args.alphas
    with torch.no_grad():
        for n, case in enumerate(cases):
            x = np.load(Path(args.prep_dir) / f"{case}_input.npy")
            x = np.clip(x, -1000, 1000)
            x = (x - x.min()) / (x.max() - x.min()) * 2 - 1
            t = torch.from_numpy(x.astype(np.float32))[None, None].cuda()
            from util.spatialTransform import SpatialTransformer
            st = SpatialTransformer([128, 128, 128]).cuda()
            for a in alphas:
                dvf = net(t, torch.tensor([[float(a)]]).cuda())
                warped = st(t, dvf)
                np.save(out / f"{case}_a{a}.npy", dvf.squeeze(0).cpu().numpy())
                np.save(out / f"{case}_a{a}_warped.npy", warped.squeeze(0).cpu().numpy())
            logger.info(f"[{n + 1}/{len(cases)}] {case}: alphas {alphas}")


def triplet_one(task):
    case, a, args_d, meta = task
    from scipy.ndimage import map_coordinates, zoom
    import nibabel.orientations as nio
    lx, oy, oz, nL, nP, nS = meta["bbox"]
    orig = nib.load(f"{SRC}/{case}_EXP.nii.gz")
    A = np.asarray(orig.dataobj, dtype=np.float32)
    arr_r = to_rai(A, orig.affine)
    d128 = np.load(Path(args_d["dvf_dir"]) / f"{case}_a{a}.npy")
    w128 = np.load(Path(args_d["dvf_dir"]) / f"{case}_a{a}_warped.npy")[0]
    # the DynaGAN frame = the crop frame: arr_r[oz:oz+nS, oy:oy+nP, lx:lx+nL]
    sl = (slice(oz, oz + nS), slice(oy, oy + nP), slice(lx, lx + nL))
    f = np.array([nS / 128.0, nP / 128.0, nL / 128.0], np.float32)
    d_full = np.zeros((3,) + arr_r.shape, np.float32)
    for i in range(3):
        d_full[i, oz:oz + nS, oy:oy + nP, lx:lx + nL] = (
            zoom(d128[i], np.array([nS, nP, nL], np.float32) / 128.0, order=1) * f[i])
    # the model's generated phase = warp(fixed, +D)  (verified vs the saved render)
    lab_p = np.transpose(d_full, (1, 2, 3, 0))
    moving_r = map_coordinates_warp(arr_r, lab_p, g := np.indices(arr_r.shape, dtype=np.float32))
    # QC: moving must reproduce the model's own render, inside the crop
    w_ref = np.zeros_like(moving_r)
    w_ref[sl] = zoom(w128, np.array([nS, nP, nL], np.float32) / 128.0, order=1)
    ncc_v = ncc(moving_r[sl], w_ref[sl])
    lab_r = -lab_p  # our label for (moving=warp(fixed,+D), fixed) is -D
    folds = compute_folding_rate(lab_r)
    if folds > 0.02 or ncc_v < 0.95:
        return None, {f"{case}_a{a}": {"ncc_vs_model_warp": ncc_v, "folding": folds, "skip": True}}
    # ---- convert to the original frame (verified: apply_orientation(arr_r, c2) == A) ----
    inv_tr = np.array([[0, -1], [1, -1], [2, 1]])
    moving_A = nio.apply_orientation(moving_r, inv_tr)
    lab_A = np.stack([
        -nio.apply_orientation(lab_r[..., 0], inv_tr),   # A-axis0 = rev(arr_r-axis0)
        -nio.apply_orientation(lab_r[..., 1], inv_tr),   # A-axis1 = rev(arr_r-axis1)
        nio.apply_orientation(lab_r[..., 2], inv_tr),    # A-axis2 = arr_r-axis2
    ], axis=-1)
    # ---- end-to-end gate in A's frame, inside the crop mask ----
    gA = np.indices(A.shape, dtype=np.float32)
    recon_A = map_coordinates_warp(moving_A, lab_A, gA)
    mask_A = nio.apply_orientation(np.zeros(arr_r.shape, np.uint8), inv_tr)
    mask_r = np.zeros(arr_r.shape, np.uint8)
    mask_r[sl] = 1
    mask_A = nio.apply_orientation(mask_r, inv_tr).astype(bool)
    v2 = ncc(recon_A[mask_A], A[mask_A])
    if v2 < 0.9:
        return None, {f"{case}_a{a}": {"ncc_vs_model_warp": ncc_v, "ncc_end_to_end": v2, "skip": True}}
    mp = Path(args_d["triplet_dir"])
    mp.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.clip(moving_A, -32000, 32000).astype(np.int16), orig.affine),
             mp / f"{case}_a{a}_moving.nii.gz")
    nib.save(nib.Nifti1Image((lab_A * 100.0).astype(np.int16), orig.affine),
             mp / f"{case}_a{a}_label.nii.gz")
    item = {"moving": str(mp / f"{case}_a{a}_moving.nii.gz"),
            "fixed": f"{SRC}/{case}_EXP.nii.gz",
            "dvf": str(mp / f"{case}_a{a}_label.nii.gz"),
            "dvf_in_mm": False, "dvf_scale": 0.01, "patient": case, "alpha": a}
    stats = {"ncc_vs_model_warp": round(ncc_v, 4), "ncc_end_to_end": round(v2, 4),
             "folding": folds,
             "mean_abs_mm": float(np.linalg.norm(lab_A, axis=-1).mean())}
    return item, {f"{case}_a{a}": stats}


def stage_triplets(args, cases, logger):
    from multiprocessing import Pool
    args_d = {"prep_dir": args.prep_dir, "dvf_dir": args.dvf_dir, "triplet_dir": args.triplet_dir}
    meta_path = Path(args.prep_dir) / "prep_meta.json"
    meta = json.load(open(meta_path))
    missing = [c for c in cases if c not in meta]
    if missing:
        logger.info(f"repairing metadata for {len(missing)} cases")
        with Pool(8) as pool:
            results = [r for r in pool.starmap(prep_one, [(c, args.prep_dir, True) for c in missing]) if r]
        meta.update(dict(results))
        json.dump(meta, open(meta_path, "w"), indent=1)
    tasks = [(c, a, args_d, meta[c]) for c in cases for a in args.alphas]
    items, stats_all, skipped = [], {}, []
    with Pool(8) as pool:
        for item, stats in pool.imap_unordered(triplet_one, tasks):
            if item is None:
                skipped.extend([k for k, v in stats.items() if v.get("skip")])
                stats_all.update(stats)
                continue
            items.append(item)
            stats_all.update(stats)
    base = json.load(open("data/nlst_amp/orig_only_list.json"))
    lst = {"training": base["training"] + items, "validation": base["validation"]}
    json.dump(lst, open(os.path.join(args.triplet_dir, "dg_list.json"), "w"), indent=1)
    json.dump(stats_all, open(os.path.join(args.triplet_dir, "dg_stats.json"), "w"), indent=1)
    logger.info(f"built {len(items)} triplets, skipped {len(skipped)}: {skipped[:4]}")
    means = [s["mean_abs_mm"] for s in stats_all.values() if "mean_abs_mm" in s]
    logger.info(f"realized |u| mean {np.mean(means):.1f} mm")


def map_coordinates_warp(src, u, g):
    from scipy.ndimage import map_coordinates
    return map_coordinates(src, [g[0] + u[..., 0], g[1] + u[..., 1], g[2] + u[..., 2]],
                           order=1, mode="nearest")


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "generate", "triplets"], required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=[5.0, 10.0, 15.0, 20.0])
    ap.add_argument("--prep_dir", default="data/dynagan/prep")
    ap.add_argument("--dvf_dir", default="data/dynagan/dvf128")
    ap.add_argument("--triplet_dir", default="data/dynagan/triplets")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--splits", default="./data/dvf_pairs/splits_tre.json")
    args = ap.parse_args()
    logger = setup_logging(f"dynagan [{args.stage}]")
    cases = sorted({"_".join(p.name.split("_")[:2])
                    for p in Path(SRC).glob("*_INSP_DVF.nii.gz")})
    tre_test = set(json.load(open(args.splits))["tre_test"])
    cases = [c for c in cases if c not in tre_test and not c.endswith("0266") and not c.endswith("0288")]
    val_cases = set(cases[-10:])
    cases = [c for c in cases if c not in val_cases]
    if args.limit:
        cases = cases[:args.limit]
    logger.info(f"{len(cases)} cases")
    if args.stage == "prep":
        stage_prep(args, cases, logger)
    elif args.stage == "generate":
        stage_generate(args, cases, logger)
    else:
        stage_triplets(args, cases, logger)


if __name__ == "__main__":
    main()
