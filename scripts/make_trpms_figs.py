"""Generate the paper figures (lung illustrations + result plots).

Outputs (PDF) into $AUGREG_OUT/figures/ (see scripts/config.py):
  fig_anatomy.pdf      lung anatomy and motion (4DCT case 8): coronal
                       inspiration/expiration + displacement magnitude
  fig_mechanisms.pdf   real-lung examples of both synthesis mechanisms, on a
                       common case and a common displacement scale (mm)
  fig_plane.pdf        (a) amplitude-realism plane (b) displacement coverage
                       ECDFs (c) the generative dial saturation
  fig_strata.pdf       displacement-stratified TRE, six models
  fig_qualitative.pdf  large-deformation registration: fixed / supervised /
                       unsupervised + difference maps (4DCT case 6)
  fig_copd.pdf         per-case COPD medians

Units: every displacement magnitude is reported in physical millimetres. The
DynaGAN triplet labels are stored in voxel units on the 1.5 mm working grid
(dvf_scale 0.01, dvf_in_mm False), so their mm conversion is x1.5.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from scripts.config import OUT as OUT_ROOT, D4CT, COPD as COPD_ROOT, NLST, NLST_KEYPOINTS
OUT = OUT_ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
D4 = D4CT
COPD = COPD_ROOT
SRC = NLST
NLST_KP = NLST_KEYPOINTS
SPACING_MM = 1.5  # NLST / 4DCT working grid

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def ct(ax, arr2d, title, spacing=(1.0, 1.0), cmap="gray", vmin=-1000, vmax=500):
    """arr2d is (x, z); spacing is (sx, sz)."""
    ax.imshow(arr2d.T, cmap=cmap, vmin=vmin, vmax=vmax,
              aspect=spacing[1] / spacing[0], origin="lower", interpolation="nearest")
    ax.set_title(title, fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])


def field(ax, arr2d, title, vmax=None, cmap="turbo", spacing=(1.0, 1.0)):
    im = ax.imshow(arr2d.T, cmap=cmap, vmax=vmax, origin="lower",
                   aspect=spacing[1] / spacing[0], interpolation="nearest")
    ax.set_title(title, fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def overlay(ax, base2d, mag2d, mask2d, title, vmax, spacing=(1.0, 1.0), cmap="turbo"):
    """Grayscale anatomy with the displacement magnitude inside the mask."""
    ax.imshow(base2d.T, cmap="gray", vmin=-1000, vmax=500, origin="lower",
              aspect=spacing[1] / spacing[0], interpolation="nearest")
    m = np.ma.masked_where(~mask2d.T, mag2d.T)
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, origin="lower",
                   aspect=spacing[1] / spacing[0], interpolation="nearest", alpha=0.85)
    ax.set_title(title, fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def fig_anatomy():
    from scipy import ndimage
    t00 = np.asarray(nib.load(D4 / "NIFTI" / "case8_T00.nii.gz").dataobj, np.float32) - 1024.0
    t50 = np.asarray(nib.load(D4 / "NIFTI" / "case8_T50.nii.gz").dataobj, np.float32) - 1024.0
    u = np.asarray(nib.load(D4 / "DVFs" / "case8_T50_DVF.nii.gz").dataobj, np.float32)
    sp = np.array([0.97, 0.97, 2.5])
    mag = np.linalg.norm(u * sp[None, None, None, :], axis=-1)
    # body mask: soft tissue + bone, largest component, filled
    body = t50 > -500
    lab, n = ndimage.label(body)
    if n > 0:
        sizes = ndimage.sum(body, lab, range(1, n + 1))
        body = lab == (int(np.argmax(sizes)) + 1)
    body = ndimage.binary_fill_holes(ndimage.binary_closing(body, iterations=3))
    y = int(np.argwhere(body)[:, 1].mean())
    vmax = float(np.percentile(mag[:, y, :], 99))
    fig = plt.figure(figsize=(3.5, 3.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.12, wspace=0.05)
    ax0 = fig.add_subplot(gs[0, 0])
    ct(ax0, t00[:, y, :], "(a) inspiration", spacing=(sp[0], sp[2]))
    ax1 = fig.add_subplot(gs[0, 1])
    ct(ax1, t50[:, y, :], "(b) expiration", spacing=(sp[0], sp[2]))
    ax2 = fig.add_subplot(gs[1, :])
    im = overlay(ax2, t50[:, y, :], mag[:, y, :], body[:, y, :],
                 "(c) reference displacement magnitude (mm)",
                 vmax=vmax, spacing=(sp[0], sp[2]))
    cb = fig.colorbar(im, ax=ax2, fraction=0.035, pad=0.015)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(OUT / "fig_anatomy.pdf", bbox_inches="tight")
    plt.close(fig)
    print("fig_anatomy done")


def fig_mechanisms():
    # --- one common case (NLST_0011), one common displacement scale (mm) ---
    case = "NLST_0011"
    # amplitude extrapolation: moving inspiration, rendered fixed at alpha=2
    mvg = np.asarray(nib.load(SRC / f"{case}_INSP.nii.gz").dataobj, np.float32)
    u = np.asarray(nib.load(SRC / f"{case}_INSP_DVF.nii.gz").dataobj, np.float32)
    amp = np.asarray(nib.load(f"data/nlst_amp/a2/{case}_ampA2_fixed.nii.gz").dataobj, np.float32)
    lab_a = np.linalg.norm(2.0 * u, axis=-1) * SPACING_MM
    # generative synthesis: static expiration, generated pseudo phase
    static = np.asarray(nib.load(SRC / f"{case}_EXP.nii.gz").dataobj, np.float32)
    phase = np.asarray(nib.load(f"data/dynagan/triplets/{case}_a5.0_moving.nii.gz").dataobj, np.float32)
    lab_d = np.asarray(nib.load(f"data/dynagan/triplets/{case}_a5.0_label.nii.gz").dataobj, np.float32) / 100.0
    lab_d = np.linalg.norm(lab_d, axis=-1) * SPACING_MM
    y = mvg.shape[1] // 2
    vmax = 40.0  # shared colour range, mm
    fig = plt.figure(figsize=(7.0, 4.1))
    gs = fig.add_gridspec(2, 5, width_ratios=[0.06, 1, 1, 1, 0.045], wspace=0.06, hspace=0.30)
    rows = [
        ("(a) amplitude extrapolation",
         [("moving (INSP)", mvg),
          ("rendered fixed$_\\alpha$, $\\alpha{=}2$", amp)],
         lab_a),
        ("(b) generative synthesis",
         [("static CT (EXP)", static),
          ("pseudo respiratory phase", phase)],
         lab_d),
    ]
    ims = []
    for r, (rlab, cts, lab) in enumerate(rows):
        axl = fig.add_subplot(gs[r, 0]); axl.axis("off")
        axl.text(0.5, 0.5, rlab, rotation=90, ha="center", va="center",
                 fontsize=7.5, fontweight="bold")
        for c, (ttl, img) in enumerate(cts):
            ax = fig.add_subplot(gs[r, c + 1])
            ct(ax, img[:, y, :], ttl)
        ax = fig.add_subplot(gs[r, 3])
        ttl = f"displacement magnitude (mm)\nmean {lab.mean():.1f} mm"
        ims.append(field(ax, lab[:, y, :], ttl, vmax=vmax))
    cax = fig.add_subplot(gs[:, 4])
    cb = fig.colorbar(ims[0], cax=cax)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(OUT / "fig_mechanisms.pdf", bbox_inches="tight")
    plt.close(fig)
    print("fig_mechanisms done")


def ecdf(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    return x, np.arange(1, len(x) + 1) / len(x)


def fig_plane():
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2))
    # (a) amplitude-realism plane
    a = ax[0]
    a.axvspan(7.0, 22.9, color="tab:blue", alpha=0.10)
    a.axvspan(22.3, 45.0, color="tab:red", alpha=0.10)
    a.text(14, 0.99, "4DCT", color="tab:blue", fontsize=7)
    a.text(33, 0.99, "COPD", color="tab:red", fontsize=7)
    for x, y, lab, col, off in [(9.7, 0.90, "teacher", "tab:blue", (4, 3)),
                                (2.8, 0.90, "generative", "tab:orange", (4, -9)),
                                (13.9, 0.55, "amplified 1.5", "tab:green", (4, 3)),
                                (16.9, 0.42, "amplified 2", "tab:green", (4, 3))]:
        a.plot(x, y, "o", ms=3.5, color=col)
        a.annotate(lab, (x, y), textcoords="offset points", xytext=off, fontsize=6.5, color=col)
    a.set_xlim(0, 46); a.set_ylim(0.2, 1.05)
    a.set_xlabel("displacement amplitude (mm)", fontsize=7)
    a.set_ylabel("motion realism", fontsize=7)
    a.set_yticks([]); a.tick_params(labelsize=7)
    a.set_title("(a) synthesis sources", fontsize=7)
    # (b) coverage ECDFs
    b = ax[1]
    cases = json.load(open("data/dvf_pairs/splits_tre.json"))["tre_test"]
    nlst = np.concatenate([np.linalg.norm(np.loadtxt(NLST_KP / f"{c}_0000.csv", delimiter=",")
                                          - np.loadtxt(NLST_KP / f"{c}_0001.csv", delimiter=","),
                                          axis=1) * SPACING_MM for c in cases])
    d4 = np.concatenate([np.array(c["ident"]) for c in json.load(open("runs/evals/d4ct_strata_leg3.json"))["cases"].values()])
    cv = []
    for i in range(1, 11):
        img = nib.load(COPD / "NIFTI" / f"copd{i}_iBHCT.nii.gz")
        sp = np.asarray(img.header.get_zooms()[:3], np.float32)
        N = np.array(img.shape)
        aa = np.loadtxt(COPD / "LANDMARKS" / f"copd{i}_300_iBH_xyz_r1.txt")
        bb = np.loadtxt(COPD / "LANDMARKS" / f"copd{i}_300_eBH_xyz_r1.txt")
        cv.append(np.linalg.norm((((N - 1) - aa) - ((N - 1) - bb)) * sp, axis=1))
    copd = np.concatenate(cv)
    import glob, random
    random.seed(0)
    files = random.sample(sorted(glob.glob("data/dynagan/triplets/*_label.nii.gz")), 20)
    dg = np.concatenate([np.linalg.norm(np.asarray(nib.load(f).dataobj, np.float32) / 100.0, axis=-1).ravel()[::17]
                         * SPACING_MM for f in files])
    for vals, lab, col, ls in [(nlst, "teacher landmarks", "tab:blue", "-"),
                               (nlst * 2, "amplified $\\times 2$", "tab:green", "--"),
                               (dg, "generative", "tab:orange", "-"),
                               (d4, "DIR-Lab 4DCT", "tab:cyan", "-"),
                               (copd, "DIR-Lab COPD", "tab:red", "-")]:
        x, y = ecdf(vals)
        b.step(x, y, where="post", label=lab, color=col, ls=ls, lw=1.0)
    b.set_xscale("log"); b.set_xlim(0.4, 100); b.set_ylim(0, 1)
    b.set_xlabel("displacement magnitude (mm)", fontsize=7)
    b.set_ylabel("cumulative fraction", fontsize=7)
    b.legend(fontsize=5.6, frameon=True, framealpha=0.85, edgecolor="none",
             loc="lower right")
    b.tick_params(labelsize=7)
    b.set_title("(b) displacement coverage", fontsize=7)
    # (c) dial saturation, reported in the same physical mm as the training field
    c = ax[2]
    alphas = [1, 2, 3, 5, 10, 20, 40, 80, 160]
    dial = np.array([0.872, 1.596, 1.877, 1.912, 1.921, 1.924, 1.925, 1.926, 1.926]) * SPACING_MM
    c.plot(alphas, dial, "o-", ms=3, color="tab:orange")
    c.set_xscale("log")
    c.set_xlabel("requested amplitude $a$", fontsize=7)
    c.set_ylabel("generated mean $|D|$ (mm)", fontsize=7)
    c.tick_params(labelsize=7)
    c.set_title("(c) generative dial", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_plane.pdf")
    plt.close(fig)
    print("fig_plane done")


def fig_strata():
    edges = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 500)]
    bins = ["\u22645", "5-10", "10-15", "15-20", "20-30", ">30"]
    models = [("unsupervised", "runs/evals/d4ct_strata_usalf_fp32_best.json", "#D65F5F", "o", "-"),
              ("unsup + amplified", "runs/evals/d4ct_strata_unsup_amp_swa.json", "#E8A0A0", "^", "--"),
              ("unsup + generative", "runs/evals/d4ct_strata_unsup_dg_swa.json", "#B03A3A", "s", "-."),
              ("supervised", "runs/evals/d4ct_strata_leg3.json", "#4878CF", "o", "-"),
              ("sup + amplified", "runs/evals/d4ct_strata_swa.json", "#9DBBE0", "^", "--"),
              ("sup + generative", "runs/evals/d4ct_strata_dg_mix_swa.json", "#2E5FA3", "s", "-.")]
    base = json.load(open(models[0][1]))["cases"]
    ident = np.concatenate([np.array(c["ident"]) for c in base.values()])
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for label, f, color, mk, ls in models:
        d = json.load(open(f))["cases"]
        errs = np.concatenate([np.array(c["err"]) for c in d.values()])
        med = [np.median(errs[(ident >= lo) & (ident < hi)]) for lo, hi in edges]
        ax.plot(x, med, marker=mk, ms=3.2, color=color, label=label, ls=ls)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={int(((ident>=lo)&(ident<hi)).sum())})" for b, (lo, hi) in zip(bins, edges)], fontsize=6.5)
    ax.set_yscale("log"); ax.set_ylim(0.8, 45)
    ax.set_yticks([1, 2, 5, 10, 20, 40]); ax.set_yticklabels(["1", "2", "5", "10", "20", "40"], fontsize=7)
    ax.set_xlabel("landmark displacement bin (mm)", fontsize=7)
    ax.set_ylabel("median TRE (mm)", fontsize=7)
    ax.legend(fontsize=6.0, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_strata.pdf")
    plt.close(fig)
    print("fig_strata done")


def fig_qualitative():
    from scipy import ndimage
    base = Path("runs/qc/d4ct_sup_vs_unsup/case6")
    img = nib.load(base / "fixed_T50.nii.gz")
    sp = np.asarray(img.header.get_zooms()[:3], np.float32)
    fixed = np.asarray(img.dataobj, np.float32) - 1024.0
    moving = np.asarray(nib.load(base / "moving_T00.nii.gz").dataobj, np.float32) - 1024.0
    sup = np.asarray(nib.load(base / "sup_warped.nii.gz").dataobj, np.float32) - 1024.0
    uns = np.asarray(nib.load(base / "unsup_warped.nii.gz").dataobj, np.float32) - 1024.0
    y = fixed.shape[1] // 2
    # body mask so the residual is shown on the anatomy, not on the background
    body = fixed > -500
    lab, n = ndimage.label(body)
    if n > 0:
        sizes = ndimage.sum(body, lab, range(1, n + 1))
        body = lab == (int(np.argmax(sizes)) + 1)
    body = ndimage.binary_fill_holes(ndimage.binary_closing(body, iterations=3))
    m2 = body[:, y, :]
    d_sup = np.abs(sup - fixed)
    d_uns = np.abs(uns - fixed)
    vmax = float(np.percentile(np.concatenate([d_sup[:, y, :][m2], d_uns[:, y, :][m2]]), 99))
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.17, wspace=0.06, hspace=0.32)
    ct(ax[0, 0], fixed[:, y, :], "fixed (expiration)", spacing=(sp[0], sp[2]))
    ct(ax[0, 1], sup[:, y, :], "supervised warp", spacing=(sp[0], sp[2]))
    ct(ax[0, 2], uns[:, y, :], "unsupervised warp", spacing=(sp[0], sp[2]))
    im = overlay(ax[1, 0], fixed[:, y, :], d_sup[:, y, :], m2,
                 "|supervised $-$ fixed|", vmax=vmax, spacing=(sp[0], sp[2]), cmap="inferno")
    overlay(ax[1, 1], fixed[:, y, :], d_uns[:, y, :], m2,
            "|unsupervised $-$ fixed|", vmax=vmax, spacing=(sp[0], sp[2]), cmap="inferno")
    ct(ax[1, 2], moving[:, y, :], "moving (inspiration, unregistered)", spacing=(sp[0], sp[2]))
    p0, p1 = ax[1, 0].get_position(), ax[1, 1].get_position()
    x0, w = p0.x0, p1.x1 - p0.x0
    cax = fig.add_axes([x0 + 0.25 * w, 0.055, 0.50 * w, 0.028])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("|warp $-$ fixed| (HU)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(OUT / "fig_qualitative.pdf", bbox_inches="tight")
    plt.close(fig)
    print("fig_qualitative done")


def fig_copd():
    cases = [f"copd{i}" for i in range(1, 11)]
    series = [("supervised", "runs/evals/copd_leg3_baseline.json", "#4878CF"),
              ("sup + amplified", "runs/evals/copd_ampmix_swa.json", "#2E5FA3"),
              ("unsupervised", "runs/evals/copd_usal_48k.json", "#D65F5F")]
    x = np.arange(len(cases)); w = 0.27
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for k, (label, f, color) in enumerate(series):
        d = json.load(open(f))["per_case"]
        vals = [d[c]["median_tre_mm"] for c in cases]
        ax.bar(x + (k - 1) * w, vals, w, label=label, color=color, edgecolor="white", lw=0.3)
    ax.set_xticks(x); ax.set_xticklabels([c.replace("copd", "") for c in cases], fontsize=7)
    ax.set_xlabel("case", fontsize=7); ax.set_ylabel("median TRE (mm)", fontsize=7)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_copd.pdf")
    plt.close(fig)
    print("fig_copd done")


if __name__ == "__main__":
    fig_anatomy()
    fig_mechanisms()
    fig_plane()
    fig_strata()
    fig_qualitative()
    fig_copd()
