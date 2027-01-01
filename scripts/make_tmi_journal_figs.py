#!/usr/bin/env python3
"""Generate publication-grade figures for the updated TRPMS / TMI journal manuscript:
  1. fig_strata.pdf    : (a) 6-bin displacement-stratified median TRE on DIR-Lab 4DCT (Lung-BB LapIRN 3-pass)
                         (b) Cranio-caudal lung-zone mean TRE (apical / middle / basal thirds) vs 2.5 mm slice tolerance
  2. fig_copd.pdf      : Per-case mean TRE across all 10 DIR-Lab COPD cases (Lung-BB LapIRN 1-pass),
                         showing individual patient outcomes transparently
  3. fig_crossarch.pdf : Cross-architecture generalization (LapIRN vs TransMorph on standardized Lung-BB 4DCT,
                         per-case mean TRE with 95% bootstrap confidence intervals)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LBB_DIR = Path("runs/evals/trpms_lbb")
OUT_DIR = Path("runs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def load_lbb(tag: str) -> dict:
    for p in (LBB_DIR / f"deep_{tag}_swa.json", LBB_DIR / f"deep_{tag}.json"):
        if p.exists():
            return json.load(open(p))["benchmarks"]
    raise FileNotFoundError(tag)


def boot_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    m = vals[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(vals.mean()), float(vals.mean() - lo), float(hi - vals.mean())


def make_fig_strata():
    bins = [(0, 5, "0–5"), (5, 10, "5–10"), (10, 15, "10–15"), (15, 20, "15–20"), (20, 30, "20–30")]
    series = [
        ("lbb_lapirn_unsup_w5_base", "Unsupervised", "#C0392B", "o", "-"),
        ("lbb_lap_uns_w5_ab", "Unsupervised + A+B", "#E67E22", "s", "--"),
        ("lbb_lapirn_sup_base", "Supervised", "#5DADE2", "o", "-"),
        ("lbb_lap_sup_bs", "Supervised + random", "#95A5A6", "^", ":"),
        ("lbb_lap_sup_bsb", "Supervised + basal random", "#7F8C8D", "v", ":"),
        ("lbb_lap_sup_dg", "Supervised + B (DynaGAN)", "#2471A3", "s", "-"),
        ("lbb_lap_sup_ab", "Supervised + A+B", "#154360", "D", "-"),
    ]

    # Count landmarks per bin from one file
    ref_lm = load_lbb("lbb_lapirn_sup_base")["4dct"]["3pass"]["landmarks"]
    ref_id = np.concatenate([np.array(v["ident"]) for v in ref_lm.values()])
    counts = [int(((ref_id >= lo) & (ref_id < hi)).sum()) for lo, hi, _ in bins]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.05), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): 5-bin displacement strata (3-pass)
    x = np.arange(len(bins))
    ax1.axvspan(2.5, 4.4, color="#EEF3F8", zorder=0)
    for tag, lbl, col, mk, ls in series:
        lm = load_lbb(tag)["4dct"]["3pass"]["landmarks"]
        err = np.concatenate([np.array(v["err"]) for v in lm.values()])
        idn = np.concatenate([np.array(v["ident"]) for v in lm.values()])
        ys = [float(np.median(err[(idn >= lo) & (idn < hi)])) for lo, hi, _ in bins]
        lw = 2.0 if tag in ("lbb_lap_sup_ab", "lbb_lap_sup_dg") else 1.35
        ax1.plot(x, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.5)

    ax1.axhline(2.5, color="#444444", linestyle="--", linewidth=0.8, alpha=0.7)
    ax1.text(0.05, 2.75, "2.5 mm (1 slice)", fontsize=6.8, color="#444444")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{lbl}\n(n={n})" for (_, _, lbl), n in zip(bins, counts)])
    ax1.set_xlabel("Landmark displacement magnitude (mm)")
    ax1.set_ylabel("Median TRE (mm)")
    ax1.set_yscale("log")
    ax1.set_yticks([1, 2, 5, 10, 20])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_ylim(0.85, 36)
    ax1.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax1.set_title("(a) Displacement-stratified error (4DCT, 3-pass)")
    ax1.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, loc="upper left", ncol=1)

    # Panel (b): Cranio-caudal lung-zone thirds (mean TRE, 3-pass)
    zone_arms = [
        ("lbb_lapirn_unsup_w5_base", "Unsup", "#C0392B"),
        ("lbb_lap_uns_w5_ab", "Unsup+A+B", "#E67E22"),
        ("lbb_lapirn_sup_base", "Sup", "#5DADE2"),
        ("lbb_lap_sup_bsb", "Sup+basal", "#7F8C8D"),
        ("lbb_lap_sup_dg", "Sup+B", "#2471A3"),
        ("lbb_lap_sup_ab", "Sup+A+B", "#154360"),
    ]
    z_labels = ["Apical third", "Middle third", "Basal third\n(diaphragm)"]
    z_bounds = [(0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01)]
    zx = np.arange(3)
    w = 0.13
    for i, (tag, lbl, col) in enumerate(zone_arms):
        lm = load_lbb(tag)["4dct"]["3pass"]["landmarks"]
        err = np.concatenate([np.array(v["err"]) for v in lm.values()])
        zn = np.concatenate([np.array(v["z_norm"]) for v in lm.values()])
        vals = [float(err[(zn >= lo) & (zn < hi)].mean()) for lo, hi in z_bounds]
        offset = (i - (len(zone_arms) - 1) / 2.0) * w
        ax2.bar(zx + offset, vals, width=w * 0.92, label=lbl, color=col, edgecolor="none")

    ax2.axhline(2.5, color="#444444", linestyle="--", linewidth=0.85, alpha=0.8)
    ax2.set_xticks(zx)
    ax2.set_xticklabels(z_labels)
    ax2.set_ylabel("Mean TRE (mm)")
    ax2.set_ylim(0, 10.6)
    ax2.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax2.set_title("(b) Cranio-caudal lung zones (4DCT, 3-pass)")
    ax2.legend(frameon=False, loc="upper left", ncol=2, columnspacing=0.8)

    fig.tight_layout(pad=0.8)
    out = OUT_DIR / "fig_strata.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


def make_fig_copd():
    cases = [f"copd{i}" for i in range(1, 11)]
    arms = [
        ("lbb_lapirn_unsup_w5_base", "Unsupervised", "#C0392B", "o", "--"),
        ("lbb_lapirn_sup_base", "Supervised", "#5DADE2", "o", "-"),
        ("lbb_lap_sup_amp", "Supervised + A", "#1F8A70", "^", "-"),
        ("lbb_lap_sup_dg", "Supervised + B", "#2471A3", "s", "--"),
        ("lbb_lap_sup_ab", "Supervised + A+B", "#154360", "D", "-"),
    ]
    lm_ref = load_lbb("lbb_lapirn_sup_base")["copd"]["1pass"]["landmarks"]
    ident = [float(np.mean(lm_ref[c]["ident"])) for c in cases]
    order = np.argsort(ident)
    cases_s = [cases[i] for i in order]
    ident_s = [ident[i] for i in order]

    fig, ax = plt.subplots(figsize=(3.55, 2.75))
    x = np.arange(len(cases_s))
    ax.plot(x, ident_s, label="Identity (unregistered)", color="#B0B0B0", marker="x", linestyle=":", linewidth=1.2)
    for tag, lbl, col, mk, ls in arms:
        pc = load_lbb(tag)["copd"]["1pass"]["per_case"]
        ys = [pc[c]["mean_tre_mm"] for c in cases_s]
        lw = 2.0 if tag == "lbb_lap_sup_ab" else 1.25
        ax.plot(x, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.2)

    ax.axhline(3.0, color="#444444", linestyle="--", linewidth=0.75, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("copd", "C") for c in cases_s])
    ax.set_xlabel("DIR-Lab COPD case (ordered by initial displacement)")
    ax.set_ylabel("Per-case mean TRE (mm)")
    ax.set_ylim(0, 39.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.5, columnspacing=0.6)
    fig.tight_layout(pad=0.5)
    out = OUT_DIR / "fig_copd.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


def make_fig_crossarch():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), sharey=True)
    cats = ["Baseline", "+ random", "+ A", "+ B", "+ A+B"]
    x = np.arange(len(cats))
    w = 0.34

    panels = [
        (ax1, "(a) LapIRN (3-level CNN pyramid, 4DCT 1-pass)",
         ["lbb_lapirn_unsup_w5_base", "lbb_lap_uns_w5_rand", "lbb_lap_uns_w5_amp", "lbb_lap_uns_w5_dg", "lbb_lap_uns_w5_ab"],
         ["lbb_lapirn_sup_base", "lbb_lap_sup_bs", "lbb_lap_sup_amp", "lbb_lap_sup_dg", "lbb_lap_sup_ab"]),
        (ax2, "(b) TransMorph (3D Swin-Transformer, 4DCT 1-pass)",
         ["lbb_transmorph_unsup_base", "lbb_tm_uns_bs", "lbb_tm_uns_amp", "lbb_tm_uns_dg", "lbb_tm_uns_ab"],
         ["lbb_transmorph_sup_base", "lbb_tm_sup_bs", "lbb_tm_sup_amp", "lbb_tm_sup_dg", "lbb_tm_sup_ab"]),
    ]

    for ax, title, u_tags, s_tags in panels:
        u_m, u_lo, u_hi = [], [], []
        s_m, s_lo, s_hi = [], [], []
        for ut, st in zip(u_tags, s_tags):
            uv = np.array([v["mean_tre_mm"] for v in load_lbb(ut)["4dct"]["1pass"]["per_case"].values()])
            sv = np.array([v["mean_tre_mm"] for v in load_lbb(st)["4dct"]["1pass"]["per_case"].values()])
            m, lo, hi = boot_ci(uv)
            u_m.append(m); u_lo.append(lo); u_hi.append(hi)
            m, lo, hi = boot_ci(sv)
            s_m.append(m); s_lo.append(lo); s_hi.append(hi)

        ax.bar(x - w / 2, u_m, width=w * 0.92, yerr=[u_lo, u_hi], capsize=2.5,
               color="#D98880", edgecolor="#922B21", linewidth=0.7, error_kw={"elinewidth": 0.8}, label="Unsupervised")
        ax.bar(x + w / 2, s_m, width=w * 0.92, yerr=[s_lo, s_hi], capsize=2.5,
               color="#5499C7", edgecolor="#1B4F72", linewidth=0.7, error_kw={"elinewidth": 0.8}, label="Supervised")
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax1.set_ylabel("Mean TRE (mm, 95% bootstrap CI)")
    ax1.set_ylim(0, 11.2)
    ax1.legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.7)
    out = OUT_DIR / "fig_crossarch.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_fig_strata()
    make_fig_copd()
    make_fig_crossarch()
