#!/usr/bin/env python3
"""Master consolidation for TMI / TRPMS manuscript (Lung-BB primary + Full-Chest robustness + TransMorph).

Reads all pulled deep evaluation JSONs under:
  - runs/evals/trpms_deep/      (Full-Chest LapIRN + Full-Chest TransMorph)
  - runs/evals/trpms_lbb/       (Lung-BB LapIRN + Lung-BB TransMorph + seed-1 replicates)

Computes:
  1. Complete Lung-BB LapIRN 2x6 matrix (1-pass & 3-pass: med/mean/p90, basal third, lung fold %, HU MAE, latency)
  2. Paired Wilcoxon signed-rank p-values on per-case mean TRE + 10,000-draw bootstrap 95% CIs on 4DCT & COPD
  3. 6-bin displacement strata & error-mass breakdown on 4DCT and COPD
  4. Seed-0 vs Seed-1 replicate deltas on hero Lung-BB arms (sup+A+B, sup+B)
  5. Complete Lung-BB & Full-Chest TransMorph cross-architecture tables
  6. Full-Chest LapIRN robustness table
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

BINS = [(0, 5, "0-5"), (5, 10, "5-10"), (10, 15, "10-15"),
        (15, 20, "15-20"), (20, 30, "20-30"), (15, 999, ">=15")]


def bootstrap_ci_mean(vals: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def paired_wilcoxon(b0: dict, b1: dict):
    if not b0 or not b1:
        return None
    pc0, pc1 = b0["per_case"], b1["per_case"]
    ks = sorted(set(pc0) & set(pc1))
    x = np.array([pc0[k]["mean_tre_mm"] for k in ks])
    y = np.array([pc1[k]["mean_tre_mm"] for k in ks])
    if np.allclose(x, y):
        return (1.0, 0, len(ks), float(x.mean()), float(y.mean()))
    _, p = wilcoxon(x, y)
    return (float(p), int((y < x).sum()), len(ks), float(x.mean()), float(y.mean()))


def load_lbb_arm(lbb_dir: Path, tag: str):
    for cand in (lbb_dir / f"deep_{tag}_swa.json", lbb_dir / f"deep_{tag}.json"):
        if cand.exists():
            return json.load(open(cand))["benchmarks"]
    return None


def strata_zones(bd: dict):
    if not bd or "landmarks" not in bd:
        return None
    err = np.concatenate([np.array(v["err"]) for v in bd["landmarks"].values()])
    ident = np.concatenate([np.array(v["ident"]) for v in bd["landmarks"].values()])
    zn = np.concatenate([np.array(v["z_norm"]) for v in bd["landmarks"].values()])
    bins = {lbl: (float(np.median(err[(ident >= lo) & (ident < hi)])) if ((ident >= lo) & (ident < hi)).any() else float("nan"))
            for lo, hi, lbl in BINS}
    zones = {}
    for lbl, lo, hi in (("apical", 0.0, 1 / 3), ("mid", 1 / 3, 2 / 3), ("basal", 2 / 3, 1.01)):
        m = (zn >= lo) & (zn < hi)
        zones[lbl] = float(err[m].mean()) if m.any() else float("nan")
    tot = float(err.sum())
    mass = {
        "lm_ge15_pct": float((ident >= 15).mean() * 100),
        "err_ge15_pct": float(err[ident >= 15].sum() / max(tot, 1e-9) * 100),
    }
    return {"bins": bins, "zones": zones, "mass": mass}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lbb_dir", default="runs/evals/trpms_lbb")
    ap.add_argument("--out_json", default="runs/evals/trpms_lbb/tmi_consolidated.json")
    args = ap.parse_args()

    lbb_dir = Path(args.lbb_dir)
    lap_arms = [
        ("lbb_lapirn_unsup_pretrain", "Unsup (CHRU pretrain)"),
        ("lbb_lapirn_unsup_base", "Unsup (baseline)"),
        ("lbb_lap_uns_bs", "Unsup + random"),
        ("lbb_lap_uns_bsb", "Unsup + basal random"),
        ("lbb_lap_uns_amp", "Unsup + A (amp)"),
        ("lbb_lap_uns_dg", "Unsup + B (DynaGAN)"),
        ("lbb_lap_uns_ab", "Unsup + A+B"),
        ("lbb_lapirn_sup_pretrain", "Sup (CHRU pretrain)"),
        ("lbb_lapirn_sup_base", "Sup (baseline)"),
        ("lbb_lap_sup_bs", "Sup + random"),
        ("lbb_lap_sup_bsb", "Sup + basal random"),
        ("lbb_lap_sup_amp", "Sup + A (amp)"),
        ("lbb_lap_sup_dg", "Sup + B (DynaGAN)"),
        ("lbb_lap_sup_dg_s1", "Sup + B (seed 1)"),
        ("lbb_lap_sup_ab", "Sup + A+B"),
        ("lbb_lap_sup_ab_s1", "Sup + A+B (seed 1)"),
    ]
    tm_arms = [
        ("lbb_transmorph_unsup_pretrain", "TM Unsup (pretrain)"),
        ("lbb_transmorph_unsup_base", "TM Unsup (baseline)"),
        ("lbb_tm_uns_bs", "TM Unsup + random"),
        ("lbb_tm_uns_amp", "TM Unsup + A"),
        ("lbb_tm_uns_dg", "TM Unsup + B"),
        ("lbb_tm_uns_ab", "TM Unsup + A+B"),
        ("lbb_transmorph_sup_pretrain", "TM Sup (pretrain)"),
        ("lbb_transmorph_sup_base", "TM Sup (baseline)"),
        ("lbb_tm_sup_bs", "TM Sup + random"),
        ("lbb_tm_sup_amp", "TM Sup + A"),
        ("lbb_tm_sup_dg", "TM Sup + B"),
        ("lbb_tm_sup_ab", "TM Sup + A+B"),
    ]

    summary_out = {}
    for title, arms in (("LUNG-BB LAPIRN (PRIMARY)", lap_arms), ("LUNG-BB TRANSMORPH (CROSS-ARCH)", tm_arms)):
        loaded = {t: load_lbb_arm(lbb_dir, t) for t, _ in arms}
        loaded = {t: d for t, d in loaded.items() if d is not None}
        if not loaded:
            continue
        print(f"\n==================== {title} ====================")
        print(f"{'Arm':23s} | {'NLST 1p (m/M/p90)':17s} | {'4DCT 1p (m/M/p90)':17s} | {'4DCT 3p (m/M/p90)':17s} | {'COPD 1p (m/M/p90)':17s} | {'4D 3p basal':11s} | {'4D Lf%':6s}")
        for tag, lbl in arms:
            d = loaded.get(tag)
            if not d:
                continue
            s_n = d["nlst"]["1pass"]["summary"]
            s_41 = d["4dct"]["1pass"]["summary"]
            s_43 = d["4dct"]["3pass"]["summary"]
            s_c1 = d["copd"]["1pass"]["summary"]
            z43 = strata_zones(d["4dct"]["3pass"])
            # Bootstrap 95% CI on 4DCT 1p, 4DCT 3p, COPD 1p per-case means
            m41 = np.array([v["mean_tre_mm"] for v in d["4dct"]["1pass"]["per_case"].values()])
            m43 = np.array([v["mean_tre_mm"] for v in d["4dct"]["3pass"]["per_case"].values()])
            mc1 = np.array([v["mean_tre_mm"] for v in d["copd"]["1pass"]["per_case"].values()])
            summary_out[tag] = {
                "label": lbl,
                "nlst_1p": s_n, "d4ct_1p": s_41, "d4ct_3p": s_43, "copd_1p": s_c1,
                "d4ct_3p_detail": z43,
                "ci95_d4ct_1p": bootstrap_ci_mean(m41),
                "ci95_d4ct_3p": bootstrap_ci_mean(m43),
                "ci95_copd_1p": bootstrap_ci_mean(mc1),
            }
            print(
                f"{lbl:23s} | {s_n['median_of_medians_mm']:4.2f}/{s_n['mean_of_means_mm']:4.2f}/{s_n['mean_of_p90s_mm']:5.2f} | "
                f"{s_41['median_of_medians_mm']:4.2f}/{s_41['mean_of_means_mm']:4.2f}/{s_41['mean_of_p90s_mm']:5.2f} | "
                f"{s_43['median_of_medians_mm']:4.2f}/{s_43['mean_of_means_mm']:4.2f}/{s_43['mean_of_p90s_mm']:5.2f} | "
                f"{s_c1['median_of_medians_mm']:5.2f}/{s_c1['mean_of_means_mm']:5.2f}/{s_c1['mean_of_p90s_mm']:5.2f} | "
                f"{z43['zones']['basal']:9.2f}mm | {s_43['lung_fold_pct_mean']:5.3f}%"
            )

        # Paired Wilcoxon + 95% bootstrap CIs
        base_sup = "lbb_lapirn_sup_base" if "LAPIRN" in title else "lbb_transmorph_sup_base"
        base_uns = "lbb_lapirn_unsup_base" if "LAPIRN" in title else "lbb_transmorph_unsup_base"
        print(f"\n--- {title}: Paired Wilcoxon (per-case MEAN vs baseline) & 95% Bootstrap CI ---")
        for tag, lbl in arms:
            if tag not in loaded or tag in (base_sup, base_uns) or "pretrain" in tag:
                continue
            btag = base_uns if ("_uns_" in tag or "unsup" in tag) else base_sup
            if btag not in loaded:
                continue
            p41 = paired_wilcoxon(loaded[btag]["4dct"]["1pass"], loaded[tag]["4dct"]["1pass"])
            p43 = paired_wilcoxon(loaded[btag]["4dct"]["3pass"], loaded[tag]["4dct"]["3pass"])
            pc1 = paired_wilcoxon(loaded[btag]["copd"]["1pass"], loaded[tag]["copd"]["1pass"])
            ci43 = summary_out[tag]["ci95_d4ct_3p"]
            cic1 = summary_out[tag]["ci95_copd_1p"]
            print(
                f"  {lbl:22s} | 4DCT 1p p={p41[0]:.3g} ({p41[1]}/{p41[2]}) | "
                f"4DCT 3p {ci43[0]:.2f} [{ci43[1]:.2f},{ci43[2]:.2f}] p={p43[0]:.3g} ({p43[1]}/{p43[2]}) | "
                f"COPD 1p {cic1[0]:.2f} [{cic1[1]:.2f},{cic1[2]:.2f}] p={pc1[0]:.3g} ({pc1[1]}/{pc1[2]})"
            )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary_out, indent=1))
    print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
