# AugmentedRegistration

[![Project Page](https://img.shields.io/badge/Project-Website-1b4f72.svg)](https://vhxjaouen.github.io/AugmentedRegistration/)
[![Weights on pCloud](https://img.shields.io/badge/Weights-pCloud-1f8a70.svg)](https://e.pcloud.link/publink/show?code=kZ5os57Z4eNVo3CUnzm9iJDQCrNcRbWhzr2G4IWFjRMaCejmdec5)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code, manifests, figures, and trained weights for:

> **Field-Supervised Lung CT Registration with Generative Motion Augmentation: Coverage, Realism, and Amplitude Compatibility**  
> V. Jaouen, V. Bourbonne, F. Lucia, Y.-H. Cao, P.-H. Conze, and D. Visvikis *(under review)*

**Project Website:** <https://vhxjaouen.github.io/AugmentedRegistration/>

---

## Overview

This repository reproduces the complete experimental study comparing **direct displacement-field supervision** (using dense labels from the variational teacher pTVreg) and **unsupervised image-similarity training** (numerically bounded 3D local normalized cross-correlation with $L_2$ smoothness) across:

- **Two network architectures:** LapIRN (3-level conditional Laplacian pyramid, 0.9M parameters) and TransMorph (3D Swin-Transformer hybrid, 11.7M parameters).
- **Two spatial normalization protocols:** a standardized shared-frame lung region of interest (TotalSegmentator union lung masks per patient/series, +24 mm margin, exact corner-aligned resampling) and an uncropped full-chest protocol (1.5 mm).
- **Two orthogonal motion-synthesis mechanisms + union:**
  - **Mechanism A:** parametric amplitude extrapolation of teacher fields ($\alpha \in \{1.5, 2.0\}$).
  - **Mechanism B:** conditional generative pseudo-4DCT synthesis with DynaGAN (Cao et al., *Phys. Med. Biol.* 2024).
  - **Combined (A+B):** natural union of real pairs, Mechanism A, and Mechanism B.
- **Three explicit controls:** real-only continuation, uniform random smooth B-spline warps matched per case in body-mean amplitude, and diaphragm-weighted random B-spline warps matched per case in both body-mean and 95th-percentile amplitude.
- **Iterative multi-pass composition** (1-pass and 3-pass exact backward composition) evaluated in-domain on NLST and zero-shot on DIR-Lab 4DCT (moderate free breathing) and DIR-Lab COPD (extreme breath-hold), including 6-bin displacement strata, cranio-caudal lung zones, Jacobian folding rates, intensity MAE, and bootstrap confidence intervals.

**No patient imaging data are distributed with this repository.** Public benchmarks (NLST / Learn2Reg, DIR-Lab 4DCT, DIR-Lab COPDgene) must be obtained from their respective providers. The institutional CHRU Brest 4DCT pretraining cohort is private; all 56 trained checkpoints underlying Tables I–VI are released via permanent pCloud links.

---

## Key Results (Standardized Lung-ROI, LapIRN)

| Arm | NLST 1p (med / mean / p90) | 4DCT 1p (med / mean) | **4DCT 3p (med / mean / p90)** | **4DCT Basal Third** | COPD 1p (med / mean) | 4DCT Lung Fold |
|---|---|---|---|---|---|---|
| Identity (unregistered) | 6.35 / 7.39 / 18.33 | 6.77 / 8.46 | 6.77 / 8.46 / 16.36 | 13.33 mm | 22.79 / 23.36 | 0.000% |
| Teacher (pTVreg, in-domain) | 0.60 / 0.60 / 0.66 | — | — | — | — | — |
| Unsupervised (baseline) | 0.93 / 1.93 / 5.12 | 2.30 / 4.72 | 1.91 / 4.01 / 10.43 | 7.07 mm | 18.18 / 19.16 | 0.005% |
| Unsupervised + B (DynaGAN) | 0.90 / 1.95 / 5.26 | 2.15 / 4.28 | 1.83 / 3.64 / 9.48 | 5.83 mm | 17.93 / 18.38 | 0.004% |
| Unsupervised + A+B | 0.90 / 1.88 / 4.98 | 2.03 / 4.12 | 1.75 / 3.45 / 8.95 | 5.43 mm | 14.87 / 17.72 | 0.004% |
| Supervised (baseline) | 0.86 / 1.27 / 2.45 | 1.81 / 3.31 | 1.67 / 2.86 / 6.59 | 3.88 mm | 15.96 / 14.68 | 0.002% |
| Supervised + random (uniform) | 0.77 / 1.19 / 2.27 | 1.77 / 3.52 | 1.48 / 2.79 / 7.32 | 4.09 mm | 16.48 / 15.11 | 0.000% |
| Supervised + basal random (p95) | 0.83 / 1.25 / 2.42 | 1.84 / 3.73 | 1.54 / 2.96 / 7.45 | 4.49 mm | 16.75 / 15.91 | 0.078% |
| Supervised + A (amp.) | **0.80 / 1.15 / 2.10** | 1.72 / 3.24 | 1.64 / 2.90 / 6.66 | 3.90 mm | 12.79 / 13.99 | 0.005% |
| **Supervised + B (DynaGAN)** | 0.80 / 1.20 / 2.34 | **1.56 / 2.73** | **1.41 / 2.17 / 4.83** | **2.56 mm** | 14.16 / 13.78 | 0.045% |
| **Supervised + A+B** | 0.81 / 1.19 / 2.27 | **1.54 / 2.66** | **1.44 / 2.13 / 4.65** | **2.41 mm** | **10.67 / 11.78** | **0.031%** |

---

## Trained Weights (Permanent pCloud Links)

All **56 checkpoints** (Tables I–VI) are hosted permanently on pCloud — see [`models/README.md`](models/README.md) for the complete catalog and SHA-256 checksums:

- **Full weights folder:** [pCloud — AugmentedRegistration Models](https://e.pcloud.link/publink/show?code=kZ5os57Z4eNVo3CUnzm9iJDQCrNcRbWhzr2G4IWFjRMaCejmdec5)
- **LapIRN Standardized Lung-ROI (16 ckpts, 53 MB):** [Download `.tar.gz`](https://e.pcloud.link/publink/show?code=XZCos57ZQCdaLWc6iqkYn9mkqSes5jgOOLAWufz4QO4EHS2347GY)
- **LapIRN Full-Chest Robustness (18 ckpts, 92 MB):** [Download `.tar.gz`](https://e.pcloud.link/publink/show?code=XZxos57ZGvYoRYG44rHAF7QtmzOudXG8SQi0YpU47P3ExEV9Toau)
- **TransMorph Standardized Lung-ROI (12 ckpts, 498 MB):** [Download `.tar.gz`](https://e.pcloud.link/publink/show?code=XZwos57ZQnV7ntb3OKJk8Jn34B1BHkTS9YQ36rRBBFnpzXVOXVay)
- **TransMorph Full-Chest (10 ckpts, 415 MB):** [Download `.tar.gz`](https://e.pcloud.link/publink/show?code=XZKos57Zv0PHHNAJvPVIaaQyrkEybfwPGLDbnoWzf6k8H9GdLf9F)
- **Primary single-file checkpoints:** [`lapirn_lung_roi_sup_ab.pt`](https://e.pcloud.link/publink/show?code=XZlos57Z68mUNMw8PbfnX3Ct9JHQpflS7iMX7bnMFL56GH6YX5S4) (3.6 MB) · [`lapirn_lung_roi_sup_dynagan.pt`](https://e.pcloud.link/publink/show?code=XZdos57ZKpPFmNfVyO032L6TufvzlY1XdRTB3zkQVfxz1VJfcbbX) (3.6 MB)

---

## Installation & Data Configuration

Python 3.10+ with CUDA-enabled PyTorch (a single 24 GB GPU is sufficient):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Set environment variables pointing to your local dataset directories (see `scripts/config.py`):

```bash
export AUGREG_DATA=/path/to/data
export AUGREG_NLST=$AUGREG_DATA/NLST
export AUGREG_NLST_KP=$AUGREG_DATA/NLST_keypoints
export AUGREG_D4CT=$AUGREG_DATA/dirlab_4DCT
export AUGREG_COPD=$AUGREG_DATA/dirlab_COPDgene
export DYNAGAN_ROOT=external/Dynagan  # only required to regenerate DynaGAN pools
```

---

## Repository Structure

```text
scripts/
  config.py                      Environment-variable dataset paths
  grid_utils.py                  Shared physical resampling and folding-rate utilities
  lapirn/                        LapIRN 3-level Laplacian pyramid implementation
  transmorph.py                  3D Swin-Transformer TransMorph implementation
  train_dvf_registration.py      Unified trainer (LapIRN & TransMorph; L1 & SafeLNCC3D + L2)
  lung_bb_step1_segment.py       TotalSegmentator shared per-patient union lung masks
  lung_bb_step2_build.py         Corner-aligned lung-ROI cropping + pre-flight gates
  amplify_nlst_pool.py           Mechanism A: amplitude-extrapolated pool builder
  dynagan_pipeline.py            Mechanism B: DynaGAN pseudo-4DCT synthesis + quality gates
  dynagan_dial.py                DynaGAN amplitude-dial saturation diagnostic (Fig. 8c)
  build_bspline_pool.py          Control 1: uniform random smooth B-spline pool
  build_bspline_basal_pool.py    Control 2: basal-weighted p95-matched random B-spline pool
  lung_bb_eval.py                Unified lung-ROI evaluator (1-/2-/3-pass, strata, zones, Jacobian)
  trpms_deep_eval.py             Unified full-chest evaluator (TRE, strata, zones, Jacobian, MAE)
  dvf_eval_{tre,4dct,copd}.py    Individual benchmark landmark evaluators
  d4ct_landmark_strata.py        Per-landmark displacement stratification
  trpms_consolidate_tmi.py       Wilcoxon tests & 10,000-draw bootstrap 95% CIs
  make_tmi_journal_figs.py       Reproduces Figs. 4, 6, and 7
  make_trpms_figs.py             Reproduces Figs. 1, 3, 5, and 8
manifests/                       Sanitized training-pool and split manifests
models/                          Permanent pCloud download catalog & SHA-256 checksums
docs/                            Companion GitHub Pages project website
dynagan/                         Instructions for obtaining the pretrained DynaGAN generator
```

---

## Reproducing the Study

### 1. Build Standardized Shared-Frame Lung-ROI Data
```bash
python -m scripts.lung_bb_step1_segment --data_root $AUGREG_DATA --out_dir data/lung_roi_masks
python -m scripts.lung_bb_step2_build --bboxes data/lung_roi_masks/bboxes.json \
    --data_root $AUGREG_DATA --manifest_dir manifests --out_dir data/lung_roi
```

### 2. Build Motion-Synthesis and Random-Control Pools
```bash
# Mechanism A: amplitude extrapolation (alpha in {1.5, 2.0})
python -m scripts.amplify_nlst_pool --alpha 2 --src_dir $AUGREG_NLST --out_dir data/nlst_amp

# Mechanism B: DynaGAN generative pseudo-4DCT synthesis
python -m scripts.dynagan_pipeline --stage prep
python -m scripts.dynagan_pipeline --stage generate --alphas 5 10 15 20
python -m scripts.dynagan_pipeline --stage triplets

# Non-generative controls (uniform & basal-weighted p95-matched random B-splines)
python -m scripts.build_bspline_pool --out_dir data/bspline/triplets
python -m scripts.build_bspline_basal_pool --src_dir $AUGREG_NLST --out_root data/bspline_basal
```

### 3. Train Models (LapIRN or TransMorph; Supervised or Unsupervised)
```bash
# Supervised LapIRN + combined pool (A+B), 16k iterations
python -m scripts.train_dvf_registration --data_mode synthetic --arch lapirn --finetune_full \
    --synthetic_list manifests/combined_ab_list.json --synthetic_dir . \
    --init_lapirn_from models/lapirn_lung_roi/lapirn_lung_roi_sup_base.pt \
    --imgshape 224,192,224 --stage_iters 0,0,16000 --val_iters 2000 --lr 1e-4 \
    --ncc_weight 0.0 --dvf_weight 1.0 --tv_weight 0.0 --seed 0 \
    --output models/my_sup_ab.pt

# Unsupervised TransMorph + DynaGAN (B), 16k iterations
python -m scripts.train_dvf_registration --data_mode synthetic --arch transmorph --channels 48 \
    --synthetic_list manifests/dg_mix_list.json --synthetic_dir . \
    --init_lapirn_from models/transmorph_lung_roi/transmorph_lung_roi_unsup_base.pt \
    --imgshape 224,192,224 --stage_iters 0,0,16000 --val_iters 2000 --lr 1e-4 \
    --tv_type l2 --tv_weight 1.0 --ncc_weight 1.0 --dvf_weight 0.0 --seed 0 \
    --output models/my_tm_unsup_b.pt
```

### 4. Evaluate (1-/2-/3-Pass TRE, Strata, Cranio-Caudal Zones, Topology, Latency)
```bash
# Standardized lung-ROI unified evaluation (1-, 2-, and 3-pass composition)
python -m scripts.lung_bb_eval \
    --checkpoint models/lapirn_lung_roi/lapirn_lung_roi_sup_ab.pt \
    --bb_root data/lung_roi --benchmarks nlst,4dct,copd \
    --output runs/evals/deep_sup_ab.json

# Full-chest unified evaluation
python -m scripts.trpms_deep_eval \
    --checkpoint models/lapirn_full_chest/lapirn_full_chest_sup_dynagan.pt \
    --benchmarks nlst,4dct,copd --output runs/evals/deep_fc_sup_b.json

# Consolidate statistics (paired Wilcoxon tests & 10,000-draw bootstrap 95% CIs)
python -m scripts.trpms_consolidate_tmi --lbb_dir runs/evals
```

---

## Citation

```bibtex
@article{jaouen2026fieldsupervised,
  title   = {Field-Supervised Lung {CT} Registration with Generative Motion Augmentation: Coverage, Realism, and Amplitude Compatibility},
  author  = {Jaouen, Vincent and Bourbonne, Vincent and Lucia, Fran{\c{c}}ois and Cao, Yi-Heng and Conze, Pierre-Henri and Visvikis, Dimitris},
  note    = {Submitted for publication},
  year    = {2026}
}

@article{cao2024ctmotion,
  title   = {{CT} respiratory motion synthesis using joint supervised and adversarial learning},
  author  = {Cao, Yi-Heng and Bourbonne, Vincent and Lucia, Fran{\c{c}}ois and Schick, Ulrike and Bert, Julien and Jaouen, Vincent and Visvikis, Dimitris},
  journal = {Physics in Medicine and Biology},
  volume  = {69},
  number  = {9},
  pages   = {095001},
  year    = {2024}
}
```

## License

MIT License (see `LICENSE`). Underlying public imaging datasets retain their respective licenses; no imaging data are redistributed here.
