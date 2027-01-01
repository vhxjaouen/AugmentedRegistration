# Trained Checkpoints (Permanent pCloud Links)

All **56 trained checkpoints** underlying Tables I–VI of the paper are hosted permanently on pCloud to keep this Git repository lightweight.

- **Complete checkpoint directory:** [pCloud — AugmentedRegistration Models](https://e.pcloud.link/publink/show?code=kZ5os57Z4eNVo3CUnzm9iJDQCrNcRbWhzr2G4IWFjRMaCejmdec5)
- **SHA-256 Checksums:** [`SHA256SUMS.txt`](https://e.pcloud.link/publink/show?code=XZqos57ZSCjVpPmPdOFKCtNLdjT6pHGygJ7SpMHn5UgDlKHuxNN7)

## Primary Checkpoints (Single-File Downloads)

| File | Architecture & Protocol | Arm | 4DCT 3-pass (med / mean / p90) | COPD 1-pass (mean) | Size | Link |
|---|---|---|---|---|---|---|
| `lapirn_lung_roi_sup_ab.pt` | LapIRN, standardized lung-ROI | Supervised + A+B | **1.44 / 2.13 / 4.65 mm** | **11.78 mm** | 3.6 MB | [Download (pCloud)](https://e.pcloud.link/publink/show?code=XZlos57Z68mUNMw8PbfnX3Ct9JHQpflS7iMX7bnMFL56GH6YX5S4) |
| `lapirn_lung_roi_sup_dynagan.pt` | LapIRN, standardized lung-ROI | Supervised + B (DynaGAN) | **1.41 / 2.17 / 4.83 mm** | 13.78 mm | 3.6 MB | [Download (pCloud)](https://e.pcloud.link/publink/show?code=XZdos57ZKpPFmNfVyO032L6TufvzlY1XdRTB3zkQVfxz1VJfcbbX) |

## Complete Archives (All 56 Checkpoints Across Tables I–VI)

| Archive | Contents | Count | Size | Link |
|---|---|---|---|---|
| `lapirn_lung_roi_weights.tar.gz` | Primary Table I & III–IV LapIRN lung-ROI models (CHRU pretrains, baselines, uniform & basal random controls, +A, +B, +A+B, plus seed-1 replicates for Sup + B and Sup + A+B) | 16 | 53 MB | [Download (pCloud)](https://e.pcloud.link/publink/show?code=XZCos57ZQCdaLWc6iqkYn9mkqSes5jgOOLAWufz4QO4EHS2347GY) |
| `lapirn_full_chest_weights.tar.gz` | Table II full-chest LapIRN robustness models (CHRU pretrains, baselines, real-only continuations, uniform & basal random controls, +A, +B, +A+B, +XL, synthetic-only) | 18 | 92 MB | [Download (pCloud)](https://e.pcloud.link/publink/show?code=XZxos57ZGvYoRYG44rHAF7QtmzOudXG8SQi0YpU47P3ExEV9Toau) |
| `transmorph_lung_roi_weights.tar.gz` | Table V TransMorph lung-ROI models (CHRU pretrains, baselines, +random, +A, +B, +A+B for both training strategies) | 12 | 498 MB | [Download (pCloud)](https://e.pcloud.link/publink/show?code=XZwos57ZQnV7ntb3OKJk8Jn34B1BHkTS9YQ36rRBBFnpzXVOXVay) |
| `transmorph_full_chest_weights.tar.gz` | Table V TransMorph full-chest models (baselines, +random, +A, +B, +A+B for both training strategies) | 10 | 415 MB | [Download (pCloud)](https://e.pcloud.link/publink/show?code=XZKos57Zv0PHHNAJvPVIaaQyrkEybfwPGLDbnoWzf6k8H9GdLf9F) |

## Integrity Verification (`SHA256SUMS.txt`)

```text
9f4b63bb12f1d8cb50d4be92f9dfb4d7b26c93a910a054bc92293ff6d5e4c0a3  lapirn_lung_roi_weights.tar.gz
35e8056709169fca5d95d8a5f2c2e5e97d8b4f1ef8d9cd2222f08c45f3098fa7  lapirn_full_chest_weights.tar.gz
d7cbb8ca78d343853cf376ff25facd8030604512291641b640f966e57b216b51  transmorph_lung_roi_weights.tar.gz
40a7fbba6f0f58c80c1e8327bbf61efc94f31ec7204e491837c039859b7a1bb1  transmorph_full_chest_weights.tar.gz
f5ee3df75cd83435743a77d0840d71627f90a5ba5552be603e095a14175fbc66  lapirn_lung_roi_sup_ab.pt
4f7f155341e903fbd190b13eab61e002445727d4e12eca7e15ae20c4354c62f7  lapirn_lung_roi_sup_dynagan.pt
```

Extract archives directly into `models/`:

```bash
tar -xzf lapirn_lung_roi_weights.tar.gz -C models/
```
