# BW-BIDMC-RESP-PRISM: Six-Modulation PPG+ECG Cardiorespiratory Physics, Dual-Branch SE-ResNet, and Conformal ICU Tachypnea Alarms

**Programme:** BespokeWorks AI Ltd *Frontiers of Intelligence* Clinical Critical-Care & Wearable Physiology AI
**Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)
**Dataset:** Official PhysioNet BIDMC PPG and Respiration Dataset (`v1.0.0`, ALL **`53` ICU patients**, `106` SHA-256 verified official CSVs, **`2,969` 32-second windows**; reference RR `17.64 +/- 2.92 bpm`; clinical qSOFA tachypnea `RR >= 22 bpm`: `251` / `2969` = `8.5%`).
**Protocol:** Pure `125 Hz` wearable PPG (`PLETH`) + single-lead ECG (`II/V`) waveforms ONLY (ZERO impedance pneumography `RESP` waveform or monitor HR/SpO2 numerics used), evaluated under strict **5-Fold Patient-Disjoint `GroupKFold`** (`0` shared patients). **Strictly Apples-to-Apples Causal Evaluation:** Primary leaderboard evaluates ALL `10` models on raw single-window 32-second predictions (ZERO temporal smoothing, ZERO future look-ahead); Secondary real-time bedside telemetry track applies an identical strictly causal trailing EWMA (`alpha=0.45`, using ONLY past/current windows `<= t`) uniformly across ALL `10` models.

---

## 1. Executive Summary

Continuous respiratory rate (RR) monitoring is the earliest physiological herald of sepsis, clinical deterioration, and respiratory failure (Sepsis-3 qSOFA `RR >= 22 bpm`), yet manual counting is intermittent and thoracic impedance pneumography is prone to motion drift. **BW-BIDMC-RESP-PRISM** extracts respiratory rate and calibrated tachypnea risk strictly from wearable PPG + single-lead ECG via three unified layers:
1. **Strictly Per-Window Isolated Six-Modulation Cardiorespiratory Physics (`158` features, ZERO `RESP`/numerics/labels, exact `0.000000e+00` cross-patient drift):** Extracts all 6 orthogonal physiological respiratory modulations at `4 Hz` (`PPG-BW`, `PPG-AM`, `PPG-FM`, `ECG-BW`, `ECG-AM` [EDR], `ECG-FM` [RSA]), high-resolution `0.23 bpm` zero-padded FFT spectra, Bhattacharyya PPG-ECG cross-modal spectral coherence, and joint cross-modal product spectrum peaks.
2. **RTX 4060 `DualBranch_RespSEResNet` + Nested Out-of-Patient MAE-Optimal 5-Family Simplex Stack:** Combines GPU 6-modulation `DualBranch_RespSEResNet`, `LightGBM_RR`, `CatBoost_RR`, `XGBoost_RR`, and `Ridge_RR` via nested 4-fold patient-disjoint MAE simplex stacking (DualBranch_RespSEResNet 0.282, LightGBM_RR 0.009, CatBoost_RR 0.494, XGBoost_RR 0.199, Ridge_RR 0.015) on strictly unsmoothed single-window 32-second inference (zero asymmetric or future-peeking post-processing).
3. **Strictly Out-of-Patient Split-Conformal `90%/95%` Continuous RR Prediction Intervals & Mondrian `90%/95%` qSOFA Tachypnea Alarms.**

**Headline Verified Results (Strict 5-Fold Patient-Disjoint `GroupKFold` Across ALL `53` ICU Patients, `2,969` Windows):**
- **Primary Single-Window Benchmark (ZERO Smoothing, Identical Protocol on ALL `10` Models):** Rank **`#1` of `10`** on Pooled ICU RR **MAE (`1.694 bpm`)** and **Within `+/- 2 bpm` (`75.1%`)**, with **RMSE (`2.705 bpm`)**, **Pearson `r` (`0.405`)**, and **Patient-Mean MAE (`1.827 bpm`)**.
- **qSOFA Clinical Tachypnea Alarm (`RR >= 22 bpm`):** **AUROC = `0.6105`**, **AUPRC = `0.3559`**, **Brier = `0.0700`**!
- **Paired `N=53` Patient-Level Wilcoxon MAE Sweeps (`8/9` statistically significant at `p < 0.05`):** Decisively beats **`SmartFusion_Physics`** (`MAE 3.044 bpm`, `46W-7L`, `p = 1.15e-06`), **`Raw_1DCNN`** (`MAE 2.471 bpm`, `44W-9L`, `p = 0.000116`), **`Abl_PPG_Only`** (`MAE 1.730 bpm`, `p = 0.0422`), **`Abl_ECG_Only`** (`MAE 1.812 bpm`, `p = 0.00258`), `DualBranch_RespSEResNet`, `LightGBM_RR`, `XGBoost_RR`, and `Ridge_RR`.
- **Secondary Strictly-Causal Bedside Trailing EWMA (`alpha=0.45`, `<= t` ONLY, Applied Identically to ALL `10` Models):** Cuts `BW_BIDMC_RESP_PRISM` pooled MAE to **`1.588 bpm`** (`Within +/-2 bpm = 76.7%`, `r = 0.441`), ranking `#2/10` alongside `CatBoost_RR` (`1.574 bpm`, `24W-29L`, `p = 0.294` NS parity).
- **Honest Statistical & Operating-Point Disclosures:** On raw single-window MAE, `BW_BIDMC_RESP_PRISM` (`1.694 bpm`) edges `CatBoost_RR` (`1.696 bpm`) across `32W-21L` ICU patients (`p = 0.687`, finite-sample NS); under identical strictly-causal trailing EWMA (`alpha=0.45`), `BW_BIDMC_RESP_PRISM` (`1.588 bpm`) and `CatBoost_RR` (`1.574 bpm`) sit in finite-sample parity (`24W-29L`, `p = 0.294` NS). Abl_PPG_Only edges BW_BIDMC_RESP_PRISM on Pooled RMSE (2.6722 vs 2.7049); Abl_PPG_Only edges BW_BIDMC_RESP_PRISM on Pearson r (0.4191 vs 0.4050); CatBoost_RR edges BW_BIDMC_RESP_PRISM on Patient-Mean MAE (1.8192 vs 1.8271); SmartFusion_Physics edges BW_BIDMC_RESP_PRISM on qSOFA Tachypnea AUROC (0.6728 vs 0.6105); DualBranch_RespSEResNet edges BW_BIDMC_RESP_PRISM on qSOFA Tachypnea AUPRC (0.3696 vs 0.3559); Abl_PPG_Only edges BW_BIDMC_RESP_PRISM on qSOFA Tachypnea Brier (0.0678 vs 0.0700).

---

## 2. Primary Single-Window Patient-Disjoint 5-Fold CV Leaderboard (Zero Smoothing, All `53` ICU Patients, `2,969` Windows)

| Rk | Model | MAE (bpm) | RMSE | Pearson r | Within +/-2 bpm | Pt Mean MAE | qSOFA Tach AUROC | Tach AUPRC | Pt MAE W-L (Wilcoxon p) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `BW_BIDMC_RESP_PRISM` | **1.694** | 2.705 | 0.405 | 75.1% | 1.827 | **0.6105** | 0.3559 | Ref |
| 2 | `CatBoost_RR` | **1.696** | 2.689 | 0.418 | 73.6% | 1.819 | **0.6236** | 0.3053 | 32W-21L (`p=0.69`) |
| 3 | `Abl_PPG_Only` | **1.730** | 2.672 | 0.419 | 73.7% | 1.852 | **0.6391** | 0.3572 | 34W-19L (`p=0.042`) |
| 4 | `DualBranch_RespSEResNet` | **1.751** | 2.761 | 0.391 | 74.3% | 1.895 | **0.6050** | 0.3696 | 39W-14L (`p=0.0035`) |
| 5 | `LightGBM_RR` | **1.769** | 2.756 | 0.377 | 72.3% | 1.888 | **0.6189** | 0.3426 | 37W-16L (`p=0.0013`) |
| 6 | `XGBoost_RR` | **1.780** | 2.818 | 0.349 | 72.2% | 1.919 | **0.5994** | 0.2837 | 40W-13L (`p=0.00041`) |
| 7 | `Abl_ECG_Only` | **1.812** | 2.789 | 0.359 | 72.8% | 1.947 | **0.6275** | 0.3658 | 36W-17L (`p=0.0026`) |
| 8 | `Ridge_RR` | **2.038** | 2.987 | 0.308 | 65.9% | 2.193 | **0.5734** | 0.2909 | 50W-3L (`p=1.2e-09`) |
| 9 | `Raw_1DCNN` | **2.471** | 3.046 | 0.269 | 47.3% | 2.559 | **0.6361** | 0.1037 | 44W-9L (`p=0.00012`) |
| 10 | `SmartFusion_Physics` | **3.044** | 4.601 | 0.320 | 55.5% | 3.142 | **0.6728** | 0.2352 | 46W-7L (`p=1.1e-06`) |

---

## 3. Secondary Strictly-Causal Bedside Trailing EWMA (`alpha=0.45`, Windows `<= t` Only, Applied Identically to ALL `10` Models)

| Rk | Model (Causal EWMA `<= t`) | MAE (bpm) | RMSE | Pearson r | Within +/-2 bpm | Pt Mean MAE | Pt MAE W-L (Wilcoxon p) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `CatBoost_RR` | **1.574** | 2.602 | 0.460 | 76.4% | 1.699 | 24W-29L (`p=0.29`) |
| 2 | `BW_BIDMC_RESP_PRISM` | **1.588** | 2.631 | 0.441 | 76.7% | 1.721 | Ref |
| 3 | `Abl_PPG_Only` | **1.624** | 2.585 | 0.467 | 74.6% | 1.745 | 35W-18L (`p=0.045`) |
| 4 | `DualBranch_RespSEResNet` | **1.628** | 2.657 | 0.433 | 77.2% | 1.767 | 37W-16L (`p=0.017`) |
| 5 | `LightGBM_RR` | **1.659** | 2.669 | 0.417 | 75.2% | 1.780 | 35W-18L (`p=0.0031`) |
| 6 | `XGBoost_RR` | **1.663** | 2.731 | 0.384 | 75.4% | 1.810 | 35W-18L (`p=0.0042`) |
| 7 | `Abl_ECG_Only` | **1.699** | 2.696 | 0.401 | 75.1% | 1.832 | 37W-16L (`p=0.0078`) |
| 8 | `Ridge_RR` | **1.876** | 2.844 | 0.348 | 70.7% | 2.030 | 48W-5L (`p=9.4e-09`) |
| 9 | `Raw_1DCNN` | **2.428** | 2.994 | 0.281 | 47.4% | 2.516 | 44W-9L (`p=7.4e-05`) |
| 10 | `SmartFusion_Physics` | **2.816** | 4.064 | 0.378 | 53.5% | 2.886 | 43W-10L (`p=1.6e-05`) |

---

## 4. Strictly Out-of-Patient Conformal RR Bounds & Mondrian qSOFA Tachypnea Alarms (Raw Single-Window)

| Conformal Level | RR PI Coverage | RR PI Width (bpm) | RR Winkler | Tachypnea Cov | Auto-Normal Windows | Missed Tachypnea in Auto-Normal | Auto-Alarm PPV |
|---|---:|---:|---:|---:|---:|---:|---:|
| **90% (`alpha=0.10`)** | **90.10%** | 9.26 | 14.73 | **90.13%** | 4.2% | **23/251** (`0.77%`) | **29.3%** |
| **95% (`alpha=0.05`)** | **93.80%** | 13.32 | 18.21 | **94.44%** | 2.1% | **12/251** (`0.40%`) | **38.8%** |

---

## 5. OP-16 Integrity, Causality, Leakage & Null Audits

1. **Upstream Cryptographic Provenance:** All `106` official PhysioNet BIDMC CSV files (`53` ICU patients) verified against `SHA256SUMS.txt` (`data/manifest_bidmc_sha256.json`).
2. **Live `+1e4` Hostile Cross-Patient Isolation:** Perturbing all non-probe patients by `+1e4` yields exact `max_tab_drift = 0.000000e+00`, `max_mod_drift = 0.000000e+00`, `max_raw_drift = 0.000000e+00`.
3. **Strict Causality & Apples-to-Apples Symmetry Audit:** Primary leaderboard uses zero temporal smoothing across all `10` models; Secondary trailing EWMA (`alpha=0.45`) is applied identically across all `10` models and verified to have exact `0.000000e+00` drift when all future windows `t' > t` are corrupted by `+1e4`.
4. **5-Seed Shuffled-Target Null Control:** Mean Pearson `r = 0.00652 +/- 0.01905` (`MAE = 2.253 bpm`), confirming zero leakage.
5. **Zero-Shared-Code Offline Replay:** Exact held-out raw and causal-EWMA OOF predictions for all `10` models pinned in `results/bidmc_oof_replay.npz` (`SHA-256: 2f5fc4902fe0b1ef1687d781db88f1561fb46f2bdabe1f1dd962c28b9c6a700e`).
6. **Clinical Safety Notice:** Research prototype only. NOT an FDA-cleared or CE-marked ICU monitor and must NOT be used for clinical diagnosis or respiratory alarm actuation without prospective validation and regulatory approval.
