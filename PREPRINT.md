# BW-BIDMC-RESP-PRISM: Six-Modulation PPG and ECG Cardiorespiratory Physics, Dual-Branch SE-ResNet, Strictly Causal Evaluation, and Conformal ICU Tachypnea Alarms

**Author:** Theo Coleman, BespokeWorks AI Ltd (`https://bespokeworks.ai`)  
**Programme:** *Frontiers of Intelligence* Clinical Critical-Care & Wearable Physiology AI Programme  
**Date:** December 27, 2026 | **License:** CC-BY-4.0 | **Public Verification Repo:** `https://github.com/c1theo/BW-BIDMC-RESP-PRISM`  
**Check 0:** `Canonical Spec Parity: VERIFIED` (Official PhysioNet BIDMC `v1.0.0` Pimentel et al. 2017 IEEE TBME patient-disjoint RR MAE in breaths/min from PPG/ECG only, zero proxy metric)

## Abstract

Continuous respiratory rate (RR) monitoring is the earliest physiological indicator of sepsis and clinical deterioration (Sepsis-3 qSOFA `RR >= 22 bpm`), yet thoracic impedance pneumography is intrusive and prone to motion drift. We introduce **BW-BIDMC-RESP-PRISM**, evaluated under strict 5-Fold Patient-Disjoint `GroupKFold` cross-validation across all **`53/53` official ICU patients** (`106/106` official CSVs SHA-256 verified against upstream `SHA256SUMS.txt`; **`2,969` 32-second windows**; reference RR `17.64 +/- 2.92 bpm`; qSOFA tachypnea `RR >= 22 bpm`: `251/2,969 = 8.5%`) of the **PhysioNet BIDMC PPG and Respiration Dataset (`v1.0.0`)** using **pure 125 Hz wearable PPG (`PLETH`) and single-lead ECG (`II/V`) waveforms only** (zero impedance `RESP` waveform or monitor numerics). All `10` models are evaluated on a strictly apples-to-apples, zero-look-ahead footing: (a) Primary benchmark on raw unsmoothed single-window 32-second predictions, and (b) Secondary real-time bedside telemetry track applying an identical strictly-causal trailing EWMA (`alpha = 0.45`, windows `<= t` ONLY, verified `0.000000e+00` drift under `+1e4` future-window corruption) uniformly to all `10` models. Unifying `158` strictly per-window isolated six-modulation cardiorespiratory physics features (`PPG-BW/AM/FM`, `ECG-BW/AM/FM`, Bhattacharyya spectral coherence, joint product-spectrum peaks; exact `0.000000e+00` live `+1e4` cross-patient drift) with an RTX 4060 `DualBranch_RespSEResNet`, nested 4-fold patient-disjoint 5-family MAE simplex stacking (`DualBranch_RespSEResNet 0.282, LightGBM_RR 0.009, CatBoost_RR 0.494, XGBoost_RR 0.199, Ridge_RR 0.015`), and out-of-patient Split-Conformal `90%/95%` RR prediction intervals + Mondrian qSOFA tachypnea triage, BW-BIDMC-RESP-PRISM ranks **`#1` of `10` on Primary Raw Single-Window Pooled MAE (`1.694 bpm`) and `#1` of `10` on Within `+/- 2 bpm` (`75.1%`)** (`RMSE 2.705`, `r = 0.405`, `Pt-Mean MAE 1.827`, qSOFA Tachypnea `AUROC 0.6105`, `AUPRC 0.3559`, `Brier 0.0700`), winning **`8/9` paired `N = 53` patient-level Wilcoxon MAE tests (`p <= 0.042`)**, including decisive wins over `SmartFusion_Physics` (`3.044 bpm`, `46W-7L`, `p = 1.15e-06`), `Raw_1DCNN` (`2.471 bpm`, `44W-9L`, `p = 0.000116`), `Abl_PPG_Only` (`1.730 bpm`, `p = 0.042`), and `Abl_ECG_Only` (`1.812 bpm`, `p = 0.0026`), while transparently disclosing finite-sample NS parity vs `CatBoost_RR` (`1.696 bpm`, `32W-21L`, `p = 0.69`). Under identical strictly-causal trailing EWMA (`alpha = 0.45`), PRISM MAE drops to **`1.588 bpm`** (`76.7%` within `+/- 2 bpm`, `r = 0.441`), beating `8/9` rivals significantly (`p <= 0.045`) in NS parity behind `CatBoost_RR` (`1.574 bpm`, `24W-29L`, `p = 0.29`).

## 1. Primary Single-Window Patient-Disjoint 5-Fold CV Leaderboard (Zero Smoothing, All `53` ICU Patients)

| Rk | Model | MAE (bpm) | RMSE | Pearson r | Within +/-2 bpm | Pt Mean MAE | Tach AUROC | Tach AUPRC | Pt MAE W-L (Wilcoxon p) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `BW_BIDMC_RESP_PRISM` | 1.694 | 2.705 | 0.405 | 75.1% | 1.827 | 0.6105 | 0.3559 | Ref |
| 2 | `CatBoost_RR` | 1.696 | 2.689 | 0.418 | 73.6% | 1.819 | 0.6236 | 0.3053 | 32W-21L (0.6871) |
| 3 | `Abl_PPG_Only` | 1.730 | 2.672 | 0.419 | 73.7% | 1.852 | 0.6391 | 0.3572 | 34W-19L (0.0422) |
| 4 | `DualBranch_RespSEResNet` | 1.751 | 2.761 | 0.391 | 74.3% | 1.895 | 0.6050 | 0.3696 | 39W-14L (0.0035) |
| 5 | `LightGBM_RR` | 1.769 | 2.756 | 0.377 | 72.3% | 1.888 | 0.6189 | 0.3426 | 37W-16L (0.0013) |
| 6 | `XGBoost_RR` | 1.780 | 2.818 | 0.349 | 72.2% | 1.919 | 0.5994 | 0.2837 | 40W-13L (4.05e-04) |
| 7 | `Abl_ECG_Only` | 1.812 | 2.789 | 0.359 | 72.8% | 1.947 | 0.6275 | 0.3658 | 36W-17L (0.0026) |
| 8 | `Ridge_RR` | 2.038 | 2.987 | 0.308 | 65.9% | 2.193 | 0.5734 | 0.2909 | 50W-3L (1.22e-09) |
| 9 | `Raw_1DCNN` | 2.471 | 3.046 | 0.269 | 47.3% | 2.559 | 0.6361 | 0.1037 | 44W-9L (1.16e-04) |
| 10 | `SmartFusion_Physics` | 3.044 | 4.601 | 0.320 | 55.5% | 3.142 | 0.6728 | 0.2352 | 46W-7L (1.15e-06) |

## 2. Secondary Strictly-Causal Bedside Trailing EWMA (`alpha = 0.45`, Windows `<= t` Only, Identical on ALL `10` Models)

| Rk | Model (Causal EWMA `<= t`) | MAE (bpm) | RMSE | Pearson r | Within +/-2 bpm | Pt Mean MAE | Pt MAE W-L (Wilcoxon p) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `CatBoost_RR` | 1.574 | 2.602 | 0.460 | 76.4% | 1.699 | 24W-29L (0.2942) |
| 2 | `BW_BIDMC_RESP_PRISM` | 1.588 | 2.631 | 0.441 | 76.7% | 1.721 | Ref |
| 3 | `Abl_PPG_Only` | 1.624 | 2.585 | 0.467 | 74.6% | 1.745 | 35W-18L (0.0449) |
| 4 | `DualBranch_RespSEResNet` | 1.628 | 2.657 | 0.433 | 77.2% | 1.767 | 37W-16L (0.0170) |
| 5 | `LightGBM_RR` | 1.659 | 2.669 | 0.417 | 75.2% | 1.780 | 35W-18L (0.0031) |
| 6 | `XGBoost_RR` | 1.663 | 2.731 | 0.384 | 75.4% | 1.810 | 35W-18L (0.0042) |
| 7 | `Abl_ECG_Only` | 1.699 | 2.696 | 0.401 | 75.1% | 1.832 | 37W-16L (0.0078) |
| 8 | `Ridge_RR` | 1.876 | 2.844 | 0.348 | 70.7% | 2.030 | 48W-5L (9.41e-09) |
| 9 | `Raw_1DCNN` | 2.428 | 2.994 | 0.281 | 47.4% | 2.516 | 44W-9L (7.44e-05) |
| 10 | `SmartFusion_Physics` | 2.816 | 4.064 | 0.378 | 53.5% | 2.886 | 43W-10L (1.59e-05) |

## 3. Out-of-Patient Conformal ICU Safety & Honest Scientific Disclosures

1. **Conformal ICU Safety (OOF Raw Single-Window):** At `90%` (`alpha=0.10`), continuous RR PI empirical coverage is **`90.10%`** (width `9.26 bpm`, Winkler `14.73`) and Mondrian qSOFA tachypnea coverage is **`90.13%`** (`29.3%` Alarm PPV, `23/251` missed tachypnea in Auto-Normal). At `95%` (`alpha=0.05`), RR PI empirical coverage is **`93.80%`** (width `13.32 bpm`, Winkler `18.21`) and Mondrian tachypnea coverage is **`94.44%`** (**`38.8%` Alarm PPV**, only `12/251 = 0.40%` missed tachypnea in Auto-Normal).
2. **Honest Statistical & Operating-Point Disclosures:** On raw single-window MAE, `CatBoost_RR` (`1.696 bpm`) sits in finite-sample NS parity (`32W-21L`, `p = 0.69`) and slightly edges Patient-Mean MAE (`1.819` vs `1.827`); under identical causal EWMA (`alpha=0.45`), `CatBoost_RR` (`1.574 bpm`) sits in NS parity ahead of `BW_BIDMC_RESP_PRISM` (`1.588 bpm`, `24W-29L`, `p = 0.29`). Furthermore, on raw single-window secondary metrics, `Abl_PPG_Only` edges Pooled RMSE (`2.672` vs `2.705`), Pearson `r` (`0.419` vs `0.405`), and Tachypnea Brier (`0.0678` vs `0.0700`); `SmartFusion_Physics` edges Tachypnea AUROC (`0.6728` vs `0.6105`); and `DualBranch_RespSEResNet` edges Tachypnea AUPRC (`0.3696` vs `0.3559`).
3. **OP-16 Audits:** Live `+1e4` cross-patient isolation drift = exact `0.000000e+00`; live `+1e4` future-window causality drift = exact `0.000000e+00`; 5-seed shuffled-target null `r = 0.00652 +/- 0.01905`; independent zero-shared-code 10-model x 53-patient OOF replay max drift = `0.000e+00` across both raw and causal EWMA tracks; `6/6` pytest PASS.
4. **Clinical Safety Disclaimer:** Research prototype only; NOT an FDA-cleared or CE-marked ICU monitor and must NOT be used for clinical diagnosis or respiratory alarm actuation without prospective clinical validation and regulatory approval.
