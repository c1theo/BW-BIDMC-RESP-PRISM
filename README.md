# BW-BIDMC-RESP-PRISM: Six-Modulation PPG and ECG Cardiorespiratory Physics, Dual-Branch SE-ResNet, Strictly Causal Evaluation, and Conformal ICU Tachypnea Alarms

**BespokeWorks AI Ltd** (`https://bespokeworks.ai`) | *Frontiers of Intelligence* Clinical Critical-Care & Wearable Physiology AI Programme | **License:** CC-BY-4.0 (Preprint & Docs) / MIT (Code)

## Headline Verified Results (Official PhysioNet `BIDMC v1.0.0`, All 53 ICU Patients)

- **Official Corpus (`106/106` Official CSVs SHA-256 Verified Against Upstream `SHA256SUMS.txt`):** All 53 ICU patients (`2,969` 32-second windows; reference RR `17.64 +/- 2.92 bpm`; qSOFA tachypnea `RR >= 22 bpm`: `251/2,969 = 8.5%`), evaluated from **pure 125 Hz wearable PPG (`PLETH`) and single-lead ECG (`II/V`) waveforms only** (zero impedance `RESP` channel or monitor numerics). Raw `.csv` and `.npz` files are NOT redistributed here; run `python fetch_bidmc.py` to download and verify all `106` files against `data/manifest_bidmc_sha256.json`.
- **Primary Raw Single-Window 5-Fold Patient-Disjoint CV Leaderboard (ZERO Temporal Smoothing on ALL `10` Models, Replay Drift `0.000e+00`):**
  - **`BW_BIDMC_RESP_PRISM`**: **`#1/10` Pooled MAE = `1.694 bpm`** and **`#1/10` Within `+/- 2 bpm` = `75.1%`** (`RMSE 2.705`, `r = 0.405`, `Pt-Mean MAE 1.827`, qSOFA Tachypnea `AUROC 0.6105` / `AUPRC 0.3559` / `Brier 0.0700`).
  - **Paired `N = 53` Patient Wilcoxon MAE Sweeps (`8/9` Significant `p <= 0.042`):** Beats `SmartFusion_Physics` (`3.044 bpm`, `46W-7L`, `p = 1.15e-06`), `Raw_1DCNN` (`2.471 bpm`, `44W-9L`, `p = 0.000116`), `Abl_PPG_Only` (`1.730 bpm`, `p = 0.042`), `Abl_ECG_Only` (`1.812 bpm`, `p = 0.0026`), `DualBranch_RespSEResNet` (`1.751 bpm`, `p = 0.0035`), `LightGBM_RR` (`1.769 bpm`, `p = 0.0013`), `XGBoost_RR` (`1.780 bpm`, `p = 0.00041`), and `Ridge_RR` (`2.038 bpm`, `p = 1.2e-09`).
- **Secondary Identical Strictly-Causal Trailing EWMA (`alpha = 0.45`, Windows `<= t` ONLY Across ALL `10` Models):** Cuts PRISM MAE to **`1.588 bpm`** (`76.7%` within `+/- 2 bpm`, `r = 0.441`), beating `8/9` rivals (`p <= 0.045`) while sitting in finite-sample NS parity behind `CatBoost_RR` (`1.574 bpm`, `24W-29L`, `p = 0.29`).
- **Honest Scientific Disclosures:** On raw single-window MAE, `CatBoost_RR` (`1.696 bpm`) sits in finite-sample NS parity (`32W-21L`, `p = 0.69`) and slightly edges Pt-Mean MAE (`1.819` vs `1.827`); `Abl_PPG_Only` edges raw RMSE (`2.672`), `r` (`0.419`), and Tachypnea Brier (`0.0678`); `SmartFusion_Physics` edges Tachypnea AUROC (`0.6728`); `DualBranch_RespSEResNet` edges Tachypnea AUPRC (`0.3696`).
- **Out-of-Patient Conformal ICU Safety:** `90%` RR PI coverage **`90.10%`** (width `9.26 bpm`) / Tachypnea **`90.13%`** (`29.3%` Alarm PPV); `95%` RR PI coverage **`93.80%`** (width `13.32 bpm`) / Tachypnea **`94.44%`** (**`38.8%` Alarm PPV**, only `12/251 = 0.40%` missed tachypnea in Auto-Normal).
- **OP-16 Integrity Verification:** Live `+1e4` cross-patient isolation drift = exact **`0.000000e+00`**; live `+1e4` future-window causality drift = exact **`0.000000e+00`**; 5-seed null `r = 0.00652 +/- 0.01905`; `pytest -v test_bidmc_op16.py`: `6/6 PASSED`.

![BW-BIDMC-RESP-PRISM Dashboard](results/fig1_bw_bidmc_resp_prism_dashboard.png)

## Reproduce & Clinical Safety Notice

- **Reproduce End-to-End:** `python fetch_bidmc.py && python run_bidmc_prism.py && python generate_bidmc_report_and_plots.py && pytest -v test_bidmc_op16.py`
- **Clinical Safety Disclaimer:** Research prototype only; NOT an FDA-cleared or CE-marked ICU medical device.
