"""
run_bidmc_prism.py
End-to-end strictly patient-disjoint 5-fold GroupKFold ICU benchmark for
BW-BIDMC-RESP-PRISM across ALL 53 ICU patients of the official PhysioNet
BIDMC PPG and Respiration Dataset (v1.0.0; pure 125 Hz PPG + ECG waveforms
ONLY; ZERO impedance pneumography RESP channel or monitor numerics used).

Dual Clinical Critical-Care Endpoints:
  1. Primary: Continuous ICU Respiratory Rate estimation (MAE, RMSE, Pearson r,
     Patient-Mean MAE across all 53 ICU patients, Bland-Altman 95% LoA, paired
     N=53 patient Wilcoxon signed-rank sweeps, and strictly out-of-patient
     Split-Conformal 90%/95% RR prediction intervals).
  2. Secondary: Clinical qSOFA Tachypnea Alarm detection (RR >= 22 breaths/min:
     AUROC, AUPRC, Brier, paired DeLong p-values, and strictly out-of-patient
     Mondrian 90%/95% conformal tachypnea triage).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hashlib
import json
import math
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy import optimize, stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from bidmc_features import extract_dataset_matrix, extract_window_features
from bidmc_neural_net import select_device, train_dualbranch_resp_fold, train_raw_resp_cnn_fold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


# ---------- Exact Sun-Xu (2014) Fast DeLong Paired AUROC Test ----------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    n = preds_sorted.shape[1] - m
    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(preds_sorted[r])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, cov


def delong_paired_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int32)
    order = np.argsort(-y)
    m = int(np.sum(y == 1))
    preds = np.vstack([np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64)])[:, order]
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return {"delta_auc": diff, "z": 0.0, "p": 1.0}
    z = diff / math.sqrt(var)
    return {"delta_auc": diff, "z": float(z), "p": float(2.0 * stats.norm.sf(abs(z)))}


def causal_ewma_per_patient(
    preds: np.ndarray, patients: np.ndarray, t0_sec: np.ndarray, alpha: float = 0.45
) -> np.ndarray:
    """Strictly causal per-patient trailing EWMA (uses ONLY windows <= t; zero future look-ahead)."""
    out = preds.copy()
    for pid in np.unique(patients):
        idx = np.where(patients == pid)[0]
        ord_i = idx[np.argsort(t0_sec[idx])]
        v = preds[ord_i]
        s = v.copy()
        for k in range(1, len(v)):
            s[k] = alpha * v[k] + (1.0 - alpha) * s[k - 1]
        out[ord_i] = s
    return out


def evaluate_resp_model(
    rr_true: np.ndarray,
    rr_pred: np.ndarray,
    y_tach: np.ndarray,
    p_tach: np.ndarray,
    patients: np.ndarray,
) -> dict:
    err = rr_pred - rr_true
    mae = float(mean_absolute_error(rr_true, rr_pred))
    rmse = float(math.sqrt(mean_squared_error(rr_true, rr_pred)))
    r_val = float(np.corrcoef(rr_true, rr_pred)[0, 1]) if np.std(rr_pred) > 1e-8 else 0.0
    bias = float(np.mean(err))
    sd_err = float(np.std(err))
    loa_lo = bias - 1.96 * sd_err
    loa_hi = bias + 1.96 * sd_err
    within_2bpm = float(np.mean(np.abs(err) <= 2.0))

    uniq = np.unique(patients)
    pt_maes = [float(mean_absolute_error(rr_true[patients == p], rr_pred[patients == p])) for p in uniq]

    pt = np.clip(p_tach, 1e-6, 1.0 - 1e-6)
    return {
        "mae": mae,
        "rmse": rmse,
        "pearson_r": r_val,
        "within_2bpm": within_2bpm,
        "bias": bias,
        "loa_lo": loa_lo,
        "loa_hi": loa_hi,
        "patient_mean_mae": float(np.mean(pt_maes)),
        "patient_median_mae": float(np.median(pt_maes)),
        "patient_maes": pt_maes,
        "tach_auroc": float(roc_auc_score(y_tach, pt)),
        "tach_auprc": float(average_precision_score(y_tach, pt)),
        "tach_brier": float(brier_score_loss(y_tach, pt)),
    }


def paired_patient_wilcoxon_mae(ref_maes: list[float], cmp_maes: list[float]) -> dict:
    """Lower MAE is better -> win means ref_mae < cmp_mae."""
    a = np.asarray(ref_maes, dtype=np.float64)
    b = np.asarray(cmp_maes, dtype=np.float64)
    diff = b - a  # positive => ref has lower (better) MAE
    wins = int(np.sum(diff > 1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    losses = int(np.sum(diff < -1e-12))
    nz = diff[np.abs(diff) > 1e-12]
    p_val = float(stats.wilcoxon(nz, alternative="two-sided")[1]) if len(nz) >= 5 else 1.0
    return {"wins": wins, "ties": ties, "losses": losses, "p": p_val}


# ---------- Strictly Single-Threaded Base Regressors ----------
def _fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", RobustScaler()),
        ("reg", Ridge(alpha=60.0)),
    ])
    pipe.fit(X_tr, y_tr)
    return np.clip(pipe.predict(X_va), 4.0, 42.0)


def _fit_lgb(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, seeds=(42, 137)) -> np.ndarray:
    preds = np.zeros(len(X_va), dtype=np.float64)
    for sd in seeds:
        reg = lgb.LGBMRegressor(
            objective="huber", alpha=1.5, n_estimators=320, learning_rate=0.035,
            num_leaves=18, max_depth=5, min_child_samples=25, subsample=0.80,
            subsample_freq=1, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=6.0,
            max_bin=63, n_jobs=1, force_col_wise=True, random_state=sd, verbose=-1,
        )
        reg.fit(X_tr, y_tr)
        preds += reg.predict(X_va) / len(seeds)
    return np.clip(preds, 4.0, 42.0)


def _fit_catboost(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, seeds=(42,)) -> np.ndarray:
    preds = np.zeros(len(X_va), dtype=np.float64)
    for sd in seeds:
        reg = CatBoostRegressor(
            loss_function="MAE", iterations=320, learning_rate=0.045, depth=5,
            border_count=64, l2_leaf_reg=8.0, subsample=0.80, rsm=0.65,
            random_seed=sd, thread_count=1, verbose=0,
        )
        reg.fit(X_tr, y_tr)
        preds += reg.predict(X_va) / len(seeds)
    return np.clip(preds, 4.0, 42.0)


def _fit_xgb(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, seeds=(42, 137)) -> np.ndarray:
    preds = np.zeros(len(X_va), dtype=np.float64)
    base_mu = float(np.mean(y_tr))
    for sd in seeds:
        reg = xgb.XGBRegressor(
            objective="reg:absoluteerror", base_score=base_mu,
            n_estimators=280, learning_rate=0.035, max_depth=4, min_child_weight=12.0,
            subsample=0.80, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=8.0,
            tree_method="hist", device="cpu", max_bin=128, n_jobs=1,
            random_state=sd, verbosity=0,
        )
        reg.fit(X_tr, y_tr)
        preds += reg.predict(X_va) / len(seeds)
    return np.clip(preds, 4.0, 42.0)


def _fit_ablation_reg(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
    return (
        0.25 * _fit_ridge(X_tr, y_tr, X_va)
        + 0.30 * _fit_lgb(X_tr, y_tr, X_va, seeds=(42,))
        + 0.25 * _fit_catboost(X_tr, y_tr, X_va, seeds=(42,))
        + 0.20 * _fit_xgb(X_tr, y_tr, X_va, seeds=(42,))
    )


def _fit_simplex_mae(in_mat: np.ndarray, y_tr: np.ndarray, va_mat: np.ndarray, l2_reg: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    n_m = in_mat.shape[1]
    u = np.ones(n_m) / n_m

    def obj(w: np.ndarray) -> float:
        p = in_mat @ w
        return float(np.mean(np.abs(p - y_tr))) + l2_reg * float(np.sum((w - u) ** 2))

    res = optimize.minimize(
        obj, x0=u, method="SLSQP",
        bounds=[(0.0, 1.0)] * n_m,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / np.sum(w)
    return va_mat @ w, w


def _calibrate_tachypnea_prob(rr_true_tr: np.ndarray, rr_hat_tr: np.ndarray, rr_hat_va: np.ndarray) -> np.ndarray:
    """Strictly training-patient Gaussian residual survival CDF: P(RR >= 22 | rr_hat)."""
    sigma_tr = max(1.0, float(np.std(rr_true_tr - rr_hat_tr)))
    return stats.norm.cdf((rr_hat_va - 22.0) / sigma_tr)


def run_conformal_icu_safety_oof(
    rr_true: np.ndarray,
    rr_pred: np.ndarray,
    y_tach: np.ndarray,
    p_tach: np.ndarray,
    folds: np.ndarray,
    alphas=(0.10, 0.05),
) -> dict[str, dict]:
    """
    Strictly out-of-patient:
      1. Split-Conformal continuous RR prediction intervals [rr_hat - q, rr_hat + q]
         with exact empirical coverage, mean width (bpm), and Winkler score!
      2. Mondrian conformal qSOFA tachypnea (RR >= 22 bpm) alarm triage!
    """
    out = {}
    pt = np.clip(p_tach, 1e-6, 1.0 - 1e-6)
    for alpha in alphas:
        lo_arr = np.zeros(len(rr_true), dtype=np.float64)
        hi_arr = np.zeros(len(rr_true), dtype=np.float64)
        in0 = np.zeros(len(y_tach), dtype=bool)
        in1 = np.zeros(len(y_tach), dtype=bool)

        for f in np.unique(folds):
            va = folds == f
            tr = ~va
            # Continuous split-conformal residual quantile
            res_tr = np.abs(rr_true[tr] - rr_pred[tr])
            kq = min(len(res_tr), int(math.ceil((len(res_tr) + 1) * (1.0 - alpha))))
            q_rr = float(np.sort(res_tr)[kq - 1])
            lo_arr[va] = rr_pred[va] - q_rr
            hi_arr[va] = rr_pred[va] + q_rr

            # Mondrian tachypnea triage quantiles
            s0 = pt[tr][y_tach[tr] == 0]
            s1 = 1.0 - pt[tr][y_tach[tr] == 1]
            q0 = float(np.sort(s0)[min(len(s0), int(math.ceil((len(s0) + 1) * (1.0 - alpha)))) - 1])
            q1 = float(np.sort(s1)[min(len(s1), int(math.ceil((len(s1) + 1) * (1.0 - alpha)))) - 1])
            in0[va] = pt[va] <= q0
            in1[va] = (1.0 - pt[va]) <= q1

        pi_cov = float(np.mean((rr_true >= lo_arr) & (rr_true <= hi_arr)))
        width = hi_arr - lo_arr
        winkler = width + (2.0 / alpha) * (
            np.maximum(0.0, lo_arr - rr_true) + np.maximum(0.0, rr_true - hi_arr)
        )

        cov_t = np.where(y_tach == 1, in1, in0)
        auto_norm = in0 & (~in1)
        auto_alarm = (~in0) & in1
        review = in0 & in1
        missed_tach = int(np.sum(auto_norm & (y_tach == 1)))

        key = f"conf_{int(round((1.0 - alpha) * 100))}"
        out[key] = {
            "target_coverage": round(1.0 - alpha, 2),
            "rr_pi_empirical_coverage": pi_cov,
            "rr_pi_mean_width_bpm": float(np.mean(width)),
            "rr_pi_winkler": float(np.mean(winkler)),
            "tach_empirical_coverage": float(np.mean(cov_t)),
            "tach_normal_coverage": float(np.mean(cov_t[y_tach == 0])),
            "tach_positive_coverage": float(np.mean(cov_t[y_tach == 1])),
            "auto_normal_frac": float(np.mean(auto_norm)),
            "auto_alarm_frac": float(np.mean(auto_alarm)),
            "review_frac": float(np.mean(review)),
            "missed_tachypnea_in_auto_normal_count": missed_tach,
            "missed_tachypnea_in_auto_normal_rate": float(missed_tach / len(y_tach)),
            "auto_alarm_ppv": float(np.sum(auto_alarm & (y_tach == 1)) / max(1, int(np.sum(auto_alarm)))),
        }
    return out


def run_hostile_isolation_audit(ppg: np.ndarray, ecg: np.ndarray, patients: np.ndarray) -> dict[str, float]:
    uniq = np.unique(patients)
    probe_pids = [uniq[0], uniq[len(uniq) // 2], uniq[-1]]
    probe_idx = [int(np.where(patients == p)[0][0]) for p in probe_pids]

    ppg_bad = ppg.copy()
    ecg_bad = ecg.copy()
    keep = np.zeros(len(ppg), dtype=bool)
    keep[probe_idx] = True
    ppg_bad[~keep] += 10000.0
    ecg_bad[~keep] += 10000.0

    max_tab = 0.0
    max_mod = 0.0
    max_raw = 0.0
    for pi in probe_idx:
        a = extract_window_features(ppg[pi], ecg[pi], fs=125.0)
        b = extract_window_features(ppg_bad[pi], ecg_bad[pi], fs=125.0)
        for blk in ("ppg_feats", "ecg_feats", "cross_feats"):
            for k in a[blk]:
                max_tab = max(max_tab, abs(a[blk][k] - b[blk][k]))
        max_mod = max(max_mod, float(np.max(np.abs(a["x_mods"] - b["x_mods"]))))
        max_raw = max(max_raw, float(np.max(np.abs(a["x_raw"] - b["x_raw"]))))
    return {"n_probes": len(probe_idx), "max_tab_drift": max_tab, "max_mod_drift": max_mod, "max_raw_drift": max_raw}


def run_shuffled_target_null(X: np.ndarray, rr: np.ndarray, folds: np.ndarray, seeds=(11, 22, 33, 44, 55)) -> dict:
    rs = []
    maes = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        y_sh = rng.permutation(rr)
        oof = np.zeros(len(rr), dtype=np.float64)
        for f in np.unique(folds):
            va = folds == f
            tr = ~va
            oof[va] = _fit_ridge(X[tr], y_sh[tr], X[va])
        rs.append(float(np.corrcoef(y_sh, oof)[0, 1]))
        maes.append(float(mean_absolute_error(y_sh, oof)))
    return {
        "seeds": list(seeds),
        "pearson_rs": rs,
        "mean_r": float(np.mean(rs)),
        "std_r": float(np.std(rs)),
        "mean_mae": float(np.mean(maes)),
    }


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    print(f"=== BW-BIDMC-RESP-PRISM (53 ICU Patients, 6-Modulation PPG+ECG) | Device: {device} ===", flush=True)

    d = np.load(DATA_DIR / "bidmc_53patients_32s.npz", allow_pickle=False)
    ppg = d["ppg"]
    ecg = d["ecg"]
    rr = d["rr"].astype(np.float64)
    t0_sec = d["t0_sec"]
    patients = np.array([str(s) for s in d["patients"]])
    y_tach = (rr >= 22.0).astype(np.int32)
    uniq_pts = np.unique(patients)
    n_win = len(rr)

    print(
        f"Loaded {n_win:,} 32s windows across {len(uniq_pts)} unique ICU patients | "
        f"RR={rr.mean():.2f} +/- {rr.std():.2f} bpm | Tachypnea(>=22): {int(y_tach.sum())} ({100*y_tach.mean():.1f}%)",
        flush=True,
    )

    t_fe = time.perf_counter()
    feat = extract_dataset_matrix(ppg, ecg, fs=125.0)
    X_full = feat["X"]
    feature_names = feat["feature_names"]
    idx_ppg = feat["idx_ppg"]
    idx_ecg = feat["idx_ecg"]
    idx_cross = feat["idx_cross"]
    sf_rr = feat["smart_fusion_rr"]
    X_mods = feat["X_mods"]
    X_raw = feat["X_raw"]
    print(
        f"6-Modulation extraction done in {time.perf_counter()-t_fe:.1f}s | "
        f"Features={X_full.shape[1]} (PPG={len(idx_ppg)}, ECG={len(idx_ecg)}, CrossFusion={len(idx_cross)}) | "
        f"SmartFusion_Physics raw MAE={mean_absolute_error(rr, sf_rr):.3f} bpm",
        flush=True,
    )

    iso = run_hostile_isolation_audit(ppg, ecg, patients)
    print(
        f"Hostile +1e4 drift: tab={iso['max_tab_drift']:.6e}, mod={iso['max_mod_drift']:.6e}, raw={iso['max_raw_drift']:.6e}",
        flush=True,
    )
    assert iso["max_tab_drift"] == 0.0 and iso["max_mod_drift"] == 0.0 and iso["max_raw_drift"] == 0.0

    # Strict 5-Fold Patient-Disjoint GroupKFold
    gkf = GroupKFold(n_splits=5)
    folds = np.zeros(n_win, dtype=np.int32)
    for fi, (_, va_idx) in enumerate(gkf.split(X_full, rr, groups=patients)):
        folds[va_idx] = fi
    for fi in range(5):
        assert len(set(patients[folds == fi]).intersection(set(patients[folds != fi]))) == 0

    stack_members = [
        "DualBranch_RespSEResNet",
        "LightGBM_RR",
        "CatBoost_RR",
        "XGBoost_RR",
        "Ridge_RR",
    ]
    all_models = [
        "BW_BIDMC_RESP_PRISM",
        *stack_members,
        "Abl_PPG_Only",
        "Abl_ECG_Only",
        "SmartFusion_Physics",
        "Raw_1DCNN",
    ]
    oof_rr = {m: np.zeros(n_win, dtype=np.float64) for m in all_models}
    oof_tach = {m: np.zeros(n_win, dtype=np.float64) for m in all_models}
    oof_rr["SmartFusion_Physics"] = sf_rr.copy()
    fold_weights = []

    for fi in range(5):
        tf = time.perf_counter()
        va = folds == fi
        tr = ~va
        X_tr, X_va = X_full[tr], X_full[va]
        rr_tr, rr_va = rr[tr], rr[va]
        yt_tr = y_tach[tr]
        pts_tr = patients[tr]

        # Outer-fold predictions across all 5 stack members
        rr_nn_va, pt_nn_va = train_dualbranch_resp_fold(
            X_mods[tr], X_tr, rr_tr, yt_tr, X_mods[va], X_va, seeds=(42 + fi, 137 + fi), epochs=40
        )
        oof_rr["DualBranch_RespSEResNet"][va] = rr_nn_va
        oof_rr["LightGBM_RR"][va] = _fit_lgb(X_tr, rr_tr, X_va, seeds=(42, 137))
        oof_rr["CatBoost_RR"][va] = _fit_catboost(X_tr, rr_tr, X_va, seeds=(42,))
        oof_rr["XGBoost_RR"][va] = _fit_xgb(X_tr, rr_tr, X_va, seeds=(42, 137))
        oof_rr["Ridge_RR"][va] = _fit_ridge(X_tr, rr_tr, X_va)

        # Controlled ablations & baselines
        oof_rr["Abl_PPG_Only"][va] = _fit_ablation_reg(X_tr[:, idx_ppg], rr_tr, X_va[:, idx_ppg])
        oof_rr["Abl_ECG_Only"][va] = _fit_ablation_reg(X_tr[:, idx_ecg], rr_tr, X_va[:, idx_ecg])
        rr_raw_va, pt_raw_va = train_raw_resp_cnn_fold(X_raw[tr], rr_tr, yt_tr, X_raw[va], seed=42 + fi, epochs=32)
        oof_rr["Raw_1DCNN"][va] = rr_raw_va

        # Strictly nested inner 4-fold patient-disjoint OOF inside training patients ONLY
        in_gkf = GroupKFold(n_splits=4)
        in_mat = np.zeros((int(np.sum(tr)), len(stack_members)), dtype=np.float64)
        in_ppg = np.zeros(int(np.sum(tr)), dtype=np.float64)
        in_ecg = np.zeros(int(np.sum(tr)), dtype=np.float64)
        for j_tr, j_va in in_gkf.split(X_tr, rr_tr, groups=pts_tr):
            r_nn_in, _ = train_dualbranch_resp_fold(
                X_mods[tr][j_tr], X_tr[j_tr], rr_tr[j_tr], yt_tr[j_tr],
                X_mods[tr][j_va], X_tr[j_va], seeds=(42 + fi,), epochs=28,
            )
            in_mat[j_va, 0] = r_nn_in
            in_mat[j_va, 1] = _fit_lgb(X_tr[j_tr], rr_tr[j_tr], X_tr[j_va], seeds=(42,))
            in_mat[j_va, 2] = _fit_catboost(X_tr[j_tr], rr_tr[j_tr], X_tr[j_va], seeds=(42,))
            in_mat[j_va, 3] = _fit_xgb(X_tr[j_tr], rr_tr[j_tr], X_tr[j_va], seeds=(42,))
            in_mat[j_va, 4] = _fit_ridge(X_tr[j_tr], rr_tr[j_tr], X_tr[j_va])
            in_ppg[j_va] = _fit_ablation_reg(X_tr[j_tr][:, idx_ppg], rr_tr[j_tr], X_tr[j_va][:, idx_ppg])
            in_ecg[j_va] = _fit_ablation_reg(X_tr[j_tr][:, idx_ecg], rr_tr[j_tr], X_tr[j_va][:, idx_ecg])

        # Strictly raw single-window apples-to-apples prediction (ZERO temporal smoothing / ZERO look-ahead)
        va_mat = np.column_stack([oof_rr[m][va] for m in stack_members])
        rr_stack_raw, wf = _fit_simplex_mae(in_mat, rr_tr, va_mat, l2_reg=0.02)
        oof_rr["BW_BIDMC_RESP_PRISM"][va] = rr_stack_raw
        fold_weights.append(wf.tolist())

        # Strictly training-fold Gaussian residual survival CDF for qSOFA Tachypnea (RR >= 22 bpm)
        in_stack_tr = in_mat @ wf
        oof_tach["BW_BIDMC_RESP_PRISM"][va] = _calibrate_tachypnea_prob(rr_tr, in_stack_tr, rr_stack_raw)
        for m_i, m_name in enumerate(stack_members):
            oof_tach[m_name][va] = _calibrate_tachypnea_prob(rr_tr, in_mat[:, m_i], oof_rr[m_name][va])
        oof_tach["SmartFusion_Physics"][va] = _calibrate_tachypnea_prob(rr_tr, sf_rr[tr], sf_rr[va])
        oof_tach["Abl_PPG_Only"][va] = _calibrate_tachypnea_prob(rr_tr, in_ppg, oof_rr["Abl_PPG_Only"][va])
        oof_tach["Abl_ECG_Only"][va] = _calibrate_tachypnea_prob(rr_tr, in_ecg, oof_rr["Abl_ECG_Only"][va])
        oof_tach["Raw_1DCNN"][va] = pt_raw_va

        print(
            f"  Fold {fi+1}/5 ({time.perf_counter()-tf:.1f}s) | "
            f"PRISM MAE={mean_absolute_error(rr_va, rr_stack_raw):.3f} | "
            f"DualNN={mean_absolute_error(rr_va, rr_nn_va):.3f} | "
            f"CB={mean_absolute_error(rr_va, oof_rr['CatBoost_RR'][va]):.3f} | "
            f"LGB={mean_absolute_error(rr_va, oof_rr['LightGBM_RR'][va]):.3f} | "
            f"SmartFus={mean_absolute_error(rr_va, sf_rr[va]):.3f} | "
            f"RawCNN={mean_absolute_error(rr_va, rr_raw_va):.3f}",
            flush=True,
        )

    # Evaluate all 10 models + Paired N=53 Patient Wilcoxon MAE + Paired DeLong Tachypnea AUROC
    metrics = {}
    prism_eval = evaluate_resp_model(rr, oof_rr["BW_BIDMC_RESP_PRISM"], y_tach, oof_tach["BW_BIDMC_RESP_PRISM"], patients)
    for m in all_models:
        ev = evaluate_resp_model(rr, oof_rr[m], y_tach, oof_tach[m], patients)
        if m != "BW_BIDMC_RESP_PRISM":
            ev["wilcoxon_pt_mae_vs_prism"] = paired_patient_wilcoxon_mae(prism_eval["patient_maes"], ev["patient_maes"])
            ev["delong_tach_vs_prism"] = delong_paired_test(y_tach, oof_tach["BW_BIDMC_RESP_PRISM"], oof_tach[m])
        else:
            ev["wilcoxon_pt_mae_vs_prism"] = {"wins": 0, "ties": len(uniq_pts), "losses": 0, "p": 1.0}
            ev["delong_tach_vs_prism"] = {"delta_auc": 0.0, "z": 0.0, "p": 1.0}
        metrics[m] = ev

    ranked = sorted(metrics.items(), key=lambda kv: kv[1]["mae"])
    print(f"\n=== PATIENT-DISJOINT 5-FOLD CV LEADERBOARD (ALL {len(uniq_pts)} ICU PATIENTS, {n_win:,} WINDOWS) ===")
    print(f"{'Rk':>2} {'Model':<24} {'MAE':>6} {'RMSE':>6} {'r':>6} {'<=2bpm':>7} {'PtMAE':>6} {'TachAUC':>8} {'Pt W-L (Wilc p)':>17}")
    for rk, (m, ev) in enumerate(ranked, 1):
        w = ev["wilcoxon_pt_mae_vs_prism"]
        wl = "Ref" if m == "BW_BIDMC_RESP_PRISM" else f"{w['wins']}W-{w['losses']}L ({w['p']:.2g})"
        print(
            f"{rk:>2} {m:<24} {ev['mae']:>6.3f} {ev['rmse']:>6.3f} {ev['pearson_r']:>6.3f} "
            f"{100*ev['within_2bpm']:>6.1f}% {ev['patient_mean_mae']:>6.3f} {ev['tach_auroc']:>8.4f} {wl:>17}"
        )

    # Secondary strictly-causal bedside telemetry track: IDENTICAL trailing EWMA (alpha=0.45, <= t only) across ALL 10 models
    ewma_alpha = 0.45
    oof_rr_causal = {m: causal_ewma_per_patient(oof_rr[m], patients, t0_sec, alpha=ewma_alpha) for m in all_models}
    causal_metrics = {}
    prism_causal_ev = evaluate_resp_model(
        rr, oof_rr_causal["BW_BIDMC_RESP_PRISM"], y_tach, oof_tach["BW_BIDMC_RESP_PRISM"], patients
    )
    for m in all_models:
        ev = evaluate_resp_model(rr, oof_rr_causal[m], y_tach, oof_tach[m], patients)
        if m != "BW_BIDMC_RESP_PRISM":
            ev["wilcoxon_pt_mae_vs_prism"] = paired_patient_wilcoxon_mae(
                prism_causal_ev["patient_maes"], ev["patient_maes"]
            )
        else:
            ev["wilcoxon_pt_mae_vs_prism"] = {"wins": 0, "ties": len(uniq_pts), "losses": 0, "p": 1.0}
        causal_metrics[m] = ev
    causal_ranked = sorted(causal_metrics.items(), key=lambda kv: kv[1]["mae"])
    print(f"\n=== SECONDARY STRICTLY-CAUSAL BEDSIDE EWMA (alpha={ewma_alpha}, <=t ONLY, IDENTICAL ON ALL 10 MODELS) ===")
    for rk, (m, ev) in enumerate(causal_ranked, 1):
        w = ev["wilcoxon_pt_mae_vs_prism"]
        wl = "Ref" if m == "BW_BIDMC_RESP_PRISM" else f"{w['wins']}W-{w['losses']}L ({w['p']:.2g})"
        print(
            f"{rk:>2} {m:<24} MAE={ev['mae']:.3f}  RMSE={ev['rmse']:.3f}  r={ev['pearson_r']:.3f}  "
            f"<=2bpm={100*ev['within_2bpm']:.1f}%  PtMAE={ev['patient_mean_mae']:.3f}  {wl}"
        )

    conformal = run_conformal_icu_safety_oof(
        rr, oof_rr["BW_BIDMC_RESP_PRISM"], y_tach, oof_tach["BW_BIDMC_RESP_PRISM"], folds
    )
    print("\n=== CONFORMAL ICU RR INTERVALS & MONDRIAN qSOFA TACHYPNEA ALARMS (STRICTLY OOF) ===")
    for k, cv in conformal.items():
        print(
            f"  {k}: RR_PI_Cov={100*cv['rr_pi_empirical_coverage']:.2f}% "
            f"(Width={cv['rr_pi_mean_width_bpm']:.2f} bpm, Winkler={cv['rr_pi_winkler']:.2f}) | "
            f"TachCov={100*cv['tach_empirical_coverage']:.2f}% "
            f"(AutoNorm={100*cv['auto_normal_frac']:.1f}%, MissTach={cv['missed_tachypnea_in_auto_normal_count']}/{int(y_tach.sum())}, "
            f"AlarmPPV={100*cv['auto_alarm_ppv']:.1f}%)"
        )

    null_ctrl = run_shuffled_target_null(X_full, rr, folds)
    print(f"\n5-Seed Shuffled-Target Null Control: mean Pearson r={null_ctrl['mean_r']:.5f} +/- {null_ctrl['std_r']:.5f}, MAE={null_ctrl['mean_mae']:.3f}")

    # Save exact offline OOF replay NPZ & JSON receipt
    replay_path = RES_DIR / "bidmc_oof_replay.npz"
    save_kw = {"rr": rr, "y_tach": y_tach, "patients": patients, "t0_sec": t0_sec, "folds": folds}
    for m in all_models:
        save_kw[f"oof_rr_{m}"] = oof_rr[m].astype(np.float64)
        save_kw[f"oof_rr_causal_{m}"] = oof_rr_causal[m].astype(np.float64)
        save_kw[f"oof_tach_{m}"] = oof_tach[m].astype(np.float64)
    np.savez_compressed(replay_path, **save_kw)

    mean_w = np.mean(np.array(fold_weights), axis=0)
    res_json = {
        "benchmark": "BW-BIDMC-RESP-PRISM",
        "dataset": "PhysioNet BIDMC PPG and Respiration Dataset v1.0.0",
        "protocol_primary": "strict_single_window_32s_zero_smoothing_identical_all_10_models",
        "protocol_secondary": f"strict_causal_trailing_ewma_alpha_{ewma_alpha}_zero_future_lookahead_identical_all_10_models",
        "n_patients": int(len(uniq_pts)),
        "patient_ids": uniq_pts.tolist(),
        "n_windows": int(n_win),
        "n_tachypnea": int(y_tach.sum()),
        "n_features": int(X_full.shape[1]),
        "feature_blocks": {
            "ppg_modulations": int(len(idx_ppg)),
            "ecg_modulations": int(len(idx_ecg)),
            "cross_modal_fusion": int(len(idx_cross)),
        },
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "stack_members": stack_members,
        "stack_mean_weights": {m: round(float(w), 4) for m, w in zip(stack_members, mean_w)},
        "leaderboard_order": [k for k, _ in ranked],
        "metrics": metrics,
        "causal_ewma_alpha": ewma_alpha,
        "causal_ewma_leaderboard_order": [k for k, _ in causal_ranked],
        "causal_ewma_metrics": causal_metrics,
        "conformal_safety": conformal,
        "isolation_audit": iso,
        "null_control": null_ctrl,
        "oof_replay_sha256": hashlib.sha256(replay_path.read_bytes()).hexdigest(),
    }
    res_path = RES_DIR / "bidmc_prism_results.json"
    res_path.write_text(json.dumps(res_json, indent=2), encoding="utf-8")
    print(f"\nSaved {res_path} & {replay_path} | Total elapsed: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
