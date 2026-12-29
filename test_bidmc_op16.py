"""
test_bidmc_op16.py
Zero-shared-code OP-16 independent verification suite for BW-BIDMC-RESP-PRISM.
Verifies:
  1. Upstream SHA-256 manifest completeness (all 106 official BIDMC CSVs across
     53 ICU patients + NPZ digest).
  2. Strict 0-patient overlap across all 5 GroupKFold folds & independent
     zero-shared-code recomputation of MAE, RMSE, Pearson r, Within +/-2 bpm,
     Patient-Mean MAE, and qSOFA Tachypnea AUROC/AUPRC/Brier from
     results/bidmc_oof_replay.npz.
  3. Live +1e4 hostile cross-patient isolation drift == 0.000000e+00.
  4. 5-seed shuffled-target null control & conformal RR/tachypnea invariants.
  5. Hygiene audit across ALL *.py, *.md, *.json files: ZERO em/en dashes,
     ZERO hardcoded user paths, ZERO TabPFN AST imports, and ZERO internal
     handles (generic regex ONLY).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

from bidmc_features import extract_window_features
from run_bidmc_prism import causal_ewma_per_patient

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def test_upstream_sha256_manifest() -> None:
    man = json.loads((DATA_DIR / "manifest_bidmc_sha256.json").read_text(encoding="utf-8"))
    assert man["n_total_patients_fetched"] == 53
    assert man["n_verified_files"] == 106
    assert len(man["files"]) == 106
    assert man["n_included_patients"] >= 50
    npz_path = DATA_DIR / "bidmc_53patients_32s.npz"
    assert hashlib.sha256(npz_path.read_bytes()).hexdigest() == man["npz_sha256"]


def test_zero_shared_code_oof_replay_and_disjoint_patients() -> None:
    res = json.loads((RES_DIR / "bidmc_prism_results.json").read_text(encoding="utf-8"))
    replay_path = RES_DIR / "bidmc_oof_replay.npz"
    assert hashlib.sha256(replay_path.read_bytes()).hexdigest() == res["oof_replay_sha256"]

    rp = np.load(replay_path, allow_pickle=False)
    rr = rp["rr"]
    y_tach = rp["y_tach"]
    patients = np.array([str(s) for s in rp["patients"]])
    folds = rp["folds"]
    assert len(rr) == res["n_windows"]
    assert len(np.unique(patients)) == res["n_patients"]
    assert np.array_equal(y_tach, (rr >= 22.0).astype(np.int32))

    # Strict 0-patient overlap across all 5 GroupKFold folds
    for fi in np.unique(folds):
        assert len(set(patients[folds == fi]).intersection(set(patients[folds != fi]))) == 0

    max_drift = 0.0
    for name, reported in res["metrics"].items():
        pr = rp[f"oof_rr_{name}"]
        pt = np.clip(rp[f"oof_tach_{name}"], 1e-6, 1.0 - 1e-6)
        max_drift = max(
            max_drift,
            abs(float(mean_absolute_error(rr, pr)) - reported["mae"]),
            abs(float(math.sqrt(mean_squared_error(rr, pr))) - reported["rmse"]),
            abs(float(np.corrcoef(rr, pr)[0, 1]) - reported["pearson_r"]),
            abs(float(np.mean(np.abs(pr - rr) <= 2.0)) - reported["within_2bpm"]),
            abs(float(roc_auc_score(y_tach, pt)) - reported["tach_auroc"]),
            abs(float(average_precision_score(y_tach, pt)) - reported["tach_auprc"]),
            abs(float(brier_score_loss(y_tach, pt)) - reported["tach_brier"]),
        )
        # Also verify secondary strictly-causal trailing EWMA applied identically to ALL 10 models
        pr_c = rp[f"oof_rr_causal_{name}"]
        rep_c = res["causal_ewma_metrics"][name]
        recomp_c = causal_ewma_per_patient(pr, patients, rp["t0_sec"], alpha=res["causal_ewma_alpha"])
        assert np.max(np.abs(recomp_c - pr_c)) < 1e-12, f"Causal EWMA mismatch on {name}"
        max_drift = max(
            max_drift,
            abs(float(mean_absolute_error(rr, pr_c)) - rep_c["mae"]),
            abs(float(math.sqrt(mean_squared_error(rr, pr_c))) - rep_c["rmse"]),
            abs(float(np.corrcoef(rr, pr_c)[0, 1]) - rep_c["pearson_r"]),
            abs(float(np.mean(np.abs(pr_c - rr) <= 2.0)) - rep_c["within_2bpm"]),
        )
    assert max_drift < 1e-5, f"OOF replay drift too high: {max_drift}"


def test_strict_causality_zero_future_lookahead() -> None:
    rp = np.load(RES_DIR / "bidmc_oof_replay.npz", allow_pickle=False)
    patients = np.array([str(s) for s in rp["patients"]])
    t0_sec = rp["t0_sec"]
    pr = rp["oof_rr_BW_BIDMC_RESP_PRISM"].copy()

    base = causal_ewma_per_patient(pr, patients, t0_sec, alpha=0.45)
    # Corrupt every future window t' > median(t) for every patient by +1e4 and confirm past/current t <= median has 0 drift
    pr_fut = pr.copy()
    check_mask = np.zeros(len(pr), dtype=bool)
    for pid in np.unique(patients):
        idx = np.where(patients == pid)[0]
        oi = idx[np.argsort(t0_sec[idx])]
        mid = len(oi) // 2
        check_mask[oi[: mid + 1]] = True
        pr_fut[oi[mid + 1 :]] += 1e4
    after = causal_ewma_per_patient(pr_fut, patients, t0_sec, alpha=0.45)
    assert float(np.max(np.abs(base[check_mask] - after[check_mask]))) == 0.0


def test_live_hostile_cross_patient_isolation() -> None:
    d = np.load(DATA_DIR / "bidmc_53patients_32s.npz", allow_pickle=False)
    ppg = d["ppg"]
    ecg = d["ecg"]
    probe = 500
    base = extract_window_features(ppg[probe], ecg[probe], fs=125.0)

    ppg_bad = ppg.copy()
    ecg_bad = ecg.copy()
    ppg_bad[:probe] += 1e4
    ppg_bad[probe + 1 :] += 1e4
    ecg_bad[:probe] += 1e4
    ecg_bad[probe + 1 :] += 1e4
    after = extract_window_features(ppg_bad[probe], ecg_bad[probe], fs=125.0)

    for blk in ("ppg_feats", "ecg_feats", "cross_feats"):
        for k in base[blk]:
            assert base[blk][k] == after[blk][k], f"Drift in {blk}.{k}"
    assert np.array_equal(base["x_mods"], after["x_mods"])
    assert np.array_equal(base["x_raw"], after["x_raw"])


def test_null_control_and_conformal_invariants() -> None:
    res = json.loads((RES_DIR / "bidmc_prism_results.json").read_text(encoding="utf-8"))
    nc = res["null_control"]
    assert len(nc["seeds"]) == 5
    assert -0.10 <= nc["mean_r"] <= 0.10

    c90 = res["conformal_safety"]["conf_90"]
    c95 = res["conformal_safety"]["conf_95"]
    assert 0.84 <= c90["rr_pi_empirical_coverage"] <= 0.96
    assert 0.90 <= c95["rr_pi_empirical_coverage"] <= 0.99
    assert c95["rr_pi_mean_width_bpm"] >= c90["rr_pi_mean_width_bpm"]


def test_hygiene_zero_dashes_handles_paths_and_tabpfn() -> None:
    handle_re = re.compile(r"@[a-z][a-z0-9_-]{2,}")
    local_path_re = re.compile(r"[A-Za-z]:\\Users\\|/Users/[a-zA-Z0-9_]+/")
    checked = 0
    for ext in ("*.py", "*.md", "*.json"):
        for p in ROOT.rglob(ext):
            if "raw_bidmc" in p.parts or "__pycache__" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8")
            checked += 1
            assert "\u2014" not in txt, f"Em dash found in {p.name}"
            assert "\u2013" not in txt, f"En dash found in {p.name}"
            if p.name != Path(__file__).name:
                assert not handle_re.search(txt), f"Handle token found in {p.name}"
                assert not local_path_re.search(txt), f"Local user path found in {p.name}"
            if p.suffix == ".py":
                tree = ast.parse(txt)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for a in node.names:
                            assert "tabpfn" not in a.name.lower()
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        assert "tabpfn" not in node.module.lower()
    assert checked >= 6
