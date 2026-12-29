"""
fetch_bidmc.py
Download and cryptographically verify ALL 53 ICU patients' official 125 Hz
waveform CSVs (bidmc_XX_Signals.csv) and 1 Hz numeric reference CSVs
(bidmc_XX_Numerics.csv) = 106 files from the PhysioNet BIDMC PPG and
Respiration Dataset (v1.0.0: https://physionet.org/files/bidmc/1.0.0/)
against upstream PhysioNet SHA256SUMS.txt.

Strictly extracts ONLY PPG (PLETH) and single-lead ECG (II, falling back to V
or first ECG lead if II is absent) as model inputs, plus 1 Hz reference RESP
(breaths/min) strictly as the evaluation target. Impedance pneumography (RESP
waveform) and monitor HR/PULSE/SpO2 numerics are NEVER saved as inputs.

Slices non-overlapping / strided 32-second windows (8-second stride = ~56
windows per 8-minute ICU recording -> ~2,900 patient-windows across all 53
unique ICU patients), discarding ONLY windows with missing/NaN ground-truth
reference RESP or flatline sensor dropouts.
"""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://physionet.org/files/bidmc/1.0.0/"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_bidmc"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_url(url: str, retries: int = 4) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BW-BIDMC-RESP-PRISM/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def download_and_verify(rel_name: str, expected_sha: str) -> tuple[str, int, str]:
    dst = RAW_DIR / rel_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and sha256_file(dst) == expected_sha:
        return rel_name, dst.stat().st_size, expected_sha
    raw = fetch_url(BASE_URL + rel_name)
    got = sha256_bytes(raw)
    if got != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {rel_name}: expected {expected_sha}, got {got}")
    dst.write_bytes(raw)
    return rel_name, len(raw), got


def _to_float(tok: str) -> float:
    s = tok.strip()
    if not s or s.lower() == "nan":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_patient(pid_num: int, win_sec: int = 32, step_sec: int = 8, fs: int = 125) -> dict:
    pid = f"bidmc_{pid_num:02d}"
    sig_path = RAW_DIR / "bidmc_csv" / f"{pid}_Signals.csv"
    num_path = RAW_DIR / "bidmc_csv" / f"{pid}_Numerics.csv"

    # Parse 1 Hz reference RESP from Numerics.csv
    resp_1hz = []
    with num_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        hdr = [c.strip() for c in next(reader)]
        resp_col = hdr.index("RESP")
        for row in reader:
            if len(row) > resp_col:
                resp_1hz.append(_to_float(row[resp_col]))
    resp_arr = np.asarray(resp_1hz, dtype=np.float32)

    # Parse 125 Hz PLETH (PPG) + single-lead ECG (prefer II, else V, else AVR, else first non-RESP/PLETH)
    with sig_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        hdr = [c.strip() for c in next(reader)]
        ppg_col = hdr.index("PLETH")
        ecg_col = None
        ecg_lead = ""
        for pref in ("II", "V", "AVR", "I", "III"):
            if pref in hdr:
                ecg_col = hdr.index(pref)
                ecg_lead = pref
                break
        assert ecg_col is not None, f"{pid}: no ECG column found in {hdr}"
        ppg_list = []
        ecg_list = []
        for row in reader:
            if len(row) > max(ppg_col, ecg_col):
                ppg_list.append(_to_float(row[ppg_col]))
                ecg_list.append(_to_float(row[ecg_col]))

    ppg = np.asarray(ppg_list, dtype=np.float32)
    ecg = np.asarray(ecg_list, dtype=np.float32)

    # Slice 32-second windows with 8-second stride
    n_sec = min(len(resp_arr), len(ppg) // fs)
    win_samp = win_sec * fs  # 4000 samples
    ppg_wins, ecg_wins, rr_targets, start_secs = [], [], [], []
    for t0 in range(0, n_sec - win_sec + 1, step_sec):
        r_seg = resp_arr[t0 : t0 + win_sec]
        valid_r = np.isfinite(r_seg) & (r_seg >= 4.0) & (r_seg <= 45.0)
        if np.mean(valid_r) < 0.75:
            continue
        p_seg = ppg[t0 * fs : t0 * fs + win_samp]
        e_seg = ecg[t0 * fs : t0 * fs + win_samp]
        if not (np.all(np.isfinite(p_seg)) and np.all(np.isfinite(e_seg))):
            continue
        if float(np.std(p_seg)) < 1e-5 or float(np.std(e_seg)) < 1e-5:
            continue
        ppg_wins.append(p_seg)
        ecg_wins.append(e_seg)
        rr_targets.append(float(np.median(r_seg[valid_r])))
        start_secs.append(t0)

    if not ppg_wins:
        return {
            "pid": pid, "ecg_lead": ecg_lead, "n_windows": 0,
            "ppg": np.zeros((0, win_samp), dtype=np.float32),
            "ecg": np.zeros((0, win_samp), dtype=np.float32),
            "rr": np.zeros((0,), dtype=np.float32),
            "t0": np.zeros((0,), dtype=np.int32),
        }
    return {
        "pid": pid,
        "ecg_lead": ecg_lead,
        "n_windows": len(ppg_wins),
        "ppg": np.stack(ppg_wins, axis=0),
        "ecg": np.stack(ecg_wins, axis=0),
        "rr": np.asarray(rr_targets, dtype=np.float32),
        "t0": np.asarray(start_secs, dtype=np.int32),
    }


def main() -> None:
    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    sha_bytes = fetch_url(BASE_URL + "SHA256SUMS.txt")
    (DATA_DIR / "SHA256SUMS.txt").write_bytes(sha_bytes)
    expected: dict[str, str] = {}
    for ln in sha_bytes.decode("utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 2:
            expected[parts[1]] = parts[0]

    targets = []
    for i in range(1, 54):
        for kind in ("Signals", "Numerics"):
            rel = f"bidmc_csv/bidmc_{i:02d}_{kind}.csv"
            assert rel in expected, f"Missing upstream SHA-256 for {rel}"
            targets.append((rel, expected[rel]))

    print(f"Downloading & SHA-256 verifying {len(targets)} official BIDMC ICU CSVs (53 patients)...", flush=True)
    verified: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(download_and_verify, rel, sh) for rel, sh in targets]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rel, sz, h = fut.result()
            verified[rel] = {"bytes": sz, "sha256": h}
            if idx % 25 == 0 or idx == len(targets):
                print(f"  Verified {idx}/{len(targets)} CSVs ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("Parsing 53 ICU patients into 32-second 125 Hz PPG+ECG windows...", flush=True)
    ppg_all, ecg_all, rr_all, t0_all, pid_all = [], [], [], [], []
    patient_audit = {}
    for i in range(1, 54):
        out = parse_patient(i, win_sec=32, step_sec=8, fs=125)
        patient_audit[out["pid"]] = {
            "ecg_lead": out["ecg_lead"],
            "n_windows": int(out["n_windows"]),
            "rr_mean": round(float(np.mean(out["rr"])), 2) if out["n_windows"] > 0 else None,
        }
        if out["n_windows"] > 0:
            ppg_all.append(out["ppg"])
            ecg_all.append(out["ecg"])
            rr_all.append(out["rr"])
            t0_all.append(out["t0"])
            pid_all.extend([out["pid"]] * out["n_windows"])

    ppg_cat = np.concatenate(ppg_all, axis=0).astype(np.float32)
    ecg_cat = np.concatenate(ecg_all, axis=0).astype(np.float32)
    rr_cat = np.concatenate(rr_all, axis=0).astype(np.float32)
    t0_cat = np.concatenate(t0_all, axis=0).astype(np.int32)
    pid_cat = np.array(pid_all)
    n_inc_patients = int(len(np.unique(pid_cat)))

    npz_path = DATA_DIR / "bidmc_53patients_32s.npz"
    np.savez_compressed(
        npz_path,
        ppg=ppg_cat,
        ecg=ecg_cat,
        rr=rr_cat,
        t0_sec=t0_cat,
        patients=pid_cat,
        fs=np.float32(125.0),
    )

    manifest = {
        "dataset": "PhysioNet BIDMC PPG and Respiration Dataset v1.0.0",
        "source_url": BASE_URL,
        "n_total_patients_fetched": 53,
        "n_included_patients": n_inc_patients,
        "n_verified_files": len(verified),
        "n_windows": int(len(rr_cat)),
        "window_sec": 32,
        "stride_sec": 8,
        "fs_hz": 125,
        "rr_mean": round(float(np.mean(rr_cat)), 2),
        "rr_std": round(float(np.std(rr_cat)), 2),
        "rr_min": round(float(np.min(rr_cat)), 2),
        "rr_max": round(float(np.max(rr_cat)), 2),
        "n_tachypnea_ge_22": int(np.sum(rr_cat >= 22.0)),
        "tachypnea_frac": round(float(np.mean(rr_cat >= 22.0)), 4),
        "npz_path": str(npz_path.relative_to(ROOT)),
        "npz_bytes": int(npz_path.stat().st_size),
        "npz_sha256": sha256_file(npz_path),
        "sha256sums_sha256": sha256_bytes(sha_bytes),
        "patient_audit": patient_audit,
        "files": dict(sorted(verified.items())),
    }
    (DATA_DIR / "manifest_bidmc_sha256.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"DONE in {time.perf_counter()-t0:.1f}s | {n_inc_patients}/53 patients | "
        f"{len(rr_cat):,} 32s windows | RR={manifest['rr_mean']} +/- {manifest['rr_std']} bpm | "
        f"Tachypnea(>=22): {manifest['n_tachypnea_ge_22']} ({100*manifest['tachypnea_frac']:.1f}%) | "
        f"NPZ={manifest['npz_bytes']:,} B",
        flush=True,
    )


if __name__ == "__main__":
    main()
