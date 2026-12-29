"""
bidmc_neural_net.py
GPU-accelerated 1D Deep Learning architectures for ICU PPG+ECG Respiratory Rate
estimation and qSOFA clinical tachypnea (RR >= 22 bpm) detection on PhysioNet
BIDMC (53 ICU patients, 32-second windows resampled at 4 Hz = 128 steps):

  - RawResp1DCNN: Pure 2-channel raw (PPG, ECG) 1D-CNN baseline (no 6-modulation
    physiological extraction).
  - DualBranchRespSEResNet: 6-channel Respiratory Modulation 1D SE-ResNet +
    Temporal Self-Attention fused with a LayerNorm-Residual Spectral/SmartFusion
    Tabular MLP, outputting continuous RR (breaths/min) via Huber/L1 loss plus
    an auxiliary qSOFA tachypnea (RR >= 22 bpm) probability logit!

Strictly patient-fold isolated with GPU-resident tensor batching.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def select_device(min_free_gb: float = 0.8) -> torch.device:
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b / (1024 ** 3) >= min_free_gb:
                return torch.device("cuda")
        except Exception:
            return torch.device("cuda")
    return torch.device("cpu")


class RawResp1DCNN(nn.Module):
    def __init__(self, in_ch: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.Conv1d(24, 48, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Conv1d(48, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head_rr = nn.Linear(64, 1)
        self.head_tach = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x).squeeze(-1)
        return self.head_rr(h).squeeze(-1), self.head_tach(h).squeeze(-1)


class DualBranchRespSEResNet(nn.Module):
    """6-modulation 1D SE-ResNet + Temporal Attention + Spectral Tabular MLP."""

    def __init__(self, in_ch: int = 6, tab_dim: int = 152, drop: float = 0.30) -> None:
        super().__init__()
        self.stem_s = nn.Conv1d(in_ch, 24, kernel_size=5, stride=2, padding=2, bias=False)
        self.stem_l = nn.Conv1d(in_ch, 24, kernel_size=15, stride=2, padding=7, bias=False)
        self.bn0 = nn.BatchNorm1d(48)
        self.c2 = nn.Sequential(
            nn.Conv1d(48, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Conv1d(64, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
        )
        self.se = nn.Sequential(
            nn.Linear(64, 16),
            nn.SiLU(),
            nn.Linear(16, 64),
            nn.Sigmoid(),
        )
        self.attn = nn.Sequential(
            nn.Conv1d(64, 16, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(16, 1, kernel_size=1),
        )
        self.tab = nn.Sequential(
            nn.Linear(tab_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(drop * 0.7),
        )
        self.fuse = nn.Sequential(
            nn.Linear(64 + 64 + 64, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.head_rr = nn.Linear(96, 1)
        self.head_tach = nn.Linear(96, 1)

    def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.bn0(torch.cat([self.stem_s(x_seq), self.stem_l(x_seq)], dim=1)))
        h = self.c2(h)
        h = h * self.se(h.mean(dim=-1)).unsqueeze(-1)
        w = torch.softmax(self.attn(h), dim=-1)
        h_attn = torch.sum(h * w, dim=-1)
        h_max = torch.amax(h, dim=-1)
        h_tab = self.tab(x_tab)
        z = self.fuse(torch.cat([h_attn, h_max, h_tab], dim=1))
        return self.head_rr(z).squeeze(-1), self.head_tach(z).squeeze(-1)


def train_raw_resp_cnn_fold(
    x_tr: np.ndarray,
    rr_tr: np.ndarray,
    y_tach_tr: np.ndarray,
    x_va: np.ndarray,
    seed: int = 42,
    epochs: int = 35,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device()

    rr_mu = float(np.mean(rr_tr))
    rr_sd = float(np.std(rr_tr)) + 1e-6
    rr_z = ((rr_tr - rr_mu) / rr_sd).astype(np.float32)

    xt = torch.from_numpy(x_tr.astype(np.float32)).to(device)
    xv = torch.from_numpy(x_va.astype(np.float32)).to(device)
    yr = torch.from_numpy(rr_z).to(device)
    yt = torch.from_numpy(y_tach_tr.astype(np.float32)).to(device)

    model = RawResp1DCNN(in_ch=x_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    c_rr = nn.SmoothL1Loss()
    c_t = nn.BCEWithLogitsLoss()
    n = xt.shape[0]

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            pr, pt = model(xt[idx])
            loss = c_rr(pr, yr[idx]) + 0.35 * c_t(pt, yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pr_v, pt_v = model(xv)
        rr_hat = pr_v.cpu().numpy() * rr_sd + rr_mu
        p_tach = torch.sigmoid(pt_v).cpu().numpy()
    return np.clip(rr_hat, 4.0, 42.0).astype(np.float64), p_tach.astype(np.float64)


def train_dualbranch_resp_fold(
    x_seq_tr: np.ndarray,
    x_tab_tr: np.ndarray,
    rr_tr: np.ndarray,
    y_tach_tr: np.ndarray,
    x_seq_va: np.ndarray,
    x_tab_va: np.ndarray,
    seeds: tuple[int, ...] = (42, 137),
    epochs: int = 42,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    device = select_device()

    med = np.median(x_tab_tr, axis=0)
    iqr = np.percentile(x_tab_tr, 75, axis=0) - np.percentile(x_tab_tr, 25, axis=0)
    sc = np.where(iqr > 1e-6, iqr, np.std(x_tab_tr, axis=0) + 1e-6)
    xt_tr = np.clip((x_tab_tr - med) / sc, -6.0, 6.0).astype(np.float32)
    xt_va = np.clip((x_tab_va - med) / sc, -6.0, 6.0).astype(np.float32)

    rr_mu = float(np.mean(rr_tr))
    rr_sd = float(np.std(rr_tr)) + 1e-6
    rr_z = ((rr_tr - rr_mu) / rr_sd).astype(np.float32)

    s_t = torch.from_numpy(x_seq_tr.astype(np.float32)).to(device)
    t_t = torch.from_numpy(xt_tr).to(device)
    s_v = torch.from_numpy(x_seq_va.astype(np.float32)).to(device)
    t_v = torch.from_numpy(xt_va).to(device)
    yr = torch.from_numpy(rr_z).to(device)
    yt = torch.from_numpy(y_tach_tr.astype(np.float32)).to(device)
    n = s_t.shape[0]

    rr_ens = np.zeros(len(x_seq_va), dtype=np.float64)
    pt_ens = np.zeros(len(x_seq_va), dtype=np.float64)

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = DualBranchRespSEResNet(in_ch=x_seq_tr.shape[1], tab_dim=xt_tr.shape[1], drop=0.30).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        c_rr = nn.SmoothL1Loss(beta=0.35)
        c_t = nn.BCEWithLogitsLoss()

        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                sb = s_t[idx]
                tb = t_t[idx]
                if torch.rand(1).item() < 0.65:
                    sb = sb + 0.04 * torch.randn_like(sb)
                    tb = tb + 0.05 * torch.randn_like(tb)
                opt.zero_grad(set_to_none=True)
                pr, pt = model(sb, tb)
                loss = c_rr(pr, yr[idx]) + 0.30 * c_t(pt, yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            pr_v, pt_v = model(s_v, t_v)
            rr_ens += (pr_v.cpu().numpy() * rr_sd + rr_mu) / len(seeds)
            pt_ens += torch.sigmoid(pt_v).cpu().numpy() / len(seeds)

    return np.clip(rr_ens, 4.0, 42.0), pt_ens
