"""
scripts/run_gnn_frontier3.py - Genuine PyTorch Spatiotemporal GNN Benchmark & Ablation
=====================================================================================
Evaluates on REAL 14-day continuous Porto taxi GPS flows ([3827, 336], hourly):
  Chronological split: 70% train / 15% val / 15% test (S=6 -> H=3, with sin/cos ToD).
  Models trained fairly with Adam + validation early stopping:
    1. HA (Historical Average, per-edge hour-of-day mean on train split)
    2. GCN (Kipf & Welling 2017) - edge-graph spectral convolution + TCN
    3. DCRNN (Li et al. 2018) - bidirectional diffusion GRU
    4. Graph WaveNet (Wu et al. 2019) - gated TCN + diffusion + adaptive adjacency
    5. CWN (Bodnar et al. 2021) - cellular L1_down + L1_up + TCN (no Hodge projectors)
    6. HC-STN (w/o Delta-loss) - ablation without coarse OD / Delta regularization
    7. HC-STN (Ours) - full Hodge-Cellular STN with multi-scale Galerkin & Delta loss
"""
import os
import sys
import time
import numpy as np
import scipy.sparse as sp
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.prepare_porto import build_porto_complex
from src.quotient import voronoi_zoning, quotient
from src.hodge_cwn import (
    HodgeCellularSTN,
    DilatedCausalConv,
    precompute_hodge_operators,
    scipy_to_torch_sparse,
    _sparse_apply,
    _dense_apply,
)

FIGS_DIR = os.path.join(ROOT_DIR, "figs")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(FIGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_spatiotemporal_dataset(F_mat, S=6, H=3):
    """
    Builds sliding windows [N, 3, E, S] (normalized flow + sin/cos hour-of-day)
    and raw targets [N, H, E], split chronologically 70% / 15% / 15%.
    """
    E, T = F_mat.shape
    N = T - S - H + 1
    n_train = int(0.70 * N)
    n_val = int(0.15 * N)

    # Strict training-only normalization stats
    t_train_end = n_train + S + H - 1
    F_tr = F_mat[:, :t_train_end]
    mu = F_tr.mean(axis=1).astype(np.float32)               # [E]
    sigma = (F_tr.std(axis=1) + 1.0).astype(np.float32)     # [E]

    hours = np.arange(T) % 24
    sin_tod = np.sin(2.0 * np.pi * hours / 24.0).astype(np.float32)
    cos_tod = np.cos(2.0 * np.pi * hours / 24.0).astype(np.float32)

    F_norm = ((F_mat - mu[:, None]) / sigma[:, None]).astype(np.float32)

    xs, ys, target_hours = [], [], []
    for t in range(N):
        flow_win = F_norm[:, t : t + S]  # [E, S]
        s_win = np.broadcast_to(sin_tod[t : t + S][None, :], (E, S))
        c_win = np.broadcast_to(cos_tod[t : t + S][None, :], (E, S))
        xs.append(np.stack([flow_win, s_win, c_win], axis=0))  # [3, E, S]
        ys.append(F_mat[:, t + S : t + S + H].T)               # [H, E] raw
        target_hours.append(hours[t + S : t + S + H])

    X_all = np.stack(xs, axis=0)
    Y_all = np.stack(ys, axis=0).astype(np.float32)
    H_all = np.stack(target_hours, axis=0)

    splits = {
        "X_tr": torch.from_numpy(X_all[:n_train]),
        "Y_tr": torch.from_numpy(Y_all[:n_train]),
        "X_va": torch.from_numpy(X_all[n_train : n_train + n_val]),
        "Y_va": torch.from_numpy(Y_all[n_train : n_train + n_val]),
        "X_te": torch.from_numpy(X_all[n_train + n_val :]),
        "Y_te": Y_all[n_train + n_val :],
        "H_te": H_all[n_train + n_val :],
        "mu": torch.from_numpy(mu),
        "sigma": torch.from_numpy(sigma),
        "F_tr_raw": F_tr,
    }
    return splits


def predict_ha_tod(F_tr_raw, H_te):
    """Historical Average baseline: per-edge, per-hour-of-day training mean."""
    E, T_tr = F_tr_raw.shape
    hod_means = np.zeros((24, E), dtype=np.float32)
    tr_hours = np.arange(T_tr) % 24
    for h in range(24):
        mask = tr_hours == h
        if mask.any():
            hod_means[h] = F_tr_raw[:, mask].mean(axis=1)
    # H_te has shape [N_te, H]
    return hod_means[H_te]  # [N_te, H, E]


# =============================================================================
# Baseline PyTorch Architectures (Fairly Matched Parameter Budget & Training)
# =============================================================================

class EdgeGCNBaseline(nn.Module):
    """PyTorch GCN (Kipf & Welling 2017) on edge-line graph + temporal conv."""

    def __init__(self, in_dim, hidden_dim, seq_len, pred_len, A_norm_sp, K_hops=2):
        super().__init__()
        self.pred_len = pred_len
        self.K_hops = K_hops
        self.register_buffer("A_sp", A_norm_sp)
        self.in_proj = nn.Conv2d(in_dim, hidden_dim, (1, 1))
        self.tcn1 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=1)
        self.tcn2 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=2)
        self.weights1 = nn.Parameter(torch.randn(K_hops + 1, hidden_dim, hidden_dim) * 0.1)
        self.weights2 = nn.Parameter(torch.randn(K_hops + 1, hidden_dim, hidden_dim) * 0.1)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, (1, 1)),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, pred_len, (1, 1)),
        )

    def _gcn_layer(self, h, weights):
        x_p = h.permute(0, 3, 2, 1)  # [B, T, E, C]
        out = torch.zeros_like(x_p)
        cur = x_p
        for k in range(self.K_hops + 1):
            out = out + torch.matmul(cur, weights[k])
            if k < self.K_hops:
                cur = _sparse_apply(self.A_sp, cur)
        return out.permute(0, 3, 2, 1)

    def forward(self, x):
        h = F.relu(self.in_proj(x))
        r1 = self.tcn1(h)
        h = F.relu(r1 + self._gcn_layer(r1, self.weights1))
        h = self.norm1(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        r2 = self.tcn2(h)
        h = F.relu(r2 + self._gcn_layer(r2, self.weights2))
        h = self.norm2(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        out = self.head(h[:, :, :, -1:]).squeeze(-1)  # [B, pred_len, E]
        return out


class EdgeDCRNNBaseline(nn.Module):
    """PyTorch DCRNN (Li et al. 2018): bidirectional diffusion GRU."""

    def __init__(self, in_dim, hidden_dim, seq_len, pred_len, A_fwd_sp, A_bwd_sp):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pred_len = pred_len
        self.register_buffer("A_fwd", A_fwd_sp)
        self.register_buffer("A_bwd", A_bwd_sp)
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        # Diffusion linear for GRU gates (reset, update, candidate)
        self.gate_lin = nn.Linear(hidden_dim * 2 * 3, hidden_dim * 2)
        self.cand_lin = nn.Linear(hidden_dim * 2 * 3, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pred_len),
        )

    def _diff_cat(self, z):
        # z: [B, E, C] -> concat(z, A_fwd @ z, A_bwd @ z) -> [B, E, 3C]
        z4 = z.unsqueeze(1)
        zf = _sparse_apply(self.A_fwd, z4).squeeze(1)
        zb = _sparse_apply(self.A_bwd, z4).squeeze(1)
        return torch.cat([z, zf, zb], dim=-1)

    def forward(self, x):
        # x: [B, C_in, E, T]
        B, _, E, T = x.shape
        h = torch.zeros(B, E, self.hidden_dim, device=x.device, dtype=x.dtype)
        for t in range(T):
            xt = F.relu(self.in_proj(x[:, :, :, t].permute(0, 2, 1)))  # [B, E, C]
            cat_in = self._diff_cat(torch.cat([xt, h], dim=-1))
            r, u = torch.sigmoid(self.gate_lin(cat_in)).chunk(2, dim=-1)
            cat_c = self._diff_cat(torch.cat([xt, r * h], dim=-1))
            c_tilde = torch.tanh(self.cand_lin(cat_c))
            h = u * h + (1.0 - u) * c_tilde
        out = self.head(h)  # [B, E, pred_len]
        return out.permute(0, 2, 1)


class EdgeGraphWaveNetBaseline(nn.Module):
    """PyTorch Graph WaveNet (Wu et al. 2019): gated TCN + bidirectional diffusion + adaptive adj."""

    def __init__(self, in_dim, hidden_dim, seq_len, pred_len, A_fwd_sp, A_bwd_sp, embed_dim=16):
        super().__init__()
        self.pred_len = pred_len
        self.register_buffer("A_fwd", A_fwd_sp)
        self.register_buffer("A_bwd", A_bwd_sp)
        E = A_fwd_sp.shape[0]
        self.E1 = nn.Parameter(torch.randn(E, embed_dim) * 0.05)
        self.E2 = nn.Parameter(torch.randn(E, embed_dim) * 0.05)

        self.in_proj = nn.Conv2d(in_dim, hidden_dim, (1, 1))
        self.tcn1 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=1)
        self.tcn2 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=2)
        self.gconv1 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.gconv2 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, (1, 1)),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, pred_len, (1, 1)),
        )

    def _gwn_block(self, h, gconv):
        xp = h.permute(0, 3, 2, 1)  # [B, T, E, C]
        h_fwd = _sparse_apply(self.A_fwd, xp)
        h_bwd = _sparse_apply(self.A_bwd, xp)
        phi1 = F.softmax(F.relu(self.E1), dim=-1)
        phi2 = F.softmax(F.relu(self.E2), dim=-1)
        h_adp = _dense_apply(phi1, _dense_apply(phi2.t(), xp))
        out = gconv(torch.cat([xp, h_fwd, h_bwd, h_adp], dim=-1))
        return out.permute(0, 3, 2, 1)

    def forward(self, x):
        h = F.relu(self.in_proj(x))
        r1 = self.tcn1(h)
        h = F.relu(r1 + self._gwn_block(r1, self.gconv1))
        h = self.norm1(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        r2 = self.tcn2(h)
        h = F.relu(r2 + self._gwn_block(r2, self.gconv2))
        h = self.norm2(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        return self.head(h[:, :, :, -1:]).squeeze(-1)


class EdgeCWNBaseline(nn.Module):
    """PyTorch CW Network (Bodnar et al. 2021): L1_down + L1_up cellular diffusion + TCN (no Hodge projectors)."""

    def __init__(self, in_dim, hidden_dim, seq_len, pred_len, L1_down_sp, L1_up_sp, K_hops=2):
        super().__init__()
        self.pred_len = pred_len
        self.K_hops = K_hops
        self.register_buffer("L1_down", L1_down_sp)
        self.register_buffer("L1_up", L1_up_sp)
        self.in_proj = nn.Conv2d(in_dim, hidden_dim, (1, 1))
        self.tcn1 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=1)
        self.tcn2 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=2)
        self.w1_dn = nn.Parameter(torch.randn(K_hops + 1, hidden_dim, hidden_dim) * 0.1)
        self.w1_up = nn.Parameter(torch.randn(K_hops + 1, hidden_dim, hidden_dim) * 0.1)
        self.w2_dn = nn.Parameter(torch.randn(K_hops + 1, hidden_dim, hidden_dim) * 0.1)
        self.w2_up = nn.Parameter(torch.randn(K_hops + 1, hidden_dim, hidden_dim) * 0.1)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, (1, 1)),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, pred_len, (1, 1)),
        )

    def _cwn_layer(self, h, w_dn, w_up):
        xp = h.permute(0, 3, 2, 1)
        out = torch.zeros_like(xp)
        cur_dn, cur_up = xp, xp
        for k in range(self.K_hops + 1):
            out = out + torch.matmul(cur_dn, w_dn[k]) + torch.matmul(cur_up, w_up[k])
            if k < self.K_hops:
                cur_dn = _sparse_apply(self.L1_down, cur_dn)
                cur_up = _sparse_apply(self.L1_up, cur_up)
        return out.permute(0, 3, 2, 1)

    def forward(self, x):
        h = F.relu(self.in_proj(x))
        r1 = self.tcn1(h)
        h = F.relu(r1 + self._cwn_layer(r1, self.w1_dn, self.w1_up))
        h = self.norm1(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        r2 = self.tcn2(h)
        h = F.relu(r2 + self._cwn_layer(r2, self.w2_dn, self.w2_up))
        h = self.norm2(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        return self.head(h[:, :, :, -1:]).squeeze(-1)


# =============================================================================
# Training & Evaluation Loop
# =============================================================================

def train_neural_model(
    name,
    model,
    splits,
    P1_t=None,
    M_delta_t=None,
    alpha_coarse=0.0,
    gamma_delta=0.0,
    epochs=45,
    batch_size=32,
    lr=3e-3,
):
    t0 = time.time()
    X_tr, Y_tr = splits["X_tr"], splits["Y_tr"]
    X_va, Y_va = splits["X_va"], splits["Y_va"]
    X_te = splits["X_te"]
    mu, sigma = splits["mu"], splits["sigma"]

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_mae = float("inf")
    best_state = None
    n_tr = len(X_tr)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb_raw = X_tr[idx], Y_tr[idx]
            opt.zero_grad()
            pred_norm = model(xb)
            pred_raw = pred_norm * sigma[None, None, :] + mu[None, None, :]
            loss = F.l1_loss(pred_raw, yb_raw)
            if alpha_coarse > 0.0 and P1_t is not None:
                c_pred = torch.einsum("ze, bhe -> bhz", P1_t, pred_raw)
                c_true = torch.einsum("ze, bhe -> bhz", P1_t, yb_raw)
                loss = loss + alpha_coarse * F.l1_loss(c_pred, c_true)
            if gamma_delta > 0.0 and M_delta_t is not None:
                fluct = torch.einsum("ce, bhe -> bhc", M_delta_t, pred_raw)
                delta_val = torch.mean(torch.sum(fluct ** 2, dim=-1))
                loss = loss + gamma_delta * delta_val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_norm = model(X_va)
            va_raw = va_norm * sigma[None, None, :] + mu[None, None, :]
            val_mae = float(F.l1_loss(va_raw, Y_va).item())
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_norm = model(X_te)
        te_raw = (te_norm * sigma[None, None, :] + mu[None, None, :]).numpy()

    dt = time.time() - t0
    print(f"   [{name}] best val MAE={best_val_mae:.4f} | train+eval={dt:.1f}s", flush=True)
    return te_raw


def compute_metrics(pred, y_true, d1_sp, P1_mat, M_delta):
    err = pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / (np.abs(y_true) + 1.0)) * 100.0)
    B, H, E = err.shape
    err_flat = err.reshape(B * H, E)
    div = d1_sp @ err_flat.T
    div_arr = div.toarray() if sp.issparse(div) else div
    div_err = float(np.mean(np.linalg.norm(div_arr, axis=0)))
    coarse_mae = float(np.mean(np.abs(err_flat @ P1_mat.T)))
    pred_flat = pred.reshape(B * H, E)
    pred_delta = float(np.mean(np.sum((pred_flat @ M_delta.T) ** 2, axis=1)))
    return mae, rmse, mape, div_err, coarse_mae, pred_delta


def run_frontier3_real_benchmark():
    set_seed(42)
    print("=" * 78, flush=True)
    print(">>> FRONTIER 3: GENUINE PYTORCH GNN BENCHMARK & ABLATION (REAL PORTO DATA)", flush=True)
    print("=" * 78, flush=True)

    K = build_porto_complex()
    print(f"Porto complex: |V|={K.V}, |E|={K.E}, |F|={K.F}", flush=True)

    F_cont = np.load(os.path.join(ROOT_DIR, "data/processed/porto_real_continuous_flows.npy")).astype(np.float32)
    S, H = 6, 3
    splits = make_spatiotemporal_dataset(F_cont, S=S, H=H)
    print(
        f"Chronological splits (S={S}, H={H}): "
        f"train={len(splits['X_tr'])}, val={len(splits['X_va'])}, test={len(splits['X_te'])}",
        flush=True,
    )

    # Zoning Q (m=50 Graph-Voronoi) for Galerkin P1 pooling & Delta certificate
    rng = np.random.default_rng(101)
    lab_50 = voronoi_zoning(K, 50, rng)
    Q = quotient(K, lab_50)

    print("Precomputing Hodge operators & sparse Laplacians...", flush=True)
    ops = precompute_hodge_operators(K, Q=Q)
    P1_mat = ops["P1_mat"]
    M_delta = ops["M_delta"]
    P1_t = torch.from_numpy(P1_mat).float()
    M_delta_t = torch.from_numpy(M_delta).float()

    d1_sp = K.d1.tocsr().astype(np.float32)
    L1_dn = (d1_sp.T @ d1_sp).tocsr()
    # Standard edge line-graph adjacency (off-diagonal of |L1_down|)
    A_edge = L1_dn.copy()
    A_edge.setdiag(0.0)
    A_edge.data = np.abs(A_edge.data)
    A_edge = (A_edge + sp.eye(K.E, format="csr")).tocsr()
    deg_e = np.maximum(np.asarray(A_edge.sum(axis=1)).ravel(), 1.0)
    A_rw_sp = scipy_to_torch_sparse(sp.diags(1.0 / deg_e) @ A_edge)
    A_bwd_sp = scipy_to_torch_sparse((sp.diags(1.0 / deg_e) @ A_edge).T)

    hidden = 16
    models_preds = {}

    # 1. Historical Average
    models_preds["HA"] = predict_ha_tod(splits["F_tr_raw"], splits["H_te"])

    # 2. GCN
    set_seed(42)
    m_gcn = EdgeGCNBaseline(3, hidden, S, H, A_rw_sp, K_hops=2)
    models_preds["GCN"] = train_neural_model("GCN", m_gcn, splits, epochs=45, lr=3e-3)

    # 3. DCRNN
    set_seed(42)
    m_dcrnn = EdgeDCRNNBaseline(3, hidden, S, H, A_rw_sp, A_bwd_sp)
    models_preds["DCRNN"] = train_neural_model("DCRNN", m_dcrnn, splits, epochs=45, lr=3e-3)

    # 4. Graph WaveNet
    set_seed(42)
    m_gwn = EdgeGraphWaveNetBaseline(3, hidden, S, H, A_rw_sp, A_bwd_sp, embed_dim=16)
    models_preds["GraphWN"] = train_neural_model("GraphWN", m_gwn, splits, epochs=45, lr=3e-3)

    # 5. CWN (Bodnar et al. 2021)
    set_seed(42)
    m_cwn = EdgeCWNBaseline(3, hidden, S, H, ops["L1_down_sp"], ops["L1_up_sp"], K_hops=2)
    models_preds["CWN"] = train_neural_model("CWN", m_cwn, splits, epochs=45, lr=3e-3)

    # 6. HC-STN Ablation (without coarse OD / Delta regularization)
    set_seed(42)
    m_hc_nodelta = HodgeCellularSTN(
        3, hidden, 1, S, H,
        ops["L1_down_sp"], ops["L1_up_sp"], ops["Pi_g"], ops["Pi_c"], ops["H_harm"],
        P1_mat=P1_mat, M_delta=M_delta, K_hops=2, embed_dim=16,
    )
    models_preds["HC-STN (w/o Delta)"] = train_neural_model(
        "HC-STN (w/o Delta)", m_hc_nodelta, splits, epochs=45, lr=3e-3
    )

    # 7. HC-STN (Ours) with multi-scale Galerkin & Delta certificate loss
    set_seed(42)
    m_hc = HodgeCellularSTN(
        3, hidden, 1, S, H,
        ops["L1_down_sp"], ops["L1_up_sp"], ops["Pi_g"], ops["Pi_c"], ops["H_harm"],
        P1_mat=P1_mat, M_delta=M_delta, K_hops=2, embed_dim=16,
    )
    models_preds["HC-STN (Ours)"] = train_neural_model(
        "HC-STN (Ours)", m_hc, splits,
        P1_t=P1_t, M_delta_t=M_delta_t,
        alpha_coarse=0.5, gamma_delta=1e-5,
        epochs=45, lr=3e-3,
    )

    y_true = splits["Y_te"]
    print("\n" + "=" * 96, flush=True)
    print(f"{'Model':<22} | {'MAE':>7} | {'RMSE':>7} | {'MAPE%':>7} | {'DivErr':>9} | {'CoarseMAE':>9} | {'PredDelta':>10}", flush=True)
    print("=" * 96, flush=True)

    results = []
    for name, pred in models_preds.items():
        mae, rmse, mape, div_err, coarse_mae, pred_delta = compute_metrics(
            pred, y_true, d1_sp, P1_mat, M_delta
        )
        print(
            f"{name:<22} | {mae:>7.4f} | {rmse:>7.4f} | {mape:>7.2f} | {div_err:>9.3f} | {coarse_mae:>9.4f} | {pred_delta:>10.1f}",
            flush=True,
        )
        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "Kirchhoff_Violation": div_err,
            "Coarse_OD_MAE": coarse_mae,
            "Pred_Delta": pred_delta,
        })
    print("=" * 96, flush=True)

    df = pd.DataFrame(results)
    csv_path = os.path.join(RESULTS_DIR, "frontier3_gnn_benchmark.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}", flush=True)
    return df


if __name__ == "__main__":
    run_frontier3_real_benchmark()
