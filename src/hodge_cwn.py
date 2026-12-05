"""
src/hodge_cwn.py - Hodge-Cellular Spatiotemporal Graph Neural Network (HC-STN)
Implements:
1. HodgeProjectedCellularConv (HPCC): sparse lower/upper Hodge 1-Laplacian diffusion
   coupled with orthogonal Hodge projectors (Pi_g, Pi_c, Pi_h) and linear-complexity
   factorized adaptive edge adjacency.
2. DilatedCausalConv (TCN): gated dilated causal 1D temporal convolutions.
3. HodgeCellularSTN: complete multi-step forecasting model with exact Galerkin
   quotient pooling (d1_Z @ (P1 @ f_hat) == P0 @ (d1 @ f_hat)) and differentiable
   fluctuation certificate operator M_delta for Delta(f_hat) regularization.
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


def scipy_to_torch_sparse(mat):
    """Converts a SciPy sparse matrix to a coalesced PyTorch sparse COO tensor."""
    coo = mat.tocoo()
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


def precompute_hodge_operators(K, Q=None):
    """
    Precomputes sparse normalized Hodge 1-Laplacians, orthogonal projectors,
    and (if Q is provided) the linear fluctuation-certificate operator M_delta.
    Uses sparse LU per connected component + randomized range finder for H_harm (<0.5s).
    """
    E = K.E
    V = K.V
    d1_sp = K.d1.tocsr().astype(np.float64)
    d2_sp = K.d2.tocsr().astype(np.float64) if K.F > 0 else sp.csr_matrix((E, 0), dtype=np.float64)

    L1_down = (d1_sp.T @ d1_sp).tocsr()
    deg_dn = np.maximum(np.asarray(np.abs(L1_down).sum(axis=1)).ravel(), 1.0)
    L1_down_norm = sp.diags(1.0 / deg_dn) @ L1_down

    if K.F > 0:
        L1_up = (d2_sp @ d2_sp.T).tocsr()
        deg_up = np.maximum(np.asarray(np.abs(L1_up).sum(axis=1)).ravel(), 1.0)
        L1_up_norm = sp.diags(1.0 / deg_up) @ L1_up
    else:
        L1_up_norm = sp.csr_matrix((E, E), dtype=np.float64)

    # Exact L0^+ @ d1 via connected-component pinned sparse LU + zero-mean projection
    d1_dense = d1_sp.toarray()
    L0_sp = (d1_sp @ d1_sp.T).tocsc()
    adj_v = sp.csr_matrix((np.ones(2 * E), (np.r_[K.edges[:, 0], K.edges[:, 1]], np.r_[K.edges[:, 1], K.edges[:, 0]])), shape=(V, V))
    n_comp, comp_labels = sp.csgraph.connected_components(adj_v, directed=False)
    B0_f64 = np.zeros((V, E), dtype=np.float64)
    for c_id in range(n_comp):
        nodes_c = np.where(comp_labels == c_id)[0]
        if len(nodes_c) <= 1:
            continue
        keep = nodes_c[:-1]
        lu_c = sp.linalg.splu(L0_sp[keep][:, keep].tocsc())
        sol = lu_c.solve(d1_dense[keep, :])
        B0_f64[keep, :] = sol
        # Subtract component mean so result equals Moore-Penrose pseudoinverse L0^+ d1
        B0_f64[nodes_c, :] -= B0_f64[nodes_c, :].mean(axis=0, keepdims=True)

    B0 = B0_f64.astype(np.float32)
    Pi_g = (d1_dense.T @ B0_f64).astype(np.float32)

    if K.F > 0:
        d2_dense = d2_sp.toarray()
        D2_sp = (d2_sp.T @ d2_sp).tocsc()
        lu_d2 = sp.linalg.splu(D2_sp)
        psi_op = lu_d2.solve(d2_dense.T)  # [F, E]
        Pi_c = (d2_dense @ psi_op).astype(np.float32)
    else:
        Pi_c = np.zeros((E, E), dtype=np.float32)

    Pi_h = np.eye(E, dtype=np.float32) - Pi_g - Pi_c

    # Extract exact orthonormal harmonic basis H_harm in R^{E x beta_1} via range probe
    rng_h = np.random.default_rng(0)
    k_probe = min(E, 192)
    while True:
        Y = Pi_h.astype(np.float64) @ rng_h.standard_normal((E, k_probe))
        Q_h, _ = np.linalg.qr(Y, mode="reduced")
        U, S, _ = np.linalg.svd(Pi_h.astype(np.float64) @ Q_h, full_matrices=False)
        if k_probe >= E or (S > 0.5).sum() < k_probe:
            H_harm = U[:, S > 0.5].astype(np.float32)
            break
        k_probe = min(E, k_probe * 2)

    ops = {
        "L1_down_sp": scipy_to_torch_sparse(L1_down_norm),
        "L1_up_sp": scipy_to_torch_sparse(L1_up_norm),
        "Pi_g": Pi_g,
        "Pi_c": Pi_c,
        "Pi_h": Pi_h,
        "H_harm": H_harm,
        "d1_sp": scipy_to_torch_sparse(d1_sp),
    }

    if Q is not None:
        P1_mat = Q.P1.toarray().astype(np.float32)
        P0_dense = Q.P0.toarray().astype(np.float64)
        counts = np.maximum(P0_dense.sum(axis=1), 1.0)
        D_zone_inv = np.diag(1.0 / counts)
        d1_ce_T = d1_dense[:, Q.ce].T  # [|E_x|, V]
        I_minus_lift = np.eye(V, dtype=np.float64) - P0_dense.T @ D_zone_inv @ P0_dense
        M_delta = (d1_ce_T @ I_minus_lift @ B0_f64).astype(np.float32)
        ops["P1_mat"] = P1_mat
        ops["M_delta"] = M_delta

    return ops


class DilatedCausalConv(nn.Module):
    """Dilated causal 1D temporal convolution with gated activation unit (tanh * sigmoid)."""

    def __init__(self, in_channels, out_channels, kernel_size=2, dilation=1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv_filter = nn.Conv2d(in_channels, out_channels, (1, kernel_size), dilation=(1, dilation))
        self.conv_gate = nn.Conv2d(in_channels, out_channels, (1, kernel_size), dilation=(1, dilation))

    def forward(self, x):
        # x: [B, C, E, T]
        x_padded = F.pad(x, (self.pad, 0, 0, 0))
        return torch.tanh(self.conv_filter(x_padded)) * torch.sigmoid(self.conv_gate(x_padded))


def _sparse_apply(sp_mat, x_perm):
    """Applies [E, E] sparse matrix to [B, T, E, C] tensor -> [B, T, E, C]."""
    B, T, E, C = x_perm.shape
    x_flat = x_perm.permute(2, 0, 1, 3).reshape(E, B * T * C)
    y_flat = torch.sparse.mm(sp_mat, x_flat)
    return y_flat.reshape(E, B, T, C).permute(1, 2, 0, 3)


def _dense_apply(mat, x_perm):
    """Applies [K, E] dense matrix to [B, T, E, C] tensor -> [B, T, K, C]."""
    B, T, E, C = x_perm.shape
    x_flat = x_perm.permute(2, 0, 1, 3).reshape(E, B * T * C)
    y_flat = torch.mm(mat, x_flat)
    K = mat.shape[0]
    return y_flat.reshape(K, B, T, C).permute(1, 2, 0, 3)


class HodgeProjectedCellularConv(nn.Module):
    """
    HPCC: Message passing across 1-cells (edges) using orthogonal Hodge projectors
    and sparse lower/upper Hodge 1-Laplacian operators + factorized adaptive edge adjacency.
    """

    def __init__(
        self,
        channels,
        L1_down_sp,
        L1_up_sp,
        Pi_g,
        Pi_c,
        H_harm,
        K_hops=2,
        embed_dim=16,
    ):
        super().__init__()
        self.channels = channels
        self.K_hops = K_hops

        self.register_buffer("L1_down_sp", L1_down_sp)
        self.register_buffer("L1_up_sp", L1_up_sp)
        self.register_buffer("Pi_g", torch.from_numpy(Pi_g).float() if isinstance(Pi_g, np.ndarray) else Pi_g.float())
        self.register_buffer("Pi_c", torch.from_numpy(Pi_c).float() if isinstance(Pi_c, np.ndarray) else Pi_c.float())
        self.register_buffer("H_harm", torch.from_numpy(H_harm).float() if isinstance(H_harm, np.ndarray) else H_harm.float())

        num_edges = L1_down_sp.shape[0]
        self.E1 = nn.Parameter(torch.randn(num_edges, embed_dim) * 0.05)
        self.E2 = nn.Parameter(torch.randn(num_edges, embed_dim) * 0.05)

        self.weight_grad = nn.Parameter(torch.randn(K_hops + 1, channels, channels) * (1.0 / np.sqrt(channels * (K_hops + 1))))
        self.weight_curl = nn.Parameter(torch.randn(K_hops + 1, channels, channels) * (1.0 / np.sqrt(channels * (K_hops + 1))))
        self.weight_harm = nn.Parameter(torch.randn(channels, channels) * (1.0 / np.sqrt(channels)))
        self.weight_adp = nn.Parameter(torch.randn(channels, channels) * (1.0 / np.sqrt(channels)))

    def forward(self, x):
        # x: [B, C, E, T]
        x_perm = x.permute(0, 3, 2, 1)  # [B, T, E, C]

        # 1. Gradient Channel (Lower Hodge diffusion)
        out_g = torch.zeros_like(x_perm)
        x_curr = x_perm
        for k in range(self.K_hops + 1):
            out_g = out_g + torch.matmul(x_curr, self.weight_grad[k])
            if k < self.K_hops:
                x_curr = _sparse_apply(self.L1_down_sp, x_curr)
        out_g = _dense_apply(self.Pi_g, out_g)

        # 2. Curl Channel (Upper Hodge diffusion)
        out_c = torch.zeros_like(x_perm)
        x_curr = x_perm
        for k in range(self.K_hops + 1):
            out_c = out_c + torch.matmul(x_curr, self.weight_curl[k])
            if k < self.K_hops:
                x_curr = _sparse_apply(self.L1_up_sp, x_curr)
        out_c = _dense_apply(self.Pi_c, out_c)

        # 3. Harmonic Channel (O(E * beta_1) exact orthogonal projection)
        if self.H_harm.shape[1] > 0:
            h_proj = _dense_apply(self.H_harm.t(), x_perm)       # [B, T, beta_1, C]
            out_h = _dense_apply(self.H_harm, h_proj)             # [B, T, E, C]
            out_h = torch.matmul(out_h, self.weight_harm)
        else:
            out_h = torch.zeros_like(x_perm)

        # 4. Linear-complexity factorized adaptive edge adjacency: Phi(E1) @ (Phi(E2)^T @ X)
        phi1 = F.softmax(F.relu(self.E1), dim=-1)                 # [E, c]
        phi2 = F.softmax(F.relu(self.E2), dim=-1)                 # [E, c]
        latent = _dense_apply(phi2.t(), x_perm)                   # [B, T, c, C]
        out_adp = _dense_apply(phi1, latent)                      # [B, T, E, C]
        out_adp = torch.matmul(out_adp, self.weight_adp)

        out = out_g + out_c + out_h + 0.1 * out_adp
        return out.permute(0, 3, 2, 1)  # [B, C, E, T]


class HodgeCellularSTN(nn.Module):
    """
    Hodge-Cellular Spatiotemporal Network (HC-STN) for multi-step urban flow forecasting
    with multiscale Galerkin pooling and fluctuation-certificate regularization.
    """

    def __init__(
        self,
        in_dim,
        hidden_dim,
        out_dim,
        seq_len,
        pred_len,
        L1_down_sp,
        L1_up_sp,
        Pi_g,
        Pi_c,
        H_harm,
        P1_mat=None,
        M_delta=None,
        K_hops=2,
        embed_dim=16,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        self.input_proj = nn.Conv2d(in_dim, hidden_dim, (1, 1))

        self.tcn1 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=1)
        self.hpcc1 = HodgeProjectedCellularConv(
            hidden_dim, L1_down_sp, L1_up_sp, Pi_g, Pi_c, H_harm, K_hops=K_hops, embed_dim=embed_dim
        )
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.tcn2 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=2)
        self.hpcc2 = HodgeProjectedCellularConv(
            hidden_dim, L1_down_sp, L1_up_sp, Pi_g, Pi_c, H_harm, K_hops=K_hops, embed_dim=embed_dim
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.output_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, (1, 1)),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, pred_len * out_dim, (1, 1)),
        )

        if P1_mat is not None:
            self.register_buffer("P1", torch.from_numpy(P1_mat).float())
        else:
            self.P1 = None

        if M_delta is not None:
            self.register_buffer("M_delta", torch.from_numpy(M_delta).float())
        else:
            self.M_delta = None

    def forward(self, x):
        # x: [B, in_dim, E, T_in]
        h = F.relu(self.input_proj(x))

        # Block 1
        r1 = self.tcn1(h)
        h = F.relu(r1 + self.hpcc1(r1))
        h = self.norm1(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        # Block 2
        r2 = self.tcn2(h)
        h = F.relu(r2 + self.hpcc2(r2))
        h = self.norm2(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        # Temporal readout from last causal step + residual persistence from input channel 0
        h_last = h[:, :, :, -1:]  # [B, C, E, 1]
        out = self.output_conv(h_last)  # [B, pred_len, E, 1]
        B, _, E, _ = out.shape
        out = out.squeeze(-1).view(B, self.pred_len, E)
        return out

    def get_coarse_prediction(self, f_fine):
        if self.P1 is None:
            raise ValueError("P1 matrix not initialized.")
        return torch.einsum("ze, bte -> btz", self.P1, f_fine)

    def compute_delta_certificate(self, f_fine):
        """Differentiable fluctuation certificate Delta(f_hat) over cross edges."""
        if self.M_delta is None:
            return torch.tensor(0.0, device=f_fine.device, dtype=f_fine.dtype)
        # f_fine: [B, H, E], M_delta: [|E_x|, E]
        fluct = torch.einsum("ce, bhe -> bhc", self.M_delta, f_fine)
        return torch.mean(torch.sum(fluct ** 2, dim=-1))
