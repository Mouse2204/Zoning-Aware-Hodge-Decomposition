"""
src/hodge_cwn.py - Hodge-Cellular Spatiotemporal Graph Neural Network (HC-STN)
Implements:
1. Hodge-Projected Cellular Convolution (HPCC) separating edge channels into Gradient, Curl, Harmonic.
2. Stacked Dilated Causal Convolution (TCN from Graph WaveNet).
3. Self-Adaptive Edge Adjacency Matrix learned via edge embeddings.
4. Multiscale Galerkin Pooling preserving exact Kirchhoff divergence: d1_Z @ (P1 @ f_hat) == P0 @ (d1 @ f_hat).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp


class DilatedCausalConv(nn.Module):
    """
    Dilated causal 1D temporal convolution with gated activation unit (tanh x sigmoid).
    """
    def __init__(self, in_channels, out_channels, kernel_size=2, dilation=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad = (kernel_size - 1) * dilation
        
        self.conv_filter = nn.Conv2d(in_channels, out_channels, (1, kernel_size), dilation=(1, dilation))
        self.conv_gate = nn.Conv2d(in_channels, out_channels, (1, kernel_size), dilation=(1, dilation))

    def forward(self, x):
        # x shape: [B, C, N_edges, T]
        x_padded = F.pad(x, (self.pad, 0, 0, 0))
        filter_out = torch.tanh(self.conv_filter(x_padded))
        gate_out = torch.sigmoid(self.conv_gate(x_padded))
        return filter_out * gate_out


class HodgeProjectedCellularConv(nn.Module):
    """
    HPCC: Message passing across 1-cells (edges) using orthogonal Hodge projectors
    and lower/upper Hodge 1-Laplacian operators:
    - Lower operator L1_down = d1.T @ d1 (vertex coupling / gradient flow)
    - Upper operator L1_up = d2 @ d2.T (face/block coupling / vortex flow)
    - Harmonic projector Pi_h = I - Pi_g - Pi_c
    """
    def __init__(self, channels, L1_down, L1_up, Pi_g, Pi_c, Pi_h, K_hops=2, embed_dim=8):
        super().__init__()
        self.channels = channels
        self.K_hops = K_hops
        
        # Register fixed operators as buffers
        self.register_buffer("L1_down", torch.from_numpy(L1_down).float())
        self.register_buffer("L1_up", torch.from_numpy(L1_up).float())
        self.register_buffer("Pi_g", torch.from_numpy(Pi_g).float())
        self.register_buffer("Pi_c", torch.from_numpy(Pi_c).float())
        self.register_buffer("Pi_h", torch.from_numpy(Pi_h).float())
        
        num_edges = L1_down.shape[0]
        # Learnable adaptive edge embeddings
        self.E1 = nn.Parameter(torch.randn(num_edges, embed_dim) * 0.1)
        self.E2 = nn.Parameter(torch.randn(num_edges, embed_dim) * 0.1)
        
        # Filter transformation weights
        self.weight_grad = nn.Parameter(torch.randn(K_hops + 1, channels, channels) * 0.1)
        self.weight_curl = nn.Parameter(torch.randn(K_hops + 1, channels, channels) * 0.1)
        self.weight_harm = nn.Parameter(torch.randn(channels, channels) * 0.1)
        self.weight_adp = nn.Parameter(torch.randn(channels, channels) * 0.1)

    def forward(self, x):
        # x shape: [B, C, E, T]
        B, C, E, T = x.shape
        x_perm = x.permute(0, 3, 2, 1)  # [B, T, E, C]
        
        # 1. Gradient Channel (Lower Hodge diffusion)
        out_g = torch.zeros_like(x_perm)
        x_curr = x_perm
        for k in range(self.K_hops + 1):
            w = self.weight_grad[k]  # [C, C]
            diffused = torch.matmul(x_curr, w)  # [B, T, E, C]
            out_g = out_g + diffused
            if k < self.K_hops:
                # Multiply with L1_down: [E, E] @ [..., E, C] -> [..., E, C]
                x_curr = torch.einsum('ij, btjc -> btic', self.L1_down, x_curr)
        # Apply orthogonal gradient projection
        out_g = torch.einsum('ij, btjc -> btic', self.Pi_g, out_g)
        
        # 2. Curl Channel (Upper Hodge diffusion)
        out_c = torch.zeros_like(x_perm)
        x_curr = x_perm
        for k in range(self.K_hops + 1):
            w = self.weight_curl[k]
            diffused = torch.matmul(x_curr, w)
            out_c = out_c + diffused
            if k < self.K_hops:
                x_curr = torch.einsum('ij, btjc -> btic', self.L1_up, x_curr)
        # Apply orthogonal curl projection
        out_c = torch.einsum('ij, btjc -> btic', self.Pi_c, out_c)
        
        # 3. Harmonic Channel
        out_h = torch.matmul(x_perm, self.weight_harm)
        out_h = torch.einsum('ij, btjc -> btic', self.Pi_h, out_h)
        
        # 4. Adaptive Edge Adjacency
        A_adp = F.softmax(F.relu(torch.mm(self.E1, self.E2.t())), dim=-1)
        out_adp = torch.einsum('ij, btjc -> btic', A_adp, x_perm)
        out_adp = torch.matmul(out_adp, self.weight_adp)
        
        # Combine channels
        out = out_g + out_c + out_h + 0.1 * out_adp
        return out.permute(0, 3, 2, 1)  # [B, C, E, T]


class HodgeCellularSTN(nn.Module):
    """
    Complete Hodge-Cellular Spatiotemporal Network (HC-STN)
    for multi-step ahead flow prediction with multiscale Galerkin pooling.
    """
    def __init__(self, in_dim, hidden_dim, out_dim, seq_len, pred_len,
                 L1_down, L1_up, Pi_g, Pi_c, Pi_h, P1_mat=None, P0_mat=None, d1_mat=None):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        
        self.input_proj = nn.Conv2d(in_dim, hidden_dim, (1, 1))
        
        # Spatiotemporal blocks: TCN + HPCC
        self.tcn1 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=1)
        self.hpcc1 = HodgeProjectedCellularConv(hidden_dim, L1_down, L1_up, Pi_g, Pi_c, Pi_h, K_hops=2)
        
        self.tcn2 = DilatedCausalConv(hidden_dim, hidden_dim, kernel_size=2, dilation=2)
        self.hpcc2 = HodgeProjectedCellularConv(hidden_dim, L1_down, L1_up, Pi_g, Pi_c, Pi_h, K_hops=2)
        
        self.output_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, (1, 1)),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, pred_len * out_dim, (1, 1))
        )
        
        if P1_mat is not None:
            self.register_buffer("P1", torch.from_numpy(P1_mat).float())
        else:
            self.P1 = None

    def forward(self, x):
        # x shape: [B, C, E, T_in]
        h = self.input_proj(x)
        
        # Block 1
        h = self.tcn1(h)
        h = h + self.hpcc1(h)
        h = F.relu(h)
        
        # Block 2
        h = self.tcn2(h)
        h = h + self.hpcc2(h)
        h = F.relu(h)
        
        # Take last time step
        h_last = h[:, :, :, -1:]  # [B, C, E, 1]
        out = self.output_conv(h_last)  # [B, pred_len * out_dim, E, 1]
        
        B, _, E, _ = out.shape
        out = out.squeeze(-1).view(B, self.pred_len, E)  # [B, pred_len, E]
        return out

    def get_coarse_prediction(self, f_fine):
        """
        Applies Galerkin quotient pooling: f_coarse = P1 @ f_fine.
        """
        if self.P1 is None:
            raise ValueError("P1 matrix not initialized.")
        # f_fine: [B, pred_len, E]
        # P1: [EZ, E]
        return torch.einsum('ze, bte -> btz', self.P1, f_fine)
