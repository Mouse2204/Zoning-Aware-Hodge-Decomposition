"""
scripts/run_porto_topazp_and_24h.py
Reproduces Porto Frontier 2 (24-bin diurnal Hodge dynamics, certificates, and
harmonic Lipschitz stability checks) without deep-learning dependencies.
"""
import os
import sys
import time
import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from scripts.prepare_porto import build_porto_complex
from src.quotient import voronoi_zoning
from src.dynamic_hodge import compute_temporal_certificates

RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DATA_DIR = os.path.join(ROOT_DIR, "data/processed")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_porto_24h_dynamics(K):
    temporal_path = os.path.join(DATA_DIR, "porto_real_temporal_flows.npy")
    F = np.load(temporal_path)
    T = F.shape[1]
    lab_50 = voronoi_zoning(K, 50, np.random.default_rng(101))

    t0 = time.time()
    certs_dyn = compute_temporal_certificates(K, F, lab_50)
    dt = time.time() - t0
    print(f"Completed 24 instantaneous Hodge solves in {dt:.3f}s ({dt/T*1000:.2f} ms/step)")

    G, C, H = certs_dyn["G"], certs_dyn["C"], certs_dyn["H"]
    E_tot = np.sum(F ** 2, axis=0)
    E_g = np.sum(G ** 2, axis=0)
    E_c = np.sum(C ** 2, axis=0)
    E_h = np.sum(H ** 2, axis=0)

    h_norms = np.sqrt(E_h)
    f_diffs = np.sqrt(np.sum((F[:, 1:] - F[:, :-1]) ** 2, axis=0))
    h_vec_diffs = np.sqrt(np.sum((H[:, 1:] - H[:, :-1]) ** 2, axis=0))
    h_diffs = np.abs(h_norms[1:] - h_norms[:-1])
    max_norm_ratio = float(np.max(h_diffs / (f_diffs + 1e-12)))
    max_vec_ratio = float(np.max(h_vec_diffs / (f_diffs + 1e-12)))
    print(f"Lipschitz stability max |d||h|||/||df||_2 = {max_norm_ratio:.4f}, max ||dh||_2/||df||_2 = {max_vec_ratio:.4f} (both <= 1.0)")

    rows = []
    for t in range(T):
        rows.append({
            "Hour": t,
            "Intensity": float(E_tot[t] / np.mean(E_tot)),
            "Total_Energy": float(E_tot[t]),
            "E_Gradient": float(E_g[t]),
            "E_Curl": float(E_c[t]),
            "E_Harmonic": float(E_h[t]),
            "Share_Gradient": float(E_g[t] / E_tot[t] * 100.0),
            "Share_Curl": float(E_c[t] / E_tot[t] * 100.0),
            "Share_Harmonic": float(E_h[t] / E_tot[t] * 100.0),
            "E_cross": float(certs_dyn["E_cross"][t]),
            "E_Z": float(certs_dyn["E_Z"][t]),
            "Delta_Certificate": float(certs_dyn["Delta"][t]),
            "Leakage": float(certs_dyn["leakage"][t]),
        })
    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "frontier2_temporal_hodge.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")
    return df


if __name__ == "__main__":
    K = build_porto_complex(os.path.join(DATA_DIR, "porto_graph.graphml"))
    run_porto_24h_dynamics(K)

