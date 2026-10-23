"""
scripts/run_scaling.py - Solvers Scaling Benchmark & Multiscale Galerkin Hierarchy
"""
import sys
import os
import time
import json
import csv
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.complex import build_complex
from src.quotient import quotient, tile_zoning, components, relabel
from src.hodge import sparse_hodge


def run_sparse_scaling():
    print("--- Running Experiment B: Sparse Hodge Solvers Scaling ---")
    rng = np.random.default_rng(7)
    rows = []
    for L in [32, 64, 128, 256, 384, 512]:
        t = time.time()
        r = L // 8
        holes = [(r, r + 2, 2 * r, 3 * r), (4 * r, 5 * r, r, r + 2), (5 * r, 6 * r, 5 * r, 6 * r)]
        K = build_complex(L, holes)
        tb = time.time() - t
        f = rng.normal(size=K.E)
        best = None
        for _ in range(2):
            _, _, _, _, res = sparse_hodge(K, f)
            if best is None or res["t_total"] < best["t_total"]:
                best = res
        best.update(L=L, V=K.V, E=K.E, F=K.F, t_build=tb)
        rows.append(best)
        print(f"L={L}, |V|={K.V}, |E|={K.E}, t_total={best['t_total']:.4f}s", flush=True)

    V = np.array([r["V"] for r in rows], float)
    T = np.array([r["t_total"] for r in rows])
    slope = float(np.polyfit(np.log(V[2:]), np.log(T[2:]), 1)[0])
    print(f"Fitted exponent (last 4 sizes): {slope:.3f}")
    
    os.makedirs("results", exist_ok=True)
    with open("results/scaling.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(slope=slope), open("results/scaling_meta.json", "w"))


def run_galerkin_hierarchy():
    print("\n--- Running Experiment D: Multiscale Galerkin Hierarchy ---")
    L = 256
    holes = [(40, 46, 60, 80), (150, 160, 30, 40), (120, 130, 180, 200), (200, 205, 100, 130)]
    K = build_complex(L, holes)
    L0 = (K.d1 @ K.d1.T).tocsr()
    
    prev_lab = None
    prev_m = None
    Lk = L0
    Pi_prev = None
    out = []
    
    for s in [2, 4, 8, 16, 32]:
        rc = K.coords
        tile = (rc[:, 0] // s) * (L // s + 2) + (rc[:, 1] // s)
        lab = relabel(components(K, tile))
        m = lab.max() + 1
        
        # Direct quotient Laplacian
        t = time.time()
        Q = quotient(K, lab)
        L_direct = (Q.d1 @ Q.d1.T).tocsr()
        t_direct = time.time() - t
        
        # Galerkin sparse triple product: L_{k+1} = Pi L_k Pi^T
        t = time.time()
        if Pi_prev is None:
            Pi = Q.P0
        else:
            up = np.zeros(prev_m, int)
            up[prev_lab] = lab
            Pi = sp.coo_matrix((np.ones(prev_m), (up, np.arange(prev_m))), shape=(m, prev_m)).tocsr()
            
        L_gal = (Pi @ Lk @ Pi.T).tocsr()
        t_gal = time.time() - t
        diff = float(abs(L_gal - L_direct).max())
        
        rec = dict(
            tile=s, zones=int(m), cross_edges=int(Q.EZ),
            nnz_L=int(L_gal.nnz), t_direct=t_direct, t_galerkin=t_gal,
            max_abs_diff=diff
        )
        out.append(rec)
        print(rec, flush=True)
        Lk, prev_lab, prev_m, Pi_prev = L_gal, lab, m, Pi

    with open("results/hierarchy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    json.dump(dict(V=K.V, E=K.E, F=K.F), open("results/hierarchy_meta.json", "w"))


if __name__ == "__main__":
    run_sparse_scaling()
    run_galerkin_hierarchy()
