"""Experiment B: sparse Hodge solve time vs size.  Experiment D: Galerkin hierarchy."""
import numpy as np, time, json, csv
import scipy.sparse as sp, scipy.sparse.linalg as spl
from hodge_zoning import *

def sparse_hodge(K, f):
    t0 = time.time()
    d = K.d1 @ f
    L0 = (K.d1 @ K.d1.T).tocsc()
    keep = np.arange(K.V - 1)                      # pin last vertex (graph connected)
    lu = spl.splu(L0[keep][:, keep].tocsc())
    phi = np.zeros(K.V); phi[:-1] = lu.solve(d[:-1])
    grad = K.d1.T @ phi
    t1 = time.time()
    D2 = (K.d2.T @ K.d2).tocsc()
    lu2 = spl.splu(D2)
    psi = lu2.solve(K.d2.T @ f)
    curl = K.d2 @ psi
    t2 = time.time()
    harm = f - grad - curl
    res = dict(t_grad=t1 - t0, t_curl=t2 - t1, t_total=t2 - t0,
               orth=abs(grad @ curl) / np.linalg.norm(f) ** 2,
               div_harm=np.abs(K.d1 @ harm).max(), curl_harm=np.abs(K.d2.T @ harm).max())
    return res

rng = np.random.default_rng(7)
rows = []
for L in [32, 64, 128, 256, 384, 512]:
    t = time.time()
    r = L // 8
    holes = [(r, r + 2, 2 * r, 3 * r), (4 * r, 5 * r, r, r + 2), (5 * r, 6 * r, 5 * r, 6 * r)]
    K = build_complex(L, holes)
    tb = time.time() - t
    f = rng.normal(size=K.E)
    # warm start run to avoid import/one-time overheads, then best of 2
    best = None
    for _ in range(2):
        res = sparse_hodge(K, f)
        if best is None or res["t_total"] < best["t_total"]:
            best = res
    best.update(L=L, V=K.V, E=K.E, F=K.F, t_build=tb)
    rows.append(best)
    print(L, K.V, K.E, {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()}, flush=True)

V = np.array([r["V"] for r in rows], float); T = np.array([r["t_total"] for r in rows])
slope = np.polyfit(np.log(V[2:]), np.log(T[2:]), 1)[0]
print("fitted exponent (last 4 sizes):", slope)
with open("../results/scaling.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
json.dump(dict(slope=float(slope)), open("../results/scaling_meta.json", "w"))

# ---------------- Experiment D: Galerkin hierarchy ----------------
L = 256
holes = [(40, 46, 60, 80), (150, 160, 30, 40), (120, 130, 180, 200), (200, 205, 100, 130)]
K = build_complex(L, holes)
L0 = (K.d1 @ K.d1.T).tocsr()
levels = []
labs = []
prev_lab = None
rng = np.random.default_rng(3)
t_direct_total = 0.0; t_gal_total = 0.0
Lk = L0
Pi_prev = None
out = []
for s in [2, 4, 8, 16, 32]:
    t = time.time()
    lab = relabel(tile_zoning(K, s, np.random.default_rng(0))) if False else None
    # deterministic aligned tiles (zero offset), split into connected components
    rc = K.coords
    tile = (rc[:, 0] // s) * (L // s + 2) + (rc[:, 1] // s)
    lab = relabel(components(K, tile))
    m = lab.max() + 1
    # direct: quotient of the fine complex
    t = time.time()
    Q = quotient(K, lab)
    L_direct = (Q.d1 @ Q.d1.T).tocsr()
    t_direct = time.time() - t
    # Galerkin: L_k+1 = Pi L_k Pi^T where Pi maps level-k zones to level-(k+1) zones
    t = time.time()
    if Pi_prev is None:
        Pi = Q.P0
    else:
        # level-k zone -> level-(k+1) zone: take any member vertex
        up = np.zeros(prev_m, int)
        up[prev_lab] = lab
        Pi = sp.coo_matrix((np.ones(prev_m), (up, np.arange(prev_m))), shape=(m, prev_m)).tocsr()
    L_gal = (Pi @ Lk @ Pi.T).tocsr()
    t_gal = time.time() - t
    diff = abs(L_gal - L_direct).max()
    out.append(dict(tile=s, zones=int(m), cross_edges=int(Q.EZ), nnz_L=int(L_gal.nnz), t_direct=t_direct, t_galerkin=t_gal, max_abs_diff=float(diff)))
    print(out[-1], flush=True)
    Lk, prev_lab, prev_m, Pi_prev = L_gal, lab, m, Pi
with open("../results/hierarchy.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
json.dump(dict(V=K.V, E=K.E, F=K.F), open("../results/hierarchy_meta.json", "w"))
