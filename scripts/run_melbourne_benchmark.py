"""
scripts/run_melbourne_benchmark.py - Cross-City Validation on Expanded Melbourne Road Complex
Evaluates Theorems 1-3, Graph-Voronoi, Uber H3, and TopAZP on the real Melbourne OSM network
(|V|=5,444, |E|=8,492, |F|=2,993, beta_1=56) with 20,000 OD-routed urban trips.
"""
import os
import sys
import json
import numpy as np
import scipy.sparse as sp
import pandas as pd
import h3

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.prepare_melbourne_expanded import (
    download_or_load_melbourne_expanded,
    build_expanded_complex,
    fast_sparse_hodge,
)
from src.complex import components, betti1
from src.quotient import quotient, voronoi_zoning, relabel, zones_contractible
from src.certificates import compute_certificates
from src.topazp import TopAZPOptimizer

PROCESSED_DIR = os.path.join(ROOT_DIR, "data/processed")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_melbourne_benchmark():
    print("=" * 70, flush=True)
    print(">>> CROSS-CITY VALIDATION: EXPANDED MELBOURNE ROAD COMPLEX", flush=True)
    print("=" * 70, flush=True)

    G = download_or_load_melbourne_expanded()
    K = build_expanded_complex(G)
    f = np.load(os.path.join(PROCESSED_DIR, "melbourne_expanded_flow.npy"))

    g, c, h, phi, dt = fast_sparse_hodge(K, f)
    flow_dict = {"f": f, "g": g, "c": c, "h": h, "phi": phi, "z": f - g}
    b1_true = int(K.b1)
    print(f"Fine Hodge solve in {dt:.2f}s | beta_1 = {b1_true}", flush=True)

    records = []

    # 1. Graph-Voronoi across m in {25, 50, 100} (3 seeds)
    rng = np.random.default_rng(2026)
    for m in [25, 50, 100]:
        for trial in range(3):
            lab = relabel(voronoi_zoning(K, m, rng))
            Q = quotient(K, lab)
            is_contr, n_bad = zones_contractible(K, lab)
            b1Z = betti1(Q.d1, Q.d2)
            cert = compute_certificates(K, Q, flow_dict)
            records.append({
                "Method": "Graph-Voronoi",
                "Scale_m": m,
                "Actual_m": Q.m,
                "Trial": trial,
                "Contractible": bool(is_contr),
                "Bad_Zones": int(n_bad),
                "Contractibility_Rate": (Q.m - n_bad) / Q.m * 100.0,
                "Beta1_Kept": int(b1Z),
                "Beta1_Retention": b1Z / float(b1_true) * 100.0,
                "EZ_over_Ex": cert["EZ"] / max(cert["Ecross"], 1e-12),
                "Delta": cert["Delta"],
                "Leakage": cert["leakE"],
                "Leak_over_Delta": cert["leakE"] / max(cert["Delta"], 1e-12),
                "ok_up": bool(cert["checks"]["ok_up"]),
                "ok_lo": bool(cert["checks"]["ok_lo"]),
                "ok_leak": bool(cert["checks"]["ok_leak"]),
                "ok_hdiff": bool(cert["checks"]["ok_hdiff"]),
            })
            print(
                f"  [Voronoi m={m}, t={trial}] beta1={b1Z}/{b1_true}, "
                f"contr={(Q.m - n_bad)/Q.m*100:.1f}%, EZ/Ex={cert['EZ']/cert['Ecross']:.2f}, "
                f"leak/Delta={cert['leakE']/cert['Delta']:.3f}",
                flush=True,
            )

    # 2. Uber H3 res 7 and res 8
    for res in [7, 8]:
        h3_labels = [h3.latlng_to_cell(lat, lon, res) for lat, lon in K.coords]
        _, lab_h3 = np.unique(h3_labels, return_inverse=True)
        lab_h3_conn = relabel(components(K, lab_h3))
        Q = quotient(K, lab_h3_conn)
        is_contr, n_bad = zones_contractible(K, lab_h3_conn)
        b1Z = betti1(Q.d1, Q.d2)
        cert = compute_certificates(K, Q, flow_dict)
        records.append({
            "Method": f"Uber-H3 (res {res})",
            "Scale_m": Q.m,
            "Actual_m": Q.m,
            "Trial": 0,
            "Contractible": bool(is_contr),
            "Bad_Zones": int(n_bad),
            "Contractibility_Rate": (Q.m - n_bad) / Q.m * 100.0,
            "Beta1_Kept": int(b1Z),
            "Beta1_Retention": b1Z / float(b1_true) * 100.0,
            "EZ_over_Ex": cert["EZ"] / max(cert["Ecross"], 1e-12),
            "Delta": cert["Delta"],
            "Leakage": cert["leakE"],
            "Leak_over_Delta": cert["leakE"] / max(cert["Delta"], 1e-12),
            "ok_up": bool(cert["checks"]["ok_up"]),
            "ok_lo": bool(cert["checks"]["ok_lo"]),
            "ok_leak": bool(cert["checks"]["ok_leak"]),
            "ok_hdiff": bool(cert["checks"]["ok_hdiff"]),
        })
        print(
            f"  [Uber-H3 res={res}, m={Q.m}] beta1={b1Z}/{b1_true}, "
            f"contr={(Q.m - n_bad)/Q.m*100:.1f}%, EZ/Ex={cert['EZ']/cert['Ecross']:.2f}, "
            f"leak/Delta={cert['leakE']/cert['Delta']:.3f}",
            flush=True,
        )

    # 3. TopAZP across m in {25, 50, 100} (3 trials each)
    opt = TopAZPOptimizer(K, f, m_target=50, lambda_bal=0.15, flow_dict=flow_dict)
    for m in [25, 50, 100]:
        opt.m_target = m
        for trial in range(3):
            np.random.seed(2000 + m + trial)
            init_lab = opt.initialize_seeds(rng=np.random.default_rng(2000 + m + trial))
            opt_lab = opt.optimize(init_lab, max_iter=120, temp_init=0.8, cooling=0.96, verbose=(trial == 0))
            Q = quotient(K, opt_lab)
            is_contr, n_bad = zones_contractible(K, opt_lab)
            b1Z = betti1(Q.d1, Q.d2)
            cert = compute_certificates(K, Q, flow_dict)
            records.append({
                "Method": "TopAZP (Ours)",
                "Scale_m": m,
                "Actual_m": Q.m,
                "Trial": trial,
                "Contractible": bool(is_contr),
                "Bad_Zones": int(n_bad),
                "Contractibility_Rate": (Q.m - n_bad) / Q.m * 100.0,
                "Beta1_Kept": int(b1Z),
                "Beta1_Retention": b1Z / float(b1_true) * 100.0,
                "EZ_over_Ex": cert["EZ"] / max(cert["Ecross"], 1e-12),
                "Delta": cert["Delta"],
                "Leakage": cert["leakE"],
                "Leak_over_Delta": cert["leakE"] / max(cert["Delta"], 1e-12),
                "ok_up": bool(cert["checks"]["ok_up"]),
                "ok_lo": bool(cert["checks"]["ok_lo"]),
                "ok_leak": bool(cert["checks"]["ok_leak"]),
                "ok_hdiff": bool(cert["checks"]["ok_hdiff"]),
            })
            print(
                f"  [TopAZP m={m}, t={trial}] beta1={b1Z}/{b1_true}, "
                f"contr={(Q.m - n_bad)/Q.m*100:.1f}%, EZ/Ex={cert['EZ']/cert['Ecross']:.2f}, "
                f"leak/Delta={cert['leakE']/cert['Delta']:.3f}",
                flush=True,
            )

    df = pd.DataFrame(records)
    out_csv = os.path.join(RESULTS_DIR, "melbourne_zoning_benchmark.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved Melbourne zoning benchmark to {out_csv}", flush=True)
    return df


if __name__ == "__main__":
    run_melbourne_benchmark()

