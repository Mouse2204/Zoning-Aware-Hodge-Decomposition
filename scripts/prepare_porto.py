"""
scripts/prepare_porto.py - Real-World Experiment on Porto Taxi Trajectories & Road Complex.
Extracts the planar cell complex from OpenStreetMap and map-matches empirical taxi trips.
"""
import sys
import os
import json
import time
import csv
import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pyproj
import scipy.sparse as sp
import osmnx as ox
import pandas as pd
from scipy.spatial import KDTree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.complex import Complex, betti1
from src.barriers import build_osm_cw_complex
from src.quotient import quotient, quotient_b1_split, voronoi_zoning, relabel, zones_contractible, verify_zones_homology
from src.hodge import hodge
from src.certificates import compute_certificates


def build_porto_complex(
    graph_path="data/processed/porto_graph.graphml",
    min_area_m2=10000.0,
    min_overlap=0.30,
):
    """
    Constructs the 2D regular CW complex for Central Porto using EPSG:3763 metric
    projection, ground-level polygonization, annular/OSM barrier exclusion, and
    grade-separated 1-cell attachment.
    """
    gpath = graph_path if os.path.isabs(graph_path) else os.path.join(ROOT_DIR, graph_path)
    bpath = os.path.join(ROOT_DIR, "data/processed/porto_barriers.geojson")
    print(f"Building Porto CW complex (EPSG:3763) from {gpath}...", flush=True)
    K = build_osm_cw_complex(
        gpath,
        bpath,
        target_epsg="EPSG:3763",
        min_area_m2=min_area_m2,
        min_overlap=min_overlap,
    )
    bs = K.barrier_summary
    print(
        f"Porto complex: |V|={K.V}, |E|={K.E} (ground={K.E_ground}, grade={K.E_grade}), "
        f"F_cand={K.F_cand} -> kept={K.F} (excluded={bs['F_excluded']} barriers, {bs['F_annular_excluded']} annular) | "
        f"beta_1={K.b1} (bar={K.b1_bar} + grade={K.b1_grade})",
        flush=True,
    )
    return K


def extract_empirical_flow(K, csv_path="data/raw/train.csv", max_trips=20000, snap_radius_m=500.0):
    """
    Extracts empirical displacement link-flow vector f in R^E from Porto taxi GPS fixes
    projected into EPSG:3763 (meters) and snapped to nearest edge midpoint within snap_radius_m.
    Directly reads and verifies MISSING_DATA flags.
    """
    print(f"Extracting empirical flows in EPSG:3763 from {csv_path} (sampling {max_trips} trips, r={snap_radius_m:.0f}m)...", flush=True)
    t0 = time.time()
    df = pd.read_csv(csv_path, nrows=max_trips * 2, usecols=["MISSING_DATA", "POLYLINE"])

    f = np.zeros(K.E, dtype=float)
    rows_scanned = 0
    missing_true = 0
    matched_trips = 0

    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True)
    tree = KDTree(K.edge_midpoints_metric)

    for miss_flag, poly_str in zip(df["MISSING_DATA"], df["POLYLINE"]):
        rows_scanned += 1
        if bool(miss_flag):
            missing_true += 1
            continue
        if not poly_str or poly_str == '[]':
            continue
        try:
            pts = json.loads(poly_str)
        except Exception:
            continue
        if len(pts) < 2:
            continue

        pts_arr = np.asarray(pts, dtype=float)  # lon, lat (EPSG:4326)
        px_m, py_m = transformer.transform(pts_arr[:, 0], pts_arr[:, 1])
        pts_xy = np.column_stack([px_m, py_m])

        dists_m, indices = tree.query(pts_xy)
        valid_mask = dists_m <= snap_radius_m
        valid_indices = indices[valid_mask]
        valid_xy = pts_xy[valid_mask]

        if len(valid_indices) >= 2:
            for i in range(len(valid_indices) - 1):
                e1 = int(valid_indices[i])
                seg_dir = valid_xy[i + 1] - valid_xy[i]
                dot = float(np.dot(seg_dir, K.edge_unit_dirs_metric[e1]))
                if dot > 0.0:
                    sign = 1.0
                elif dot < 0.0:
                    sign = -1.0
                else:
                    sign = 0.0
                f[e1] += sign
            matched_trips += 1
            if matched_trips >= max_trips:
                break

    print(
        f"Matched {matched_trips} trips across {rows_scanned} scanned rows "
        f"(MISSING_DATA=True: {missing_true}) in {time.time()-t0:.2f}s",
        flush=True,
    )
    print(f"Empirical flow: non-zero edges = {(f != 0).sum()} / {K.E}, ||f||^2 = {f @ f:.2f}", flush=True)
    return f


def extract_empirical_temporal_flow_lisbon(
    K,
    csv_path="data/raw/train.csv",
    nrows=80000,
    snap_radius_m=500.0,
    out_npy="data/processed/porto_real_temporal_flows.npy",
    out_json="results/porto_temporal_diagnostics.json",
):
    """
    Extracts the 24-hour diurnal link-flow matrix F in R^{E x 24} from the first
    `nrows` raw Porto taxi trajectories, projecting into EPSG:3763 meters and binning
    each consecutive 15-s step by local wall-clock hour in Europe/Lisbon (WEST UTC+1).
    Directly reads and verifies MISSING_DATA flags.
    """
    print(f"Extracting 24h Europe/Lisbon temporal flows (EPSG:3763) from first {nrows} raw rows of {csv_path}...", flush=True)
    t0 = time.time()
    tz_lisbon = ZoneInfo("Europe/Lisbon")
    df = pd.read_csv(csv_path, nrows=nrows, usecols=["MISSING_DATA", "TIMESTAMP", "POLYLINE"])

    F_temp = np.zeros((K.E, 24), dtype=float)
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True)
    tree = KDTree(K.edge_midpoints_metric)
    missing_true = 0
    empty_rows = 0
    single_fix_rows = 0
    valid_ge2_rows = 0
    matched_trips = 0
    consec_steps = 0
    ts_min = None
    ts_max = None

    for miss_flag, ts_val, poly_str in zip(df["MISSING_DATA"], df["TIMESTAMP"], df["POLYLINE"]):
        if bool(miss_flag):
            missing_true += 1
            continue
        if not poly_str or poly_str == "[]":
            empty_rows += 1
            continue
        try:
            pts = json.loads(poly_str)
        except Exception:
            empty_rows += 1
            continue
        if len(pts) < 2:
            single_fix_rows += 1
            continue
        valid_ge2_rows += 1

        pts_arr = np.asarray(pts, dtype=float)
        px_m, py_m = transformer.transform(pts_arr[:, 0], pts_arr[:, 1])
        pts_xy = np.column_stack([px_m, py_m])

        dists_m, indices = tree.query(pts_xy)
        valid_mask = dists_m <= snap_radius_m
        valid_orig = np.flatnonzero(valid_mask)
        if len(valid_orig) < 2:
            continue

        valid_indices = indices[valid_orig]
        valid_xy = pts_xy[valid_orig]
        ts_base = int(ts_val)
        ts_min = ts_base if ts_min is None else min(ts_min, ts_base)
        ts_max = ts_base if ts_max is None else max(ts_max, ts_base)

        for i in range(len(valid_indices) - 1):
            e1 = int(valid_indices[i])
            seg_dir = valid_xy[i + 1] - valid_xy[i]
            dot = float(np.dot(seg_dir, K.edge_unit_dirs_metric[e1]))
            if dot > 0.0:
                sign = 1.0
            elif dot < 0.0:
                sign = -1.0
            else:
                sign = 0.0
            step_ts = ts_base + 15 * int(valid_orig[i])
            hr = datetime.datetime.fromtimestamp(step_ts, tz=tz_lisbon).hour
            F_temp[e1, hr] += sign
            consec_steps += 1
        matched_trips += 1

    os.makedirs(os.path.dirname(os.path.join(ROOT_DIR, out_npy)), exist_ok=True)
    np.save(os.path.join(ROOT_DIR, out_npy), F_temp)

    dt_start = datetime.datetime.fromtimestamp(ts_min, tz=tz_lisbon).isoformat()
    dt_end = datetime.datetime.fromtimestamp(ts_max, tz=tz_lisbon).isoformat()
    diag = {
        "raw_rows_scanned": int(len(df)),
        "missing_data_true_count": int(missing_true),
        "empty_rows": int(empty_rows),
        "single_fix_rows": int(single_fix_rows),
        "valid_ge2_fix_rows": int(valid_ge2_rows),
        "matched_trips": int(matched_trips),
        "trip_retention_of_scanned_pct": round(100.0 * matched_trips / max(len(df), 1), 2),
        "trip_retention_of_valid_ge2_pct": round(100.0 * matched_trips / max(valid_ge2_rows, 1), 2),
        "consec_steps": int(consec_steps),
        "timezone": "Europe/Lisbon",
        "lisbon_start_iso": dt_start,
        "lisbon_end_iso": dt_end,
        "abs_flow_sum": float(np.abs(F_temp).sum()),
        "hourly_l2_min": float(np.min((F_temp ** 2).sum(axis=0))),
        "hourly_l2_max": float(np.max((F_temp ** 2).sum(axis=0))),
    }
    os.makedirs(os.path.dirname(os.path.join(ROOT_DIR, out_json)), exist_ok=True)
    with open(os.path.join(ROOT_DIR, out_json), "w", encoding="utf-8") as fp:
        json.dump(diag, fp, indent=2)

    print(
        f"Temporal extraction done in {time.time()-t0:.2f}s: "
        f"{matched_trips} matched trips, {consec_steps:,} steps, "
        f"Lisbon {dt_start[:10]} -> {dt_end[:10]}",
        flush=True,
    )
    return F_temp, diag


def run_porto_experiments():
    graph_path = os.path.join(ROOT_DIR, "data/processed/porto_graph.graphml")
    csv_path = os.path.join(ROOT_DIR, "data/raw/train.csv")
    
    if not os.path.exists(graph_path):
        print("Graph not found, fetching...", flush=True)
        w, s, e, n = -8.65, 41.13, -8.58, 41.17
        G = ox.graph_from_bbox(bbox=(w, s, e, n), network_type='drive')
        os.makedirs(os.path.dirname(graph_path), exist_ok=True)
        ox.save_graphml(G, graph_path)
        
    K = build_porto_complex(graph_path)
    b1 = int(K.b1)
    print(f"Porto road complex Betti number: beta_1 = {b1} (bar={K.b1_bar} + grade={K.b1_grade})", flush=True)
    
    f_real = extract_empirical_flow(K, csv_path, max_trips=20000)
    np.save(os.path.join(ROOT_DIR, "data/processed/porto_flow.npy"), f_real)
    extract_empirical_temporal_flow_lisbon(K, csv_path, nrows=80000)
    
    print("\nDecomposing empirical Porto flow via Hodge decomposition...", flush=True)
    g, c, h, phi = hodge(K.d1, K.d2, f_real)
    tot = float(f_real @ f_real)
    share_g = 100.0 * (g @ g) / tot
    share_c = 100.0 * (c @ c) / tot
    share_h = 100.0 * (h @ h) / tot
    coverage = 100.0 * int((f_real != 0).sum()) / K.E
    print(f"Total flow energy ||f||^2 = {tot:.2f}", flush=True)
    print(f"  Gradient share: {share_g:.1f}%", flush=True)
    print(f"  Curl share:     {share_c:.1f}%", flush=True)
    print(f"  Harmonic share: {share_h:.2f}% (traffic circulating around Douro river & holes)", flush=True)

    porto_summary = {
        "V": int(K.V),
        "E": int(K.E),
        "E_ground": int(K.E_ground),
        "E_grade": int(K.E_grade),
        "F": int(K.F),
        "beta_1": int(b1),
        "beta1_bar": int(K.b1_bar),
        "beta1_grade": int(K.b1_grade),
        "active_edges": int((f_real != 0).sum()),
        "coverage_pct": round(coverage, 1),
        "total_energy": float(tot),
        "gradient_share_pct": round(share_g, 1),
        "curl_share_pct": round(share_c, 1),
        "harmonic_share_pct": round(share_h, 2),
    }
    with open(os.path.join(ROOT_DIR, "results/porto_hodge_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(porto_summary, fp, indent=2)
    
    flow_dict = dict(f=f_real, g=g, c=c, h=h, phi=phi, z=f_real - g)
    
    # ---------------- Real Zonings ----------------
    print("\nRunning Zoning experiments on real Porto mobility flow...", flush=True)
    rng = np.random.default_rng(2026)
    
    results = []
    # Test Voronoi with different m
    for m in [10, 25, 50, 100]:
        for trial in range(5):
            lab = relabel(voronoi_zoning(K, m, rng))
            Q = quotient(K, lab)
            z_hom = verify_zones_homology(K, lab)
            assert z_hom["euler_homology_mismatch"] == 0
            is_contr = (z_hom["acyclic_contractible_zones"] == Q.m)
            n_bad = Q.m - z_hom["acyclic_contractible_zones"]
            b1_split = quotient_b1_split(K, Q)
            cert = compute_certificates(K, Q, flow_dict)
            
            row = {
                "type": "Voronoi", "m": Q.m, "trial": trial,
                "contractible": int(is_contr), "nbad": n_bad,
                "beta1Z": b1_split["beta1"], "beta1Z_bar": b1_split["beta1_bar"], "beta1Z_grade": b1_split["beta1_grade"],
                "Ecross": cert["Ecross"], "EZ": cert["EZ"], "Delta": cert["Delta"],
                "lower": cert["lower"], "leakE": cert["leakE"],
                "leak_over_Delta": cert["leakE"] / max(cert["Delta"], 1e-6),
                "ok_up": cert["checks"]["ok_up"],
                "ok_lo": cert["checks"]["ok_lo"],
                "ok_leak": cert["checks"]["ok_leak"],
                "ok_hdiff": cert["checks"]["ok_hdiff"]
            }
            results.append(row)
            print(f"  [Voronoi m={m}] EZ/Ecross={cert['EZ']/cert['Ecross']:.2f}, Contr={is_contr}, b1Z={b1_split['beta1']} ({b1_split['beta1_bar']}+{b1_split['beta1_grade']}), leak/Delta={row['leak_over_Delta']:.3f}, All OK={row['ok_leak'] and row['ok_up']}", flush=True)

    # Test Uber H3 Hexagonal Zonings
    import h3
    for res in [7, 8, 9]:
        h3_labels = []
        for lat, lon in K.coords:
            h3_labels.append(h3.latlng_to_cell(lat, lon, res))
        _, lab_h3 = np.unique(h3_labels, return_inverse=True)
        from src.complex import components
        lab_h3_conn = relabel(components(K, lab_h3))
        Q = quotient(K, lab_h3_conn)
        z_hom = verify_zones_homology(K, lab_h3_conn)
        assert z_hom["euler_homology_mismatch"] == 0
        is_contr = (z_hom["acyclic_contractible_zones"] == Q.m)
        n_bad = Q.m - z_hom["acyclic_contractible_zones"]
        b1_split = quotient_b1_split(K, Q)
        cert = compute_certificates(K, Q, flow_dict)
        row = {
            "type": f"H3-res{res}", "m": Q.m, "trial": 0,
            "contractible": int(is_contr), "nbad": n_bad,
            "beta1Z": b1_split["beta1"], "beta1Z_bar": b1_split["beta1_bar"], "beta1Z_grade": b1_split["beta1_grade"],
            "Ecross": cert["Ecross"], "EZ": cert["EZ"], "Delta": cert["Delta"],
            "lower": cert["lower"], "leakE": cert["leakE"],
            "leak_over_Delta": cert["leakE"] / max(cert["Delta"], 1e-6),
            "ok_up": cert["checks"]["ok_up"],
            "ok_lo": cert["checks"]["ok_lo"],
            "ok_leak": cert["checks"]["ok_leak"],
            "ok_hdiff": cert["checks"]["ok_hdiff"]
        }
        results.append(row)
        print(f"  [Uber H3 res={res}, m={Q.m}] EZ/Ecross={cert['EZ']/cert['Ecross']:.2f}, Contr={is_contr}, b1Z={b1_split['beta1']} ({b1_split['beta1_bar']}+{b1_split['beta1_grade']}), leak/Delta={row['leak_over_Delta']:.3f}, All OK={row['ok_leak'] and row['ok_up']}", flush=True)

    out_csv = os.path.join(ROOT_DIR, "results/porto_real_results.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
        
    print(f"\nSaved real-world Porto experimental validation to {out_csv}!", flush=True)


if __name__ == "__main__":
    run_porto_experiments()
