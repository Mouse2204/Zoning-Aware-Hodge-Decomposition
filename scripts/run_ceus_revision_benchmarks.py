"""
scripts/run_ceus_revision_benchmarks.py
Executes the Computers, Environment and Urban Systems reproducibility benchmark suite:
  1. Porto GPS displacement-estimator & 24-hour aggregation diagnostics from train.csv
     (including MISSING_DATA=True verification and separate scanned vs. matched-20,000 cohort metrics).
  2. 5-seed Porto regionalization benchmark comparing Graph-Voronoi, Classical AZP,
     H3-derived connectivity-adjusted grids (res 7, 8, 9), and TopAZP across m in {10, 25, 50, 100}.
  3. 5-seed Melbourne cross-city structural validation across m in {25, 50, 100}.
  4. Writes updated CSVs and summary mean +/- SD JSON (results/ceus_revision_stats.json).
"""
import os
import sys
import json
import time
import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import KDTree
import h3

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.prepare_porto import build_porto_complex
from scripts.prepare_melbourne_expanded import (
    download_or_load_melbourne_expanded,
    build_expanded_complex,
    fast_sparse_hodge,
)
from src.complex import components, betti1
from src.quotient import quotient, quotient_b1_split, voronoi_zoning, relabel, zones_contractible, verify_zones_homology
from src.hodge import hodge
from src.certificates import compute_certificates
from src.topazp import TopAZPOptimizer, ClassicalAZPOptimizer

DATA_DIR = os.path.join(ROOT_DIR, "data/processed")
RAW_CSV = os.path.join(ROOT_DIR, "data/raw/train.csv")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def compute_porto_gps_diagnostics(K, csv_path=RAW_CSV, max_trips=20000):
    """
    Reproduces the KD-tree midpoint snapping pass from scripts/prepare_porto.py
    and records exact empirical diagnostics on ping snapping distances, match rates,
    15-second consecutive segment adjacency, and UTC/WET timestamp coverage.
    """
    print("\n" + "=" * 70, flush=True)
    print(">>> 1. PORTO GPS DISPLACEMENT-ESTIMATOR DIAGNOSTICS", flush=True)
    print("=" * 70, flush=True)

    out_json = os.path.join(RESULTS_DIR, "porto_gps_diagnostics.json")
    if not os.path.exists(csv_path):
        if os.path.exists(out_json):
            print(
                f"Raw Porto CSV not found at {csv_path}; loading precomputed diagnostics from {out_json}. "
                "Place UCI ECML/PKDD 2015 train.csv at data/raw/train.csv to recompute from raw GPS.",
                flush=True,
            )
            with open(out_json, "r", encoding="utf-8") as fp:
                return json.load(fp)
        raise FileNotFoundError(
            f"Missing raw Porto CSV at {csv_path}. Download from https://doi.org/10.24432/C55W25 "
            "and place train.csv at data/raw/train.csv."
        )

    df = pd.read_csv(csv_path, nrows=max_trips * 2, usecols=["MISSING_DATA", "TIMESTAMP", "POLYLINE"])

    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True)
    tree = KDTree(K.edge_midpoints_metric)

    # Vertex sets of each edge for consecutive adjacency check
    edge_verts = [(int(u), int(v)) for u, v in K.edges]

    # Porto bounding box used in prepare_porto.py: lon [-8.65, -8.58], lat [41.13, 41.17]
    lat_min, lat_max = 41.13, 41.17
    lon_min, lon_max = -8.65, -8.58
    snap_radius_m = 500.0

    rows_scanned = 0
    missing_true_cnt = 0
    empty_rows = 0
    single_fix_rows = 0
    valid_ge2_rows = 0
    matched_trips = 0
    total_pings_scanned = 0
    in_bbox_pings = 0
    in_bbox_snapped_100 = 0
    in_bbox_snapped_200 = 0
    in_bbox_snapped = 0
    matched_in_bbox_pings = 0
    matched_in_bbox_snapped_100 = 0
    matched_in_bbox_snapped_200 = 0
    matched_in_bbox_snapped = 0
    matched_trip_total_pings = 0
    matched_trip_snapped_pings = 0
    snap_dists_m = []

    tie10_any_cnt = 0
    rat125_any_cnt = 0
    tie10_mixed_cnt = 0
    rat125_mixed_cnt = 0
    ambig_mix_fixes_cnt = 0
    ambig_mix_steps_cnt = 0

    consec_total = 0
    consec_same_edge = 0
    consec_adjacent_edge = 0
    step_disps_m = []
    zero_length_cnt = 0
    zero_dot_cnt = 0
    nonzero_orth_zero_dot_cnt = 0
    f_base = np.zeros(K.E, dtype=float)
    f_sgn_plus = np.zeros(K.E, dtype=float)
    f_dmin5 = np.zeros(K.E, dtype=float)
    f_dmin10 = np.zeros(K.E, dtype=float)
    f_no_grade_ambig = np.zeros(K.E, dtype=float)
    timestamps_matched = []

    for miss_flag, ts, poly_str in zip(df["MISSING_DATA"], df["TIMESTAMP"], df["POLYLINE"]):
        rows_scanned += 1
        if bool(miss_flag):
            missing_true_cnt += 1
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
        pts_latlon = pts_arr[:, [1, 0]]
        total_pings_scanned += len(pts_latlon)

        in_box = (
            (pts_latlon[:, 0] >= lat_min)
            & (pts_latlon[:, 0] <= lat_max)
            & (pts_latlon[:, 1] >= lon_min)
            & (pts_latlon[:, 1] <= lon_max)
        )
        in_bbox_pings += int(in_box.sum())

        px_m, py_m = transformer.transform(pts_arr[:, 0], pts_arr[:, 1])
        pts_xy = np.column_stack([px_m, py_m])
        d2_arr, idx2_arr = tree.query(pts_xy, k=2)
        dists_m = d2_arr[:, 0]
        valid_mask = dists_m <= snap_radius_m
        s100 = int((in_box & (dists_m <= 100.0)).sum())
        s200 = int((in_box & (dists_m <= 200.0)).sum())
        s500 = int((in_box & valid_mask).sum())
        in_bbox_snapped_100 += s100
        in_bbox_snapped_200 += s200
        in_bbox_snapped += s500
        valid_indices = idx2_arr[valid_mask, 0]
        valid_d1 = d2_arr[valid_mask, 0]
        valid_d2 = d2_arr[valid_mask, 1]
        valid_e2 = idx2_arr[valid_mask, 1]
        valid_xy = pts_xy[valid_mask]

        if len(valid_indices) >= 2:
            matched_trips += 1
            matched_in_bbox_pings += int(in_box.sum())
            matched_in_bbox_snapped_100 += s100
            matched_in_bbox_snapped_200 += s200
            matched_in_bbox_snapped += s500
            timestamps_matched.append(int(ts))
            matched_trip_total_pings += len(pts_latlon)
            matched_trip_snapped_pings += int(valid_mask.sum())
            snap_dists_m.extend(dists_m[valid_mask].tolist())

            mixed_top2 = K.is_grade[valid_indices] != K.is_grade[valid_e2]
            tie10_mask = (valid_d2 - valid_d1) <= 10.0
            rat125_mask = valid_d2 <= 1.25 * np.maximum(valid_d1, 1e-9)
            ambig_mix_mask = mixed_top2 & (((valid_d2 - valid_d1) <= 15.0) | rat125_mask)

            tie10_any_cnt += int(tie10_mask.sum())
            rat125_any_cnt += int(rat125_mask.sum())
            tie10_mixed_cnt += int((mixed_top2 & tie10_mask).sum())
            rat125_mixed_cnt += int((mixed_top2 & rat125_mask).sum())
            ambig_mix_fixes_cnt += int(ambig_mix_mask.sum())

            for i in range(len(valid_indices) - 1):
                e1 = int(valid_indices[i])
                e2 = int(valid_indices[i + 1])
                consec_total += 1
                if e1 == e2:
                    consec_same_edge += 1
                else:
                    u1, v1 = edge_verts[e1]
                    u2, v2 = edge_verts[e2]
                    if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                        consec_adjacent_edge += 1
                dvec = valid_xy[i + 1] - valid_xy[i]
                dnorm = float(np.linalg.norm(dvec))
                step_disps_m.append(dnorm)
                if dnorm == 0.0:
                    zero_length_cnt += 1
                dot = float(np.dot(dvec, K.edge_unit_dirs_metric[e1]))
                if dot > 0.0:
                    sgn = 1.0
                elif dot < 0.0:
                    sgn = -1.0
                else:
                    sgn = 0.0
                    zero_dot_cnt += 1
                    if dnorm > 0.0:
                        nonzero_orth_zero_dot_cnt += 1
                f_base[e1] += sgn
                f_sgn_plus[e1] += 1.0 if dot >= 0.0 else -1.0
                if dnorm >= 5.0:
                    f_dmin5[e1] += sgn
                if dnorm >= 10.0:
                    f_dmin10[e1] += sgn
                if ambig_mix_mask[i]:
                    ambig_mix_steps_cnt += 1
                else:
                    f_no_grade_ambig[e1] += sgn

            if matched_trips >= max_trips:
                break

    snap_arr = np.asarray(snap_dists_m, dtype=float)
    step_arr = np.asarray(step_disps_m, dtype=float)
    same_pct = 100.0 * consec_same_edge / max(consec_total, 1)
    adj_pct = 100.0 * consec_adjacent_edge / max(consec_total, 1)
    same_or_adj_pct = same_pct + adj_pct
    multi_jump_pct = 100.0 - same_or_adj_pct

    _, _, h_base, _ = hodge(K.d1, K.d2, f_base)

    def _dmin_metrics(fv):
        g_s, c_s, h_s, _ = hodge(K.d1, K.d2, fv)
        te = max(float(fv @ fv), 1e-12)
        cos = float((f_base @ fv) / (np.linalg.norm(f_base) * max(np.linalg.norm(fv), 1e-12)))
        cos_h = float((h_base @ h_s) / (max(np.linalg.norm(h_base), 1e-12) * max(np.linalg.norm(h_s), 1e-12)))
        cos_hg = float(
            (h_base[K.is_grade] @ h_s[K.is_grade])
            / (max(np.linalg.norm(h_base[K.is_grade]), 1e-12) * max(np.linalg.norm(h_s[K.is_grade]), 1e-12))
        )
        return {
            "cosine_with_baseline": round(cos, 5),
            "harmonic_cosine_with_baseline": round(cos_h, 5),
            "grade_harmonic_cosine_with_baseline": round(cos_hg, 5),
            "gradient_share_pct": round(100.0 * float(g_s @ g_s) / te, 2),
            "curl_share_pct": round(100.0 * float(c_s @ c_s) / te, 2),
            "harmonic_share_pct": round(100.0 * float(h_s @ h_s) / te, 2),
        }

    dmin5_stats = _dmin_metrics(f_dmin5)
    dmin10_stats = _dmin_metrics(f_dmin10)
    sgn_plus_stats = _dmin_metrics(f_sgn_plus)
    no_grade_ambig_stats = _dmin_metrics(f_no_grade_ambig)

    ts_df = pd.read_csv(csv_path, nrows=250000, usecols=["TIMESTAMP"])
    ts_min = int(ts_df["TIMESTAMP"].min())
    ts_max = int(ts_df["TIMESTAMP"].max())
    dt_min = datetime.datetime.fromtimestamp(ts_min, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
    dt_max = datetime.datetime.fromtimestamp(ts_max, tz=datetime.timezone.utc).strftime("%Y-%m-%d")

    m_ts_min = datetime.datetime.fromtimestamp(min(timestamps_matched), tz=datetime.timezone.utc).strftime("%Y-%m-%d")
    m_ts_max = datetime.datetime.fromtimestamp(max(timestamps_matched), tz=datetime.timezone.utc).strftime("%Y-%m-%d")
    tz_lisbon = ZoneInfo("Europe/Lisbon")
    m_lis_min = datetime.datetime.fromtimestamp(min(timestamps_matched), tz=tz_lisbon).strftime("%Y-%m-%d %H:%M %Z")
    m_lis_max = datetime.datetime.fromtimestamp(max(timestamps_matched), tz=tz_lisbon).strftime("%Y-%m-%d %H:%M %Z")

    diag = {
        "crs": "EPSG:3763",
        "snap_radius_m": float(snap_radius_m),
        "max_trips_target": int(max_trips),
        "raw_rows_scanned": int(rows_scanned),
        "missing_data_true_count": int(missing_true_cnt),
        "empty_rows": int(empty_rows),
        "single_fix_rows": int(single_fix_rows),
        "valid_ge2_fix_rows": int(valid_ge2_rows),
        "matched_trips": int(matched_trips),
        "trip_retention_pct": round(100.0 * matched_trips / max(rows_scanned, 1), 2),
        "trip_retention_of_valid_ge2_pct": round(100.0 * matched_trips / max(valid_ge2_rows, 1), 2),
        "total_pings_scanned": int(total_pings_scanned),
        "scanned_in_bbox_pings": int(in_bbox_pings),
        "scanned_in_bbox_snap_rate_100m_pct": round(100.0 * in_bbox_snapped_100 / max(in_bbox_pings, 1), 2),
        "scanned_in_bbox_snap_rate_200m_pct": round(100.0 * in_bbox_snapped_200 / max(in_bbox_pings, 1), 2),
        "scanned_in_bbox_snap_rate_500m_pct": round(100.0 * in_bbox_snapped / max(in_bbox_pings, 1), 2),
        "matched_in_bbox_pings": int(matched_in_bbox_pings),
        "matched_in_bbox_snap_rate_100m_pct": round(100.0 * matched_in_bbox_snapped_100 / max(matched_in_bbox_pings, 1), 2),
        "matched_in_bbox_snap_rate_200m_pct": round(100.0 * matched_in_bbox_snapped_200 / max(matched_in_bbox_pings, 1), 2),
        "matched_in_bbox_snap_rate_500m_pct": round(100.0 * matched_in_bbox_snapped / max(matched_in_bbox_pings, 1), 2),
        "matched_trip_ping_snap_pct": round(100.0 * matched_trip_snapped_pings / max(matched_trip_total_pings, 1), 2),
        "snapped_fixes_total": int(matched_trip_snapped_pings),
        "snap_dist_median_m": round(float(np.median(snap_arr)), 1),
        "snap_dist_q25_m": round(float(np.percentile(snap_arr, 25)), 1),
        "snap_dist_q75_m": round(float(np.percentile(snap_arr, 75)), 1),
        "snap_dist_mean_m": round(float(np.mean(snap_arr)), 1),
        "consec_pairs_total": int(consec_total),
        "consec_same_edge_pct": round(same_pct, 2),
        "consec_adjacent_edge_pct": round(adj_pct, 2),
        "consec_same_or_adjacent_pct": round(same_or_adj_pct, 2),
        "consec_multi_edge_jump_pct": round(multi_jump_pct, 2),
        "zero_length_steps_count": int(zero_length_cnt),
        "zero_dot_steps_count": int(zero_dot_cnt),
        "nonzero_orthogonal_dot_zero_steps_count": int(nonzero_orth_zero_dot_cnt),
        "step_disp_exact_0m_pct": round(100.0 * float((step_arr == 0.0).mean()), 2),
        "zero_dot_steps_pct": round(100.0 * zero_dot_cnt / max(consec_total, 1), 2),
        "step_disp_lt_5m_pct": round(100.0 * float((step_arr < 5.0).mean()), 2),
        "step_disp_lt_10m_pct": round(100.0 * float((step_arr < 10.0).mean()), 2),
        "step_disp_median_m": round(float(np.median(step_arr)), 1),
        "midpoint_tie10m_any_pct": round(100.0 * tie10_any_cnt / max(matched_trip_snapped_pings, 1), 2),
        "midpoint_ratio125_any_pct": round(100.0 * rat125_any_cnt / max(matched_trip_snapped_pings, 1), 2),
        "midpoint_tie10m_mixed_grade_pct": round(100.0 * tie10_mixed_cnt / max(matched_trip_snapped_pings, 1), 2),
        "midpoint_ratio125_mixed_grade_pct": round(100.0 * rat125_mixed_cnt / max(matched_trip_snapped_pings, 1), 2),
        "midpoint_ambig_mixed_grade_fixes_count": int(ambig_mix_fixes_cnt),
        "midpoint_ambig_mixed_grade_fixes_pct": round(100.0 * ambig_mix_fixes_cnt / max(matched_trip_snapped_pings, 1), 2),
        "midpoint_ambig_mixed_grade_steps_count": int(ambig_mix_steps_cnt),
        "midpoint_ambig_mixed_grade_steps_pct": round(100.0 * ambig_mix_steps_cnt / max(consec_total, 1), 2),
        "sgn_plus_cosine_with_sgn0": sgn_plus_stats["cosine_with_baseline"],
        "sgn_plus_sensitivity": sgn_plus_stats,
        "dmin_5m_sensitivity": dmin5_stats,
        "dmin_10m_sensitivity": dmin10_stats,
        "no_mixed_grade_ambig_sensitivity": no_grade_ambig_stats,
        "matched_utc_date_start": m_ts_min,
        "matched_utc_date_end": m_ts_max,
        "matched_lisbon_start": m_lis_min,
        "matched_lisbon_end": m_lis_max,
        "sample250k_utc_date_start": dt_min,
        "sample250k_utc_date_end": dt_max,
    }

    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(diag, fp, indent=2)

    print(f"Scanned {rows_scanned} raw trips (MISSING_DATA=True: {missing_true_cnt}) -> {matched_trips} matched ({diag['trip_retention_pct']}%)")
    print(f"Matched-20k in-bbox pings snapped (<=500m): {diag['matched_in_bbox_snap_rate_500m_pct']}% (scanned cohort: {diag['scanned_in_bbox_snap_rate_500m_pct']}%) | Median midpoint snap dist: {diag['snap_dist_median_m']} m (IQR {diag['snap_dist_q25_m']}--{diag['snap_dist_q75_m']} m)")
    print(f"Consecutive 15s steps (n={consec_total:,}): same-edge {diag['consec_same_edge_pct']}%, adjacent-edge {diag['consec_adjacent_edge_pct']}% (combined {diag['consec_same_or_adjacent_pct']}%), multi-edge jump {diag['consec_multi_edge_jump_pct']}%")
    print(f"UTC dates (matched 20k): {m_ts_min} to {m_ts_max} | Saved {out_json}", flush=True)
    return diag


def evaluate_partition(K, lab, flow_dict, b1_true, method, scale_m, trial, runtime_s):
    """Evaluates a single zoning partition cleanly and returns record dict."""
    lab = relabel(lab)
    Q = quotient(K, lab)
    z_hom = verify_zones_homology(K, lab)
    if z_hom["euler_homology_mismatch"] != 0:
        raise RuntimeError(
            f"Euler vs direct zone homology mismatch ({z_hom['euler_homology_mismatch']} zones) "
            f"for {method} m={scale_m} trial={trial}"
        )
    is_contr = (z_hom["acyclic_contractible_zones"] == Q.m)
    bad_z = Q.m - z_hom["acyclic_contractible_zones"]
    b1_split = quotient_b1_split(K, Q)
    b1_bar_true = int(K.b1_bar) if hasattr(K, "b1_bar") else int(b1_true)
    b1_grade_true = int(K.b1_grade) if hasattr(K, "b1_grade") else 0

    certs = compute_certificates(K, Q, flow_dict)
    checks = certs["checks"]
    all_ok = all(bool(v) for v in checks.values())
    if not all_ok:
        raise RuntimeError(f"Bound check violation for {method} m={scale_m} trial={trial}: {checks}")

    ex = max(float(certs["Ecross"]), 1e-12)
    delta = max(float(certs["Delta"]), 1e-12)
    return {
        "Method": method,
        "Scale_m": int(scale_m),
        "Actual_m": int(Q.m),
        "Trial": int(trial),
        "Contractible": bool(is_contr),
        "Bad_Zones": int(bad_z),
        "Euler_Admissible_Rate": float(z_hom["euler_admissible_rate"]),
        "Contractibility_Rate": float(z_hom["acyclic_contractible_rate"]),
        "Nonplanar_Zones": int(z_hom["nonplanar_zones"]),
        "Max_Zone_Beta2": int(z_hom["max_zone_beta2"]),
        "Euler_Homology_Mismatch": int(z_hom["euler_homology_mismatch"]),
        "Beta1_Kept": int(b1_split["beta1"]),
        "Beta1_Bar": int(b1_split["beta1_bar"]),
        "Beta1_Grade": int(b1_split["beta1_grade"]),
        "Beta1_Retention": float(b1_split["beta1"] / max(float(b1_true), 1.0) * 100.0),
        "Beta1_Bar_Retention": float(b1_split["beta1_bar"] / max(float(b1_bar_true), 1.0) * 100.0),
        "Beta1_Grade_Retention": float(b1_split["beta1_grade"] / max(float(b1_grade_true), 1.0) * 100.0) if b1_grade_true > 0 else 100.0,
        "Delta": float(certs["Delta"]),
        "Ex": float(certs["Ecross"]),
        "EZ": float(certs["EZ"]),
        "Leakage": float(certs["leakE"]),
        "EZ_over_Ex": float(certs["EZ"] / ex),
        "Leak_over_Delta": float(certs["leakE"] / delta),
        "Runtime_s": float(runtime_s),
        "ok_up": bool(checks["ok_up"]),
        "ok_lo": bool(checks["ok_lo"]),
        "ok_leak": bool(checks["ok_leak"]),
        "ok_hdiff": bool(checks["ok_hdiff"]),
        "ok_hmono": bool(checks["ok_hmono"]),
        "ok_tot": bool(checks["ok_tot"]),
    }


def run_city_regionalization_suite(city_name, K, f, flow_dict, scales, h3_resolutions, seed_offset, out_csv_name):
    """Runs 5-seed Graph-Voronoi, Classical AZP, deterministic Uber H3, and 5-seed TopAZP."""
    print("\n" + "=" * 70, flush=True)
    print(f">>> REGIONALIZATION BENCHMARK (n=5 seeds): {city_name.upper()}", flush=True)
    print("=" * 70, flush=True)

    b1_true = int(K.b1) if hasattr(K, "b1") else int(betti1(K.d1, K.d2))
    records = []

    # 1. Graph-Voronoi (5 seeds per scale, matching Table 6 rng seed 2026)
    rng_vor = np.random.default_rng(2026)
    for m in scales:
        for trial in range(5):
            t0 = time.perf_counter()
            lab_vor = relabel(voronoi_zoning(K, m, rng_vor))
            dt = time.perf_counter() - t0
            rec = evaluate_partition(K, lab_vor, flow_dict, b1_true, "Graph-Voronoi", m, trial, dt)
            records.append(rec)
        sub = [r for r in records if r["Method"] == "Graph-Voronoi" and r["Scale_m"] == m]
        print(
            f"  [Voronoi m={m:3d}] Contr={np.mean([r['Contractibility_Rate'] for r in sub]):5.1f}% "
            f"| beta1={np.mean([r['Beta1_Kept'] for r in sub]):5.1f}/{b1_true} "
            f"| EZ/Ex={np.mean([r['EZ_over_Ex'] for r in sub]):.3f} "
            f"| time={np.mean([r['Runtime_s'] for r in sub]):.3f}s",
            flush=True,
        )

    # 2. Uber H3 hexagonal DGGS (deterministic)
    for res in h3_resolutions:
        t0 = time.perf_counter()
        h3_labels = [h3.latlng_to_cell(lat, lon, res) for lat, lon in K.coords]
        _, lab_h3 = np.unique(h3_labels, return_inverse=True)
        lab_h3_conn = relabel(components(K, lab_h3))
        dt = time.perf_counter() - t0
        m_actual = int(lab_h3_conn.max()) + 1
        rec = evaluate_partition(K, lab_h3_conn, flow_dict, b1_true, f"Uber-H3 (res {res})", m_actual, 0, dt)
        records.append(rec)
        print(
            f"  [Uber-H3 res={res}, m={m_actual:3d}] Contr={rec['Contractibility_Rate']:5.1f}% "
            f"| beta1={rec['Beta1_Kept']:3d}/{b1_true} | EZ/Ex={rec['EZ_over_Ex']:.3f} | time={dt:.3f}s",
            flush=True,
        )

    # 3. Classical AZP (5 seeds per scale, contiguity-constrained SSE + balance, mu = 0)
    for m in scales:
        azp = ClassicalAZPOptimizer(K, f, m_target=m, lambda_bal=0.05, flow_dict=flow_dict)
        for trial in range(5):
            seed = seed_offset + m + trial
            np.random.seed(seed)
            t0 = time.perf_counter()
            init_lab = azp.initialize_seeds(rng=np.random.default_rng(seed))
            azp_lab = azp.optimize(init_lab, max_iter=120, temp_init=5e-4, cooling=0.96, verbose=False)
            dt = time.perf_counter() - t0
            rec = evaluate_partition(K, azp_lab, flow_dict, b1_true, "Classical AZP", m, trial, dt)
            records.append(rec)
        sub = [r for r in records if r["Method"] == "Classical AZP" and r["Scale_m"] == m]
        print(
            f"  [Classical AZP m={m:3d}] Contr={np.mean([r['Contractibility_Rate'] for r in sub]):5.1f}% "
            f"| beta1={np.mean([r['Beta1_Kept'] for r in sub]):5.1f}/{b1_true} "
            f"| EZ/Ex={np.mean([r['EZ_over_Ex'] for r in sub]):.3f} "
            f"| time={np.mean([r['Runtime_s'] for r in sub]):.2f}s",
            flush=True,
        )

    # 4. TopAZP (Ours) (5 seeds per scale, topology-aware Euler gate + Delta(Z))
    for m in scales:
        opt = TopAZPOptimizer(K, f, m_target=m, lambda_bal=0.05, mu_topo=0.05, hard_gate=True, flow_dict=flow_dict)
        for trial in range(5):
            seed = seed_offset + m + trial
            np.random.seed(seed)
            t0 = time.perf_counter()
            init_lab = opt.initialize_seeds(rng=np.random.default_rng(seed))
            opt_lab = opt.optimize(init_lab, max_iter=120, temp_init=5e-4, cooling=0.96, verbose=False)
            dt = time.perf_counter() - t0
            rec = evaluate_partition(K, opt_lab, flow_dict, b1_true, "TopAZP (Ours)", m, trial, dt)
            records.append(rec)
        sub = [r for r in records if r["Method"] == "TopAZP (Ours)" and r["Scale_m"] == m]
        print(
            f"  [TopAZP m={m:3d}]        Contr={np.mean([r['Contractibility_Rate'] for r in sub]):5.1f}% "
            f"| beta1={np.mean([r['Beta1_Kept'] for r in sub]):5.1f}/{b1_true} "
            f"| EZ/Ex={np.mean([r['EZ_over_Ex'] for r in sub]):.3f} "
            f"| time={np.mean([r['Runtime_s'] for r in sub]):.2f}s",
            flush=True,
        )

    df = pd.DataFrame(records)
    out_csv = os.path.join(RESULTS_DIR, out_csv_name)
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}", flush=True)
    return df


def run_topazp_sensitivity_porto(K, f, flow_dict, scale_m=50):
    """Runs 5-seed hyperparameter sensitivity & mu_topo=0 ablation at m=50 on Porto."""
    print("\n" + "=" * 70, flush=True)
    print(f">>> TOPAZP SENSITIVITY & ABLATION (Porto m={scale_m}, n=5 seeds)", flush=True)
    print("=" * 70, flush=True)

    b1_true = int(K.b1) if hasattr(K, "b1") else int(betti1(K.d1, K.d2))
    configs = [
        ("Ablation (mu=0, no gate)", 0.05, 0.0, False),
        ("Soft Euler (mu=0.001)", 0.05, 0.001, False),
        ("Soft Euler (mu=0.05)", 0.05, 0.05, False),
        ("Gated (lam=0.01, mu=0.05)", 0.01, 0.05, True),
        ("Gated Default (lam=0.05, mu=0.05)", 0.05, 0.05, True),
        ("Gated (lam=0.15, mu=0.05)", 0.15, 0.05, True),
    ]
    rows = []
    for label, lam, mu, gate in configs:
        opt = TopAZPOptimizer(
            K, f, m_target=scale_m, lambda_bal=lam, mu_topo=mu, hard_gate=gate, flow_dict=flow_dict
        )
        for trial in range(5):
            seed = 1000 + scale_m + trial
            np.random.seed(seed)
            t0 = time.perf_counter()
            init_lab = opt.initialize_seeds(rng=np.random.default_rng(seed))
            opt_lab = opt.optimize(init_lab, max_iter=120, temp_init=5e-4, cooling=0.96, verbose=False)
            dt = time.perf_counter() - t0
            rec = evaluate_partition(K, opt_lab, flow_dict, b1_true, label, scale_m, trial, dt)
            rec["lambda_bal"] = float(lam)
            rec["mu_topo"] = float(mu)
            rec["hard_gate"] = bool(gate)
            rows.append(rec)
        sub = [r for r in rows if r["Method"] == label]
        print(
            f"  [{label:34s}] Contr={np.mean([r['Contractibility_Rate'] for r in sub]):5.1f}% "
            f"| beta1={np.mean([r['Beta1_Kept'] for r in sub]):5.1f}/{b1_true} "
            f"| EZ/Ex={np.mean([r['EZ_over_Ex'] for r in sub]):.3f} "
            f"| Delta={np.mean([r['Delta'] for r in sub])/1e6:.2f}M",
            flush=True,
        )

    df_sens = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "topazp_sensitivity.csv")
    df_sens.to_csv(out_csv, index=False)
    print(f"Saved {len(df_sens)} sensitivity rows to {out_csv}", flush=True)
    return df_sens


def run_barrier_threshold_sensitivity(f_porto, f_melb, G_melb, scale_m=50):
    """
    Tests sensitivity to the barrier-exclusion thresholds across
      (0.5 ha, 20%), (1.0 ha, 30%), and (2.0 ha, 40%)
    on both Porto and Melbourne at m=50 (5 seeds per method).
    """
    print("\n" + "=" * 70, flush=True)
    print(f">>> BARRIER THRESHOLD SENSITIVITY (Porto & Melbourne m={scale_m}, n=5 seeds)", flush=True)
    print("=" * 70, flush=True)

    thresholds = [(0.5, 0.20), (1.0, 0.30), (2.0, 0.40)]
    porto_gpath = os.path.join(DATA_DIR, "porto_graph.graphml")
    rows = []

    for city_name, flow_vec in [("Porto", f_porto), ("Melbourne", f_melb)]:
        seed_base = 1000 if city_name == "Porto" else 2000
        for area_ha, ov in thresholds:
            area_m2 = area_ha * 10000.0
            if city_name == "Porto":
                Kt = build_porto_complex(porto_gpath, min_area_m2=area_m2, min_overlap=ov)
                gt, ct, ht, phit = hodge(Kt.d1, Kt.d2, flow_vec)
            else:
                Kt = build_expanded_complex(G_melb, min_area_m2=area_m2, min_overlap=ov)
                gt, ct, ht, phit, _ = fast_sparse_hodge(Kt, flow_vec)

            fl_t = {"f": flow_vec, "g": gt, "c": ct, "h": ht, "phi": phit, "z": flow_vec - gt}
            tot_e = max(float(flow_vec @ flow_vec), 1e-12)
            share_g = 100.0 * float(gt @ gt) / tot_e
            share_c = 100.0 * float(ct @ ct) / tot_e
            share_h = 100.0 * float(ht @ ht) / tot_e
            bs = Kt.barrier_summary

            # 5-seed Voronoi (synchronized RNG state with Table 7 / Table 9 at m=50)
            rng_v = np.random.default_rng(2026)
            prev_scales = [10, 25] if city_name == "Porto" else [25]
            for pm in prev_scales:
                for _ in range(5):
                    voronoi_zoning(Kt, pm, rng_v)
            for trial in range(5):
                t0 = time.perf_counter()
                lv = relabel(voronoi_zoning(Kt, scale_m, rng_v))
                dt = time.perf_counter() - t0
                rec = evaluate_partition(Kt, lv, fl_t, Kt.b1, "Graph-Voronoi", scale_m, trial, dt)
                rec.update(
                    {
                        "City": city_name,
                        "Area_ha": area_ha,
                        "Overlap_pct": int(round(ov * 100)),
                        "F_kept": int(Kt.F),
                        "F_excluded": int(bs["F_excluded"]),
                        "Beta1_True": int(Kt.b1),
                        "Beta1_Bar_True": int(Kt.b1_bar),
                        "Beta1_Grade_True": int(Kt.b1_grade),
                        "Fine_Harmonic_pct": float(share_h),
                        "Fine_Curl_pct": float(share_c),
                        "Fine_Gradient_pct": float(share_g),
                    }
                )
                rows.append(rec)

            # 5-seed Classical AZP & TopAZP
            for mname, cls_type in [("Classical AZP", ClassicalAZPOptimizer), ("TopAZP (Ours)", TopAZPOptimizer)]:
                opt = cls_type(Kt, flow_vec, m_target=scale_m, lambda_bal=0.05, flow_dict=fl_t)
                for trial in range(5):
                    seed = seed_base + scale_m + trial
                    np.random.seed(seed)
                    t0 = time.perf_counter()
                    il = opt.initialize_seeds(rng=np.random.default_rng(seed))
                    ol = opt.optimize(il, max_iter=120, temp_init=5e-4, cooling=0.96, verbose=False)
                    dt = time.perf_counter() - t0
                    rec = evaluate_partition(Kt, ol, fl_t, Kt.b1, mname, scale_m, trial, dt)
                    rec.update(
                        {
                            "City": city_name,
                            "Area_ha": area_ha,
                            "Overlap_pct": int(round(ov * 100)),
                            "F_kept": int(Kt.F),
                            "F_excluded": int(bs["F_excluded"]),
                            "Beta1_True": int(Kt.b1),
                            "Beta1_Bar_True": int(Kt.b1_bar),
                            "Beta1_Grade_True": int(Kt.b1_grade),
                            "Fine_Harmonic_pct": float(share_h),
                            "Fine_Curl_pct": float(share_c),
                            "Fine_Gradient_pct": float(share_g),
                        }
                    )
                    rows.append(rec)

            sub_t = [r for r in rows if r["City"] == city_name and r["Area_ha"] == area_ha and r["Method"] == "TopAZP (Ours)"]
            sub_v = [r for r in rows if r["City"] == city_name and r["Area_ha"] == area_ha and r["Method"] == "Graph-Voronoi"]
            print(
                f"  [{city_name} ({area_ha:.1f}ha, {int(ov*100)}%)] F_excl={bs['F_excluded']:2d}, "
                f"beta1={Kt.b1} ({Kt.b1_bar}+{Kt.b1_grade}), harm={share_h:.2f}% | "
                f"TopAZP b1_bar={np.mean([r['Beta1_Bar'] for r in sub_t]):.1f}/{Kt.b1_bar} vs Vor={np.mean([r['Beta1_Bar'] for r in sub_v]):.1f}, "
                f"EZ/Ex Top={np.mean([r['EZ_over_Ex'] for r in sub_t]):.3f} vs Vor={np.mean([r['EZ_over_Ex'] for r in sub_v]):.3f}",
                flush=True,
            )

    df_bs = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "barrier_threshold_sensitivity.csv")
    df_bs.to_csv(out_csv, index=False)
    print(f"Saved {len(df_bs)} barrier sensitivity rows to {out_csv}", flush=True)
    return df_bs


def summarize_stats(df, city_key):
    """Computes mean and sample SD (ddof=1) per (Method, Scale_m)."""
    metrics = [
        "Contractibility_Rate",
        "Euler_Admissible_Rate",
        "Nonplanar_Zones",
        "Beta1_Kept",
        "Beta1_Bar",
        "Beta1_Grade",
        "Beta1_Retention",
        "Beta1_Bar_Retention",
        "Beta1_Grade_Retention",
        "EZ_over_Ex",
        "Leakage",
        "Delta",
        "Runtime_s",
    ]
    summary = {}
    for (method, m), grp in df.groupby(["Method", "Scale_m"], sort=False):
        key = f"{method}__m={m}"
        entry = {"Method": method, "Scale_m": int(m), "n_trials": int(len(grp))}
        for col in metrics:
            if col not in grp.columns:
                continue
            vals = grp[col].to_numpy(dtype=float)
            entry[f"{col}_mean"] = float(np.mean(vals))
            entry[f"{col}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            entry[f"{col}_min"] = float(np.min(vals))
            entry[f"{col}_max"] = float(np.max(vals))
        summary[key] = entry
    return {
        "city": city_key,
        "total_trials": int(len(df)),
        "all_bounds_ok": bool((df["ok_up"] & df["ok_lo"] & df["ok_leak"] & df["ok_hdiff"] & df["ok_hmono"] & df["ok_tot"]).all()),
        "total_euler_homology_mismatches": int(df["Euler_Homology_Mismatch"].sum()) if "Euler_Homology_Mismatch" in df.columns else 0,
        "groups": summary,
    }


def main():
    t_all = time.perf_counter()

    # Load Porto complex and flow
    K_porto = build_porto_complex(os.path.join(DATA_DIR, "porto_graph.graphml"))
    f_porto = np.load(os.path.join(DATA_DIR, "porto_flow.npy"))
    g_p, c_p, h_p, phi_p = hodge(K_porto.d1, K_porto.d2, f_porto)
    flow_porto = {"f": f_porto, "g": g_p, "c": c_p, "h": h_p, "phi": phi_p, "z": f_porto - g_p}

    # Step 1: GPS diagnostics
    gps_diag = compute_porto_gps_diagnostics(K_porto, csv_path=RAW_CSV, max_trips=20000)

    # Step 2: Porto 5-seed suite (20 Voronoi + 3 H3 + 20 Classical AZP + 20 TopAZP = 63 trials)
    df_porto = run_city_regionalization_suite(
        "porto",
        K_porto,
        f_porto,
        flow_porto,
        scales=[10, 25, 50, 100],
        h3_resolutions=[7, 8, 9],
        seed_offset=1000,
        out_csv_name="frontier1_topazp_benchmark.csv",
    )

    df_sens = run_topazp_sensitivity_porto(K_porto, f_porto, flow_porto, scale_m=50)

    # Load Melbourne complex and flow
    G_melb = download_or_load_melbourne_expanded()
    K_melb = build_expanded_complex(G_melb)
    f_melb = np.load(os.path.join(DATA_DIR, "melbourne_expanded_flow.npy"))
    g_m, c_m, h_m, phi_m, dt_m = fast_sparse_hodge(K_melb, f_melb)
    flow_melb = {"f": f_melb, "g": g_m, "c": c_m, "h": h_m, "phi": phi_m, "z": f_melb - g_m}
    print(f"\nMelbourne fine sparse Hodge solve in {dt_m:.2f}s", flush=True)

    # Step 3: Melbourne 5-seed suite (15 Voronoi + 2 H3 + 15 Classical AZP + 15 TopAZP = 47 trials)
    df_melb = run_city_regionalization_suite(
        "melbourne",
        K_melb,
        f_melb,
        flow_melb,
        scales=[25, 50, 100],
        h3_resolutions=[7, 8],
        seed_offset=2000,
        out_csv_name="melbourne_zoning_benchmark.csv",
    )

    df_bs = run_barrier_threshold_sensitivity(f_porto, f_melb, G_melb, scale_m=50)

    bs_summary = {}
    for (city, area, ov, meth), grp in df_bs.groupby(["City", "Area_ha", "Overlap_pct", "Method"], sort=False):
        bs_summary[f"{city}_{area:.1f}ha_{ov}pct__{meth}"] = {
            "City": city,
            "Area_ha": float(area),
            "Overlap_pct": int(ov),
            "Method": meth,
            "F_kept": int(grp["F_kept"].iloc[0]),
            "F_excluded": int(grp["F_excluded"].iloc[0]),
            "Beta1_True": int(grp["Beta1_True"].iloc[0]),
            "Beta1_Bar_True": int(grp["Beta1_Bar_True"].iloc[0]),
            "Beta1_Grade_True": int(grp["Beta1_Grade_True"].iloc[0]),
            "Fine_Harmonic_pct": float(grp["Fine_Harmonic_pct"].iloc[0]),
            "Contractibility_Rate_mean": float(grp["Contractibility_Rate"].mean()),
            "Contractibility_Rate_sd": float(grp["Contractibility_Rate"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "Beta1_Bar_mean": float(grp["Beta1_Bar"].mean()),
            "Beta1_Bar_sd": float(grp["Beta1_Bar"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "Beta1_Grade_mean": float(grp["Beta1_Grade"].mean()),
            "Beta1_Grade_sd": float(grp["Beta1_Grade"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "Beta1_Kept_mean": float(grp["Beta1_Kept"].mean()),
            "Beta1_Kept_sd": float(grp["Beta1_Kept"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "EZ_over_Ex_mean": float(grp["EZ_over_Ex"].mean()),
            "EZ_over_Ex_sd": float(grp["EZ_over_Ex"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "Leakage_mean": float(grp["Leakage"].mean()),
            "Leakage_sd": float(grp["Leakage"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "Delta_mean": float(grp["Delta"].mean()),
            "Delta_sd": float(grp["Delta"].std(ddof=1)) if len(grp) > 1 else 0.0,
        }

    stats = {
        "porto_gps_diagnostics": gps_diag,
        "porto": summarize_stats(df_porto, "porto"),
        "porto_sensitivity_m50": summarize_stats(df_sens, "porto_sensitivity_m50"),
        "melbourne": summarize_stats(df_melb, "melbourne"),
        "barrier_threshold_sensitivity": bs_summary,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
    }
    stats_path = os.path.join(RESULTS_DIR, "ceus_revision_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fp:
        json.dump(stats, fp, indent=2)
    print(f"\nAll benchmarks completed cleanly in {stats['total_wall_seconds']:.1f}s -> {stats_path}", flush=True)


if __name__ == "__main__":
    main()

