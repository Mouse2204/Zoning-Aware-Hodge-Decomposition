"""
scripts/run_cw_audit_and_selfloop_sensitivity.py
Independent geometric/topological audit of OSM self-loop (u == v) closed road ways,
planar polygonization equivalence, full-polyline d2 boundary incidence, and sensitivity
between the base regular CW complex K and the self-loop-inclusive CW complex K_loop
for both Porto and Melbourne.
Outputs results/osm_cw_and_selfloop_audit.json.
"""
import json
import os
import sys

import h3
import numpy as np
from scipy.spatial import KDTree
from shapely import normalize
from shapely.ops import polygonize, unary_union

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.prepare_melbourne_expanded import download_or_load_melbourne_expanded, fast_sparse_hodge
from scripts.run_porto_corridor_analysis import build_barrier_edge_sets, eval_corridor_partition
from src.barriers import build_osm_cw_complex, build_osm_cw_complex_with_selfloops
from src.complex import betti1, components
from src.hodge import hodge
from src.quotient import quotient, relabel, verify_zones_homology, voronoi_zoning
from src.topazp import ClassicalAZPOptimizer, TopAZPOptimizer

DATA_DIR = os.path.join(ROOT_DIR, "data/processed")
RESNAPPED_LOOP_FLOW_PATH = os.path.join(DATA_DIR, "porto_flow_selfloop_resnapped.npy")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_audit():
    # 1. Base CW & polygonization geometric checks on Porto and Melbourne
    porto_g = os.path.join(DATA_DIR, "porto_graph.graphml")
    porto_b = os.path.join(DATA_DIR, "porto_barriers.geojson")
    melb_g = os.path.join(DATA_DIR, "melbourne_expanded_graph.graphml")
    melb_b = os.path.join(DATA_DIR, "melbourne_barriers.geojson")

    Kp = build_osm_cw_complex(porto_g, porto_b, "EPSG:3763")
    Km = build_osm_cw_complex(melb_g, melb_b, "EPSG:7855", G=download_or_load_melbourne_expanded())

    # Verify normalized symmetric-difference area == 0 between polygonize(ground_lines) and polygonize(unary_union)
    city_poly_audits = {}
    for name, Kc in [("porto", Kp), ("melbourne", Km)]:
        glines = [ls for ls, gr in zip(Kc.edge_geoms_ll, Kc.is_grade) if not gr]
        p_raw = list(polygonize(glines))
        p_uu = list(polygonize(unary_union(glines)))
        sym_diff = float(unary_union(p_raw).symmetric_difference(unary_union(p_uu)).area)
        raw_wkb = sorted(normalize(p).wkb for p in p_raw)
        uu_wkb = sorted(normalize(p).wkb for p in p_uu)
        city_poly_audits[name] = {
            "candidate_polygons_raw": int(len(p_raw)),
            "candidate_polygons_unary_union": int(len(p_uu)),
            "exact_normalized_wkb_match": bool(raw_wkb == uu_wkb),
            "symmetric_difference_area_deg2": sym_diff,
            "duplicate_ground_subsegments": int(Kc.barrier_summary["duplicate_ground_subsegments"]),
            "unmapped_face_segments": int(Kc.barrier_summary["unmapped_face_segments"]),
            "partial_edge_traversals": int(Kc.barrier_summary["partial_edge_traversals"]),
            "d2_full_geometry_verified": bool(Kc.barrier_summary["d2_full_geometry_verified"]),
            "selfloop_audit": Kc.barrier_summary["selfloop_audit"],
        }

    # 2. General CW extension K_loop retaining all undirected closed ways (u == v)
    Kp_loop, p_lids = build_osm_cw_complex_with_selfloops(porto_g, porto_b, "EPSG:3763")
    Km_loop, m_lids = build_osm_cw_complex_with_selfloops(
        melb_g, melb_b, "EPSG:7855", G=download_or_load_melbourne_expanded()
    )

    # Exact algebraic Betti-1 check on K_loop
    b1_p_loop = int(betti1(Kp_loop.d1, Kp_loop.d2))
    assert b1_p_loop == Kp_loop.b1 == Kp.b1

    # Transfer Porto flows: match raw trips if available, else load packaged resnapped flow (or zero-extend as last resort)
    f_p_base = np.load(os.path.join(DATA_DIR, "porto_flow.npy"))
    raw_csv = os.path.join(ROOT_DIR, "data/raw/train.csv")
    out_path = os.path.join(RESULTS_DIR, "osm_cw_and_selfloop_audit.json")
    snapped_loop_fixes = 0
    if os.path.exists(raw_csv):
        import json as _json
        import pandas as _pd
        import pyproj as _pyproj

        df_raw = _pd.read_csv(raw_csv, nrows=40000, usecols=["MISSING_DATA", "POLYLINE"])
        tf = _pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True)
        tree_l = KDTree(Kp_loop.edge_midpoints_metric)
        f_p_loop = np.zeros(Kp_loop.E, dtype=float)
        matched = 0
        for miss_flag, poly_str in zip(df_raw["MISSING_DATA"], df_raw["POLYLINE"]):
            if bool(miss_flag) or not poly_str or poly_str == "[]":
                continue
            pts = _json.loads(poly_str)
            if len(pts) < 2:
                continue
            arr = np.asarray(pts, dtype=float)
            px, py = tf.transform(arr[:, 0], arr[:, 1])
            xy = np.column_stack([px, py])
            dm, idx = tree_l.query(xy)
            vm = dm <= 500.0
            if vm.sum() < 2:
                continue
            vi = idx[vm]
            vxy = xy[vm]
            snapped_loop_fixes += int(np.isin(vi, p_lids).sum())
            for i in range(len(vi) - 1):
                ei = int(vi[i])
                dot = float(np.dot(vxy[i + 1] - vxy[i], Kp_loop.edge_unit_dirs_metric[ei]))
                if dot > 0.0:
                    f_p_loop[ei] += 1.0
                elif dot < 0.0:
                    f_p_loop[ei] -= 1.0
            matched += 1
            if matched >= 20000:
                break
        np.save(RESNAPPED_LOOP_FLOW_PATH, f_p_loop)
        flow_source = "recomputed_from_raw_csv"
        print(f"Saved resnapped K_loop flow ({snapped_loop_fixes} loop fixes) -> {RESNAPPED_LOOP_FLOW_PATH}", flush=True)
    elif os.path.exists(RESNAPPED_LOOP_FLOW_PATH):
        f_p_loop = np.load(RESNAPPED_LOOP_FLOW_PATH)
        flow_source = "loaded_porto_flow_selfloop_resnapped_npy"
        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8") as fp_prev:
                snapped_loop_fixes = json.load(fp_prev).get("porto_k_loop", {}).get("snapped_fixes_on_selfloops", None)
        else:
            snapped_loop_fixes = None
        print(
            f"Raw Porto CSV not found at {raw_csv}; loading packaged resnapped K_loop flow from {RESNAPPED_LOOP_FLOW_PATH}.",
            flush=True,
        )
    else:
        f_p_loop = np.r_[f_p_base, np.zeros(len(p_lids), dtype=float)]
        flow_source = "zero_extended_from_porto_flow_npy"

    gp_l, cp_l, hp_l, phi_p_l = hodge(Kp_loop.d1, Kp_loop.d2, f_p_loop)
    te_p = float(f_p_loop @ f_p_loop)
    fl_p = {"f": f_p_loop, "g": gp_l, "c": cp_l, "h": hp_l, "phi": phi_p_l, "z": f_p_loop - gp_l}

    # Melbourne flow on K_loop (shortest paths never pick u==v self-loops)
    f_m_base = np.load(os.path.join(DATA_DIR, "melbourne_expanded_flow.npy"))
    f_m_loop = np.r_[f_m_base, np.zeros(len(m_lids), dtype=float)]
    gm_l, cm_l, hm_l, _, _ = fast_sparse_hodge(Km_loop, f_m_loop)
    te_m = float(f_m_loop @ f_m_loop)

    # Sensitivity across Graph-Voronoi, Classical AZP, TopAZP (m=50, 100) and Uber-H3 (res 7, 8) on Porto K_loop
    bar_all = build_barrier_edge_sets(Kp_loop)
    top100 = np.zeros(Kp_loop.E, dtype=bool)
    top100[np.argsort(-np.abs(hp_l))[:100]] = True

    corridor_loop_groups = {}
    for m in [50, 100]:
        rng_v = np.random.default_rng(2026)
        for pm in ([10, 25] if m == 50 else [10, 25, 50]):
            for _ in range(5):
                voronoi_zoning(Kp_loop, pm, rng_v)
        vor_labs = [relabel(voronoi_zoning(Kp_loop, m, rng_v)) for _ in range(5)]

        azp = ClassicalAZPOptimizer(Kp_loop, f_p_loop, m_target=m, lambda_bal=0.05, flow_dict=fl_p)
        azp_labs = []
        for tr in range(5):
            s = 1000 + m + tr
            np.random.seed(s)
            azp_labs.append(
                relabel(
                    azp.optimize(
                        azp.initialize_seeds(np.random.default_rng(s)),
                        max_iter=120,
                        temp_init=5e-4,
                        cooling=0.96,
                        verbose=False,
                    )
                )
            )

        top = TopAZPOptimizer(Kp_loop, f_p_loop, m_target=m, lambda_bal=0.05, mu_topo=0.05, hard_gate=True, flow_dict=fl_p)
        top_labs = []
        for tr in range(5):
            s = 1000 + m + tr
            np.random.seed(s)
            top_labs.append(
                relabel(
                    top.optimize(
                        top.initialize_seeds(np.random.default_rng(s)),
                        max_iter=120,
                        temp_init=5e-4,
                        cooling=0.96,
                        verbose=False,
                    )
                )
            )

        for name, labs in [("Graph-Voronoi", vor_labs), ("Classical AZP", azp_labs), ("TopAZP (Ours)", top_labs)]:
            b1_vals = [int(betti1(quotient(Kp_loop, l).d1, quotient(Kp_loop, l).d2)) for l in labs]
            admis_vals = [float(verify_zones_homology(Kp_loop, l)["euler_admissible_rate"]) for l in labs]
            rs = [
                eval_corridor_partition(Kp_loop, f_p_loop, f_p_loop - gp_l, hp_l, bar_all, top100, l, name, m, i)
                for i, l in enumerate(labs)
            ]
            corridor_loop_groups[f"{name}__m={m}"] = {
                "beta1_KZ_mean": float(np.mean(b1_vals)),
                "admissible_pct_mean": float(np.mean(admis_vals)),
                "uncollapsed_features_mean": float(np.mean([r["Uncollapsed_Barriers"] for r in rs])),
                "uncollapsed_features_pct_mean": float(np.mean([r["Uncollapsed_Barriers_Pct"] for r in rs])),
                "uncollapsed_osm21_pct_mean": float(np.mean([r["Uncollapsed_OSM_Barriers_Pct"] for r in rs])),
                "grade_cordon_pct_mean": float(np.mean([r["Grade_Cordon_Pct"] for r in rs])),
                "spurious_harm_energy_mean": float(np.mean([r["Spurious_Harm_Energy"] for r in rs])),
                "cordon_harm_cosine_mean": float(np.mean([r["Cordon_Harm_Cosine"] for r in rs])),
                "grade_cordon_harm_cosine_mean": float(np.mean([r["Grade_Cordon_Harm_Cosine"] for r in rs])),
            }

    for res in [7, 8]:
        hl = [h3.latlng_to_cell(lat, lon, res) for lat, lon in Kp_loop.coords]
        _, lh = np.unique(hl, return_inverse=True)
        lhc = relabel(components(Kp_loop, lh))
        m_act = int(lhc.max()) + 1
        r_h3 = eval_corridor_partition(
            Kp_loop, f_p_loop, f_p_loop - gp_l, hp_l, bar_all, top100, lhc, f"Uber-H3 (res {res})", m_act, 0
        )
        corridor_loop_groups[f"Uber-H3 (res {res})__m={m_act}"] = {
            "beta1_KZ_mean": float(betti1(quotient(Kp_loop, lhc).d1, quotient(Kp_loop, lhc).d2)),
            "admissible_pct_mean": float(verify_zones_homology(Kp_loop, lhc)["euler_admissible_rate"]),
            "uncollapsed_features_mean": float(r_h3["Uncollapsed_Barriers"]),
            "uncollapsed_features_pct_mean": float(r_h3["Uncollapsed_Barriers_Pct"]),
            "uncollapsed_osm21_pct_mean": float(r_h3["Uncollapsed_OSM_Barriers_Pct"]),
            "grade_cordon_pct_mean": float(r_h3["Grade_Cordon_Pct"]),
            "spurious_harm_energy_mean": float(r_h3["Spurious_Harm_Energy"]),
            "cordon_harm_cosine_mean": float(r_h3["Cordon_Harm_Cosine"]),
            "grade_cordon_harm_cosine_mean": float(r_h3["Grade_Cordon_Harm_Cosine"]),
        }

    out = {
        "polygonization_and_selfloop_audits": city_poly_audits,
        "porto_k_loop": {
            "V": int(Kp_loop.V),
            "E": int(Kp_loop.E),
            "F": int(Kp_loop.F),
            "beta1": int(b1_p_loop),
            "beta1_bar": int(Kp_loop.b1_bar),
            "beta1_grade": int(Kp_loop.b1_grade),
            "flow_source": flow_source,
            "snapped_fixes_on_selfloops": int(snapped_loop_fixes) if snapped_loop_fixes is not None else None,
            "total_energy": float(te_p),
            "gradient_share_pct": round(100.0 * float(gp_l @ gp_l) / te_p, 2),
            "curl_share_pct": round(100.0 * float(cp_l @ cp_l) / te_p, 2),
            "harmonic_share_pct": round(100.0 * float(hp_l @ hp_l) / te_p, 2),
            "selfloop_harmonic_energy": float(np.sum(hp_l[p_lids] ** 2)),
            "zoning_and_corridor_sensitivity": corridor_loop_groups,
        },
        "melbourne_k_loop": {
            "V": int(Km_loop.V),
            "E": int(Km_loop.E),
            "F": int(Km_loop.F),
            "beta1": int(Km_loop.b1),
            "beta1_bar": int(Km_loop.b1_bar),
            "beta1_grade": int(Km_loop.b1_grade),
            "harmonic_share_pct": round(100.0 * float(hm_l @ hm_l) / te_m, 2),
            "selfloop_harmonic_energy": float(np.sum(hm_l[m_lids] ** 2)),
        },
    }

    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved CW & self-loop sensitivity audit -> {out_path}")
    print(json.dumps(out["porto_k_loop"]["zoning_and_corridor_sensitivity"], indent=2))
    return out


if __name__ == "__main__":
    run_audit()

