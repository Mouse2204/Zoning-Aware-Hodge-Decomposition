"""
scripts/run_porto_corridor_analysis.py
Evaluates empirical urban-corridor distortion across passive (Graph-Voronoi, Uber H3),
attribute-only (Classical AZP), and topology-aware (TopAZP) partitions on Porto taxi
GPS trajectories at m in {50, 100} using the exact same seeds as Table 7.
Outputs results/porto_corridor_distortion.csv and results/porto_corridor_summary.json.
"""
import json
import os
import sys

import h3
import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import KDTree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.prepare_porto import build_porto_complex
from src.complex import components
from src.hodge import hodge
from src.quotient import quotient, relabel, voronoi_zoning
from src.topazp import ClassicalAZPOptimizer, TopAZPOptimizer

DATA_DIR = os.path.join(ROOT_DIR, "data/processed")
CLEAN_FLOW_PATH = os.path.join(DATA_DIR, "porto_flow_mixed_grade_clean.npy")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def extract_named_corridors(K, f, h, top_n=12):
    """Summarizes top harmonic street links and grade-separated bridges/tunnels."""
    edge_meta = []
    for u, v, k, d in K.Gu.edges(keys=True, data=True):
        if u == v:
            continue
        nm = d.get("name", "")
        if isinstance(nm, list):
            nm = "/".join(str(x) for x in nm)
        hw = d.get("highway", "")
        if isinstance(hw, list):
            hw = "/".join(str(x) for x in hw)
        edge_meta.append((str(nm), str(hw), bool(K.is_bridge[len(edge_meta)]), bool(K.is_tunnel[len(edge_meta)])))

    top_links = []
    for i in np.argsort(-np.abs(h))[:top_n]:
        nm, hw, br, tu = edge_meta[int(i)]
        top_links.append({
            "eid": int(i),
            "name": nm or "(unnamed)",
            "highway": hw,
            "is_bridge": br,
            "is_tunnel": tu,
            "abs_h": round(float(abs(h[i])), 2),
            "abs_f": round(float(abs(f[i])), 2),
        })

    bt_groups = {}
    for i, (nm, hw, br, tu) in enumerate(edge_meta):
        if K.is_grade[i]:
            key = (nm or "(unnamed)", br, tu, hw)
            bt_groups.setdefault(key, []).append((i, float(f[i]), float(h[i])))
    top_grade = []
    for key, lst in sorted(bt_groups.items(), key=lambda kv: -sum(x[2] ** 2 for x in kv[1]))[:top_n]:
        top_grade.append({
            "name": key[0],
            "is_bridge": key[1],
            "is_tunnel": key[2],
            "highway": key[3],
            "n_links": int(len(lst)),
            "harmonic_energy": round(float(sum(x[2] ** 2 for x in lst)), 1),
            "flow_energy": round(float(sum(x[1] ** 2 for x in lst)), 1),
        })
    return top_links, top_grade


def build_barrier_edge_sets(K):
    """Collects perimeter edge sets for each excluded barrier/annular hole in K."""
    seg_map = {}
    for eid, ls in enumerate(K.edge_geoms_ll):
        pts = [(round(float(x), 7), round(float(y), 7)) for x, y in ls.coords]
        for si in range(len(pts) - 1):
            seg_map[(pts[si], pts[si + 1])] = eid
            seg_map[(pts[si + 1], pts[si])] = eid

    bar_polys_eids = []
    for ex in K.excluded_items:
        ext = [(round(float(x), 7), round(float(y), 7)) for x, y in ex["poly"].exterior.coords]
        eids = sorted({seg_map[(ext[i], ext[i + 1])] for i in range(len(ext) - 1) if (ext[i], ext[i + 1]) in seg_map})
        if eids:
            bar_polys_eids.append((ex["barrier_class"], float(ex["area_ha"]), eids))
    return bar_polys_eids


def eval_corridor_partition(K, f, z, h, bar_polys_eids, top100_h_mask, lab, method, scale_m, trial):
    """Evaluates urban corridor preservation and spurious phantom harmonic energy."""
    lab = relabel(lab)
    Q = quotient(K, lab)
    P1f = Q.P1 @ f
    P1z = Q.P1 @ z
    P1h = Q.P1 @ h

    _, _, hZ_tot, _ = hodge(Q.d1, Q.d2, P1f)
    _, _, hZ_true, _ = hodge(Q.d1, Q.d2, P1z)
    h_spurious = hZ_tot - hZ_true  # = Pi_h^Z ell

    n_bar_total = len(bar_polys_eids)
    bar_intact = sum(
        1
        for _, _, eids in bar_polys_eids
        if len({int(lab[K.edges[e, 0]]) for e in eids} | {int(lab[K.edges[e, 1]]) for e in eids}) >= 2
    )
    bar_intact_pct = 100.0 * bar_intact / max(n_bar_total, 1)

    osm_polys_eids = [(c, a, eids) for c, a, eids in bar_polys_eids if c != "annular"]
    n_osm_total = len(osm_polys_eids)
    osm_intact = sum(
        1
        for _, _, eids in osm_polys_eids
        if len({int(lab[K.edges[e, 0]]) for e in eids} | {int(lab[K.edges[e, 1]]) for e in eids}) >= 2
    )
    osm_intact_pct = 100.0 * osm_intact / max(n_osm_total, 1)

    grade_cordon_count = int(K.is_grade[Q.ce].sum())
    grade_cordon_pct = 100.0 * grade_cordon_count / max(int(K.is_grade.sum()), 1)

    top100_energy_total = max(float((h[top100_h_mask] ** 2).sum()), 1e-12)
    top100_cordon_pct = 100.0 * float((h[Q.ce][top100_h_mask[Q.ce]] ** 2).sum()) / top100_energy_total

    spur_energy = float(h_spurious @ h_spurious)
    hZ_energy = float(hZ_tot @ hZ_tot)
    spur_share_pct = 100.0 * float(np.linalg.norm(h_spurious) / max(np.linalg.norm(hZ_tot), 1e-12))

    cos_h = float((hZ_tot @ P1h) / (max(np.linalg.norm(hZ_tot), 1e-12) * max(np.linalg.norm(P1h), 1e-12)))
    gr_mask_Z = K.is_grade[Q.ce]
    if gr_mask_Z.sum() > 0:
        cos_gr = float(
            (hZ_tot[gr_mask_Z] @ P1h[gr_mask_Z])
            / (max(np.linalg.norm(hZ_tot[gr_mask_Z]), 1e-12) * max(np.linalg.norm(P1h[gr_mask_Z]), 1e-12))
        )
    else:
        cos_gr = 0.0

    return {
        "Method": method,
        "Scale_m": int(scale_m),
        "Actual_m": int(Q.m),
        "Trial": int(trial),
        "Uncollapsed_Barriers": int(bar_intact),
        "Total_Barriers": int(n_bar_total),
        "Uncollapsed_Barriers_Pct": float(bar_intact_pct),
        "Uncollapsed_OSM_Barriers": int(osm_intact),
        "Total_OSM_Barriers": int(n_osm_total),
        "Uncollapsed_OSM_Barriers_Pct": float(osm_intact_pct),
        "Grade_Cordon_Links": int(grade_cordon_count),
        "Grade_Cordon_Pct": float(grade_cordon_pct),
        "Top100_Harm_Cordon_Pct": float(top100_cordon_pct),
        "Spurious_Harm_Energy": float(spur_energy),
        "Coarse_Harm_Energy": float(hZ_energy),
        "Spurious_Harm_Norm_Ratio_Pct": float(spur_share_pct),
        "Cordon_Harm_Cosine": float(cos_h),
        "Grade_Cordon_Harm_Cosine": float(cos_gr),
    }


def extract_flow_without_mixed_grade_ambiguity(
    K,
    csv_path=os.path.join(ROOT_DIR, "data/raw/train.csv"),
    cache_path=CLEAN_FLOW_PATH,
    max_trips=20000,
    snap_radius_m=500.0,
):
    """
    Rebuilds Porto link flow excluding originating steps whose 2D midpoint snap has a
    mixed-elevation (ground vs. grade-separated) near-tie:
    d2 - d1 <= 15 m or d2 <= 1.25 * d1.
    Uses packaged data/processed/porto_flow_mixed_grade_clean.npy when data/raw/train.csv is absent.
    """
    if not os.path.exists(csv_path):
        if cache_path and os.path.exists(cache_path):
            print(
                f"Raw Porto CSV not found at {csv_path}; loading packaged mixed-grade-clean flow from {cache_path}. "
                "Place UCI ECML/PKDD 2015 train.csv at data/raw/train.csv to recompute from raw GPS.",
                flush=True,
            )
            return np.load(cache_path)
        raise FileNotFoundError(
            f"Missing both raw Porto CSV ({csv_path}) and cached array ({cache_path}). "
            "Download train.csv from https://doi.org/10.24432/C55W25 and place at data/raw/train.csv."
        )

    df_raw = pd.read_csv(csv_path, nrows=max_trips * 2, usecols=["MISSING_DATA", "POLYLINE"])
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True)
    tree = KDTree(K.edge_midpoints_metric)
    f_clean = np.zeros(K.E, dtype=float)
    matched = 0
    for miss_flag, poly_str in zip(df_raw["MISSING_DATA"], df_raw["POLYLINE"]):
        if bool(miss_flag) or not poly_str or poly_str == "[]":
            continue
        try:
            pts = json.loads(poly_str)
        except Exception:
            continue
        if len(pts) < 2:
            continue
        pts_arr = np.asarray(pts, dtype=float)
        px, py = transformer.transform(pts_arr[:, 0], pts_arr[:, 1])
        xy = np.column_stack([px, py])
        d2_arr, idx2_arr = tree.query(xy, k=2)
        valid = d2_arr[:, 0] <= snap_radius_m
        if valid.sum() < 2:
            continue
        xy_v = xy[valid]
        d1 = d2_arr[valid, 0]
        d2 = d2_arr[valid, 1]
        e1 = idx2_arr[valid, 0]
        e2 = idx2_arr[valid, 1]
        mixed_ambig = (K.is_grade[e1] != K.is_grade[e2]) & (
            ((d2 - d1) <= 15.0) | (d2 <= 1.25 * np.maximum(d1, 1e-9))
        )
        for i in range(len(e1) - 1):
            if mixed_ambig[i]:
                continue
            ei = int(e1[i])
            dot = float(np.dot(xy_v[i + 1] - xy_v[i], K.edge_unit_dirs_metric[ei]))
            if dot > 0.0:
                f_clean[ei] += 1.0
            elif dot < 0.0:
                f_clean[ei] -= 1.0
        matched += 1
        if matched >= max_trips:
            break
    if cache_path:
        np.save(cache_path, f_clean)
        print(f"Saved mixed-grade-clean flow -> {cache_path}", flush=True)
    return f_clean


def main():
    K = build_porto_complex(os.path.join(DATA_DIR, "porto_graph.graphml"))
    f = np.load(os.path.join(DATA_DIR, "porto_flow.npy"))
    g, c, h, phi = hodge(K.d1, K.d2, f)
    z = f - g
    fl = {"f": f, "g": g, "c": c, "h": h, "phi": phi, "z": z}

    top_links, top_grade = extract_named_corridors(K, f, h, top_n=12)
    bar_polys_eids = build_barrier_edge_sets(K)
    top100_h_mask = np.zeros(K.E, dtype=bool)
    top100_h_mask[np.argsort(-np.abs(h))[:100]] = True

    rows = []
    partitions = []
    for m in [50, 100]:
        # Graph-Voronoi with exact RNG state matching Table 7
        rng_v = np.random.default_rng(2026)
        prev = [10, 25] if m == 50 else [10, 25, 50]
        for pm in prev:
            for _ in range(5):
                voronoi_zoning(K, pm, rng_v)
        for tr in range(5):
            lv = relabel(voronoi_zoning(K, m, rng_v))
            partitions.append(("Graph-Voronoi", m, tr, lv))
            rows.append(eval_corridor_partition(K, f, z, h, bar_polys_eids, top100_h_mask, lv, "Graph-Voronoi", m, tr))

        # Classical AZP
        azp = ClassicalAZPOptimizer(K, f, m_target=m, lambda_bal=0.05, flow_dict=fl)
        for tr in range(5):
            s = 1000 + m + tr
            np.random.seed(s)
            la = azp.optimize(azp.initialize_seeds(np.random.default_rng(s)), max_iter=120, temp_init=5e-4, cooling=0.96, verbose=False)
            partitions.append(("Classical AZP", m, tr, la))
            rows.append(eval_corridor_partition(K, f, z, h, bar_polys_eids, top100_h_mask, la, "Classical AZP", m, tr))

        # TopAZP
        top = TopAZPOptimizer(K, f, m_target=m, lambda_bal=0.05, mu_topo=0.05, hard_gate=True, flow_dict=fl)
        for tr in range(5):
            s = 1000 + m + tr
            np.random.seed(s)
            lt = top.optimize(top.initialize_seeds(np.random.default_rng(s)), max_iter=120, temp_init=5e-4, cooling=0.96, verbose=False)
            partitions.append(("TopAZP (Ours)", m, tr, lt))
            rows.append(eval_corridor_partition(K, f, z, h, bar_polys_eids, top100_h_mask, lt, "TopAZP (Ours)", m, tr))

    for res in [7, 8]:
        hl = [h3.latlng_to_cell(lat, lon, res) for lat, lon in K.coords]
        _, lh = np.unique(hl, return_inverse=True)
        lhc = relabel(components(K, lh))
        m_act = int(lhc.max()) + 1
        partitions.append((f"Uber-H3 (res {res})", m_act, 0, lhc))
        rows.append(eval_corridor_partition(K, f, z, h, bar_polys_eids, top100_h_mask, lhc, f"Uber-H3 (res {res})", m_act, 0))

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "porto_corridor_distortion.csv")
    df.to_csv(out_csv, index=False)

    summary_groups = {}
    metrics = [
        "Uncollapsed_Barriers",
        "Uncollapsed_Barriers_Pct",
        "Uncollapsed_OSM_Barriers",
        "Uncollapsed_OSM_Barriers_Pct",
        "Grade_Cordon_Pct",
        "Top100_Harm_Cordon_Pct",
        "Spurious_Harm_Energy",
        "Cordon_Harm_Cosine",
        "Grade_Cordon_Harm_Cosine",
    ]
    print("\n=== PORTO CORRIDOR DISTORTION SUMMARY ===")
    for (method, m), grp in df.groupby(["Method", "Scale_m"], sort=False):
        key = f"{method}__m={m}"
        entry = {"Method": method, "Scale_m": int(m), "n_trials": int(len(grp))}
        for col in metrics:
            vals = grp[col].to_numpy(dtype=float)
            entry[f"{col}_mean"] = float(np.mean(vals))
            entry[f"{col}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_groups[key] = entry
        print(
            f"{method:15s} m={m:3d} | Feat={entry['Uncollapsed_Barriers_mean']:.1f}/25 ({entry['Uncollapsed_Barriers_Pct_mean']:.1f}%) "
            f"| OSM21={entry['Uncollapsed_OSM_Barriers_mean']:.1f}/21 ({entry['Uncollapsed_OSM_Barriers_Pct_mean']:.1f}%) "
            f"| GradeCordon={entry['Grade_Cordon_Pct_mean']:.1f}+/-{entry['Grade_Cordon_Pct_sd']:.1f}% "
            f"| Top100={entry['Top100_Harm_Cordon_Pct_mean']:.1f}+/-{entry['Top100_Harm_Cordon_Pct_sd']:.1f}% "
            f"| SpurE={entry['Spurious_Harm_Energy_mean']/1e6:.2f}+/-{entry['Spurious_Harm_Energy_sd']/1e6:.2f}M "
            f"| cosH={entry['Cordon_Harm_Cosine_mean']:.3f}+/-{entry['Cordon_Harm_Cosine_sd']:.3f} "
            f"| cosGr={entry['Grade_Cordon_Harm_Cosine_mean']:.3f}+/-{entry['Grade_Cordon_Harm_Cosine_sd']:.3f}"
        )

    f_clean = extract_flow_without_mixed_grade_ambiguity(K)
    g_c, _, h_c, _ = hodge(K.d1, K.d2, f_clean)
    z_c = f_clean - g_c
    top100_c = np.zeros(K.E, dtype=bool)
    top100_c[np.argsort(-np.abs(h_c))[:100]] = True
    rows_clean = [
        eval_corridor_partition(K, f_clean, z_c, h_c, bar_polys_eids, top100_c, lab, method, m, tr)
        for method, m, tr, lab in partitions
    ]
    df_clean = pd.DataFrame(rows_clean)
    clean_groups = {}
    for (method, m), grp in df_clean.groupby(["Method", "Scale_m"], sort=False):
        key = f"{method}__m={m}"
        entry = {"Method": method, "Scale_m": int(m), "n_trials": int(len(grp))}
        for col in metrics:
            vals = grp[col].to_numpy(dtype=float)
            entry[f"{col}_mean"] = float(np.mean(vals))
            entry[f"{col}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        clean_groups[key] = entry

    out_json = os.path.join(RESULTS_DIR, "porto_corridor_summary.json")
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "n_barrier_holes": len(bar_polys_eids),
                "n_osm_barriers_only": sum(1 for c, _, _ in bar_polys_eids if c != "annular"),
                "top_harmonic_links": top_links,
                "top_grade_separated_corridors": top_grade,
                "groups": summary_groups,
                "mixed_grade_ambiguity_filtered_groups": clean_groups,
            },
            fp,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()

