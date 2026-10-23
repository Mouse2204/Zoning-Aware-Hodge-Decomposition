"""
scripts/prepare_porto.py - Real-World Experiment on Porto Taxi Trajectories & Road Complex.
Extracts the planar cell complex from OpenStreetMap and map-matches empirical taxi trips.
"""
import sys
import os
import json
import time
import csv
import numpy as np
import scipy.sparse as sp
import osmnx as ox
import pandas as pd
from shapely.geometry import LineString
from shapely.ops import polygonize
from scipy.spatial import KDTree

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.complex import Complex, betti1
from src.quotient import quotient, voronoi_zoning, relabel, zones_contractible
from src.hodge import hodge
from src.certificates import compute_certificates


def build_porto_complex(graph_path="data/processed/porto_graph.graphml"):
    """
    Constructs a 2D planar cell complex from the OSMnx Porto road network.
    """
    print(f"Loading OSMnx graph from {graph_path}...", flush=True)
    G = ox.load_graphml(graph_path)
    
    node_list = list(G.nodes)
    node_idx = {n: i for i, n in enumerate(node_list)}
    coords = np.array([(G.nodes[n]['y'], G.nodes[n]['x']) for n in node_list])  # lat, lon
    V = len(node_list)
    
    edge_dict = {}
    edges = []
    lines = []
    edge_lookup = {}
    
    for u, v, k, d in G.edges(keys=True, data=True):
        if u == v:
            continue
        e_sorted = tuple(sorted((u, v)))
        if e_sorted not in edge_dict:
            e_idx = len(edges)
            edge_dict[e_sorted] = e_idx
            edges.append((node_idx[u], node_idx[v]))
            p1 = (round(G.nodes[u]['x'], 7), round(G.nodes[u]['y'], 7))  # lon, lat
            p2 = (round(G.nodes[v]['x'], 7), round(G.nodes[v]['y'], 7))
            lines.append(LineString([p1, p2]))
            edge_lookup[(p1, p2)] = (e_idx, 1)
            edge_lookup[(p2, p1)] = (e_idx, -1)
            
    E = len(edges)
    ev = np.array(edges)
    print(f"Planar graph: |V|={V}, |E|={E}", flush=True)
    
    # Boundary d1: V x E
    d1 = sp.coo_matrix(
        (np.r_[np.ones(E), -np.ones(E)], (np.r_[ev[:, 1], ev[:, 0]], np.r_[np.arange(E), np.arange(E)])),
        shape=(V, E)
    ).tocsr()
    
    # Polygonize to find bounded 2-cells (faces)
    print("Polygonizing planar faces...", flush=True)
    t0 = time.time()
    polys = list(polygonize(lines))
    F = len(polys)
    print(f"Found {F} planar faces in {time.time()-t0:.2f}s", flush=True)
    
    # Fast O(1) d2 assembly
    frows, fcols, fvals = [], [], []
    for fi, poly in enumerate(polys):
        ext = list(poly.exterior.coords)
        for i in range(len(ext) - 1):
            pt1 = (round(ext[i][0], 7), round(ext[i][1], 7))
            pt2 = (round(ext[i + 1][0], 7), round(ext[i + 1][1], 7))
            if (pt1, pt2) in edge_lookup:
                ed_idx, sign = edge_lookup[(pt1, pt2)]
                frows.append(ed_idx)
                fcols.append(fi)
                fvals.append(sign)

    d2 = sp.coo_matrix((fvals, (frows, fcols)), shape=(E, F)).tocsr()
    prod_err = abs(d1 @ d2).max() if F > 0 else 0
    print(f"Boundary operator check d1 @ d2: max err = {prod_err}", flush=True)
    assert prod_err == 0, f"d1 @ d2 != 0, error = {prod_err}"
    
    K = Complex()
    K.V, K.E, K.F = V, E, F
    K.coords = coords
    K.edges = ev
    K.d1 = d1
    K.d2 = d2
    K.node_list = node_list
    K.G = G
    return K


def extract_empirical_flow(K, csv_path="data/raw/train.csv", max_trips=20000):
    """
    Extracts empirical edge flow vector f from Porto taxi trajectories.
    """
    print(f"Extracting empirical flows from {csv_path} (sampling {max_trips} trips)...", flush=True)
    t0 = time.time()
    df = pd.read_csv(csv_path, nrows=max_trips * 2, usecols=['POLYLINE'])
    
    f = np.zeros(K.E, dtype=float)
    matched_trips = 0
    
    # Build spatial index on edge midpoints
    edge_midpoints = np.zeros((K.E, 2))  # lat, lon
    edge_dirs = np.zeros((K.E, 2))       # dlat, dlon
    for e_idx, (u, v) in enumerate(K.edges):
        edge_midpoints[e_idx] = (K.coords[u] + K.coords[v]) / 2.0
        edge_dirs[e_idx] = K.coords[v] - K.coords[u]

    tree = KDTree(edge_midpoints)
    
    for poly_str in df['POLYLINE']:
        if not poly_str or poly_str == '[]':
            continue
        try:
            pts = json.loads(poly_str)
        except Exception:
            continue
        if len(pts) < 2:
            continue
            
        pts_arr = np.array(pts)  # lon, lat
        pts_latlon = pts_arr[:, [1, 0]]  # lat, lon
        
        # Query nearest edges for consecutive points
        dists, indices = tree.query(pts_latlon)
        valid_mask = dists < 0.005  # within ~500m
        valid_indices = indices[valid_mask]
        
        if len(valid_indices) >= 2:
            for i in range(len(valid_indices) - 1):
                e1 = valid_indices[i]
                e2 = valid_indices[i + 1]
                # Trajectory segment vector
                seg_dir = pts_latlon[i + 1] - pts_latlon[i]
                # Dot product with edge orientation
                dot = np.dot(seg_dir, edge_dirs[e1])
                sign = 1.0 if dot >= 0 else -1.0
                f[e1] += sign
            matched_trips += 1
            if matched_trips >= max_trips:
                break
                
    print(f"Matched {matched_trips} trips to network in {time.time()-t0:.2f}s", flush=True)
    print(f"Empirical flow: non-zero edges = {(f != 0).sum()} / {K.E}, ||f||^2 = {f @ f:.2f}", flush=True)
    return f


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
    b1 = betti1(K.d1, K.d2)
    print(f"Porto road complex Betti number: beta_1 = {b1} topological holes!", flush=True)
    
    f_real = extract_empirical_flow(K, csv_path, max_trips=20000)
    
    print("\nDecomposing empirical Porto flow via Hodge decomposition...", flush=True)
    g, c, h, phi = hodge(K.d1, K.d2, f_real)
    tot = float(f_real @ f_real)
    print(f"Total flow energy ||f||^2 = {tot:.2f}", flush=True)
    print(f"  Gradient share: {100*(g@g)/tot:.1f}%", flush=True)
    print(f"  Curl share:     {100*(c@c)/tot:.1f}%", flush=True)
    print(f"  Harmonic share: {100*(h@h)/tot:.2f}% (traffic circulating around Douro river & holes)", flush=True)
    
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
            is_contr, n_bad = zones_contractible(K, lab)
            b1Z = betti1(Q.d1, Q.d2)
            cert = compute_certificates(K, Q, flow_dict)
            
            row = {
                "type": "Voronoi", "m": Q.m, "trial": trial,
                "contractible": int(is_contr), "nbad": n_bad, "beta1Z": b1Z,
                "Ecross": cert["Ecross"], "EZ": cert["EZ"], "Delta": cert["Delta"],
                "lower": cert["lower"], "leakE": cert["leakE"],
                "leak_over_Delta": cert["leakE"] / max(cert["Delta"], 1e-6),
                "ok_up": cert["checks"]["ok_up"],
                "ok_lo": cert["checks"]["ok_lo"],
                "ok_leak": cert["checks"]["ok_leak"],
                "ok_hdiff": cert["checks"]["ok_hdiff"]
            }
            results.append(row)
            print(f"  [Voronoi m={m}] EZ/Ecross={cert['EZ']/cert['Ecross']:.2f}, Contr={is_contr}, leak/Delta={row['leak_over_Delta']:.3f}, All OK={row['ok_leak'] and row['ok_up']}", flush=True)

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
        is_contr, n_bad = zones_contractible(K, lab_h3_conn)
        b1Z = betti1(Q.d1, Q.d2)
        cert = compute_certificates(K, Q, flow_dict)
        row = {
            "type": f"H3-res{res}", "m": Q.m, "trial": 0,
            "contractible": int(is_contr), "nbad": n_bad, "beta1Z": b1Z,
            "Ecross": cert["Ecross"], "EZ": cert["EZ"], "Delta": cert["Delta"],
            "lower": cert["lower"], "leakE": cert["leakE"],
            "leak_over_Delta": cert["leakE"] / max(cert["Delta"], 1e-6),
            "ok_up": cert["checks"]["ok_up"],
            "ok_lo": cert["checks"]["ok_lo"],
            "ok_leak": cert["checks"]["ok_leak"],
            "ok_hdiff": cert["checks"]["ok_hdiff"]
        }
        results.append(row)
        print(f"  [Uber H3 res={res}, m={Q.m}] EZ/Ecross={cert['EZ']/cert['Ecross']:.2f}, Contr={is_contr}, leak/Delta={row['leak_over_Delta']:.3f}, All OK={row['ok_leak'] and row['ok_up']}", flush=True)

    out_csv = os.path.join(ROOT_DIR, "results/porto_real_results.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
        
    print(f"\nSaved real-world Porto experimental validation to {out_csv}!", flush=True)


if __name__ == "__main__":
    run_porto_experiments()
