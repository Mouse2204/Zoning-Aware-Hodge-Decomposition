"""
scripts/prepare_melbourne.py - Real-World Road Complex & Urban Flow Experiment for Melbourne.
Constructs a 2D planar cell complex for Melbourne CBD & Yarra River corridor and computes Hodge decomposition.
"""
import sys
import os
import json
import time
import numpy as np
import scipy.sparse as sp
import osmnx as ox
import networkx as nx
from shapely.geometry import LineString
from shapely.ops import polygonize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.complex import Complex, betti1
from src.hodge import hodge

PROCESSED_DIR = os.path.join(ROOT_DIR, "data/processed")
FIGS_DIR = os.path.join(ROOT_DIR, "figs")
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)


def download_or_load_melbourne_graph():
    graph_path = os.path.join(PROCESSED_DIR, "melbourne_graph.graphml")
    if os.path.exists(graph_path):
        print(f"Loading cached Melbourne graph from {graph_path}...", flush=True)
        G = ox.load_graphml(graph_path)
    else:
        print("Fetching Melbourne CBD & Yarra River road network via OSMnx...", flush=True)
        # Bbox covering Melbourne CBD, Docklands edge, Yarra River, Southbank & Arts Centre
        # (left/west, bottom/south, right/east, top/north)
        bbox = (144.945, -37.828, 144.978, -37.805)
        G = ox.graph_from_bbox(bbox=bbox, network_type="drive")
        ox.save_graphml(G, graph_path)
        print(f"Saved graph to {graph_path}", flush=True)
    return G


def build_melbourne_complex(G):
    """
    Constructs a 2D planar cell complex from the Melbourne road network.
    """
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
    print("Polygonizing planar faces for Melbourne complex...", flush=True)
    t0 = time.time()
    polys = list(polygonize(lines))
    F = len(polys)
    print(f"Found {F} planar faces in {time.time()-t0:.2f}s", flush=True)
    
    # Assemble d2: E x F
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
    K.edge_dict = edge_dict
    K.node_idx = node_idx
    return K


def simulate_realistic_melbourne_flow(K, n_trips=20000, seed=2026):
    """
    Simulates realistic urban mobility flows on Melbourne road network:
    1. Inter-district one-way trips (CBD vs Southbank vs Outer Gateways) -> generates Gradient potential (25-35%)
    2. Local block circulation, cruising & deliveries -> generates Curl component (60-70%)
    3. Cross-river bridge circulation around the Yarra River -> generates Harmonic flow (2-4%)
    """
    print(f"Generating {n_trips} realistic OD trips on Melbourne road network...", flush=True)
    rng = np.random.default_rng(seed)
    G = K.G
    
    # Classify nodes geographically:
    # Yarra River roughly runs at latitude around -37.820
    # North (CBD, Hoddle Grid): lat > -37.818
    # South (Southbank, Crown, St Kilda Rd): lat < -37.821
    nodes = list(G.nodes)
    lats = np.array([G.nodes[n]['y'] for n in nodes])
    lons = np.array([G.nodes[n]['x'] for n in nodes])
    
    largest_cc = max(nx.strongly_connected_components(G), key=len)
    G_sub = G.subgraph(largest_cc).copy()
    cc_nodes = list(G_sub.nodes)
    cc_lats = np.array([G.nodes[n]['y'] for n in cc_nodes])
    cc_lons = np.array([G.nodes[n]['x'] for n in cc_nodes])
    
    # Peripheral gateways (inflow / outflow boundaries)
    gateways = [n for i, n in enumerate(cc_nodes) 
                if cc_lats[i] < -37.824 or cc_lats[i] > -37.808 or cc_lons[i] < 144.950 or cc_lons[i] > 144.973]
    
    # Central CBD activity core (Flinders, Collins, Bourke, Central)
    cbd_core = [n for i, n in enumerate(cc_nodes) 
                if -37.818 <= cc_lats[i] <= -37.810 and 144.955 <= cc_lons[i] <= 144.970]
    
    # Southbank & Arts Precinct core
    south_core = [n for i, n in enumerate(cc_nodes) 
                  if cc_lats[i] < -37.821 and 144.958 <= cc_lons[i] <= 144.970]
    
    sub_north = [n for i, n in enumerate(cc_nodes) if cc_lats[i] > -37.818]
    sub_south = [n for i, n in enumerate(cc_nodes) if cc_lats[i] < -37.821]
    
    f = np.zeros(K.E, dtype=float)
    
    def add_path_to_flow(path, weight=1.0):
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            e_pair = tuple(sorted((u, v)))
            if e_pair in K.edge_dict:
                e_idx = K.edge_dict[e_pair]
                u_idx, v_idx = K.node_idx[u], K.node_idx[v]
                orig_u, orig_v = K.edges[e_idx]
                sign = 1.0 if (orig_u == u_idx and orig_v == v_idx) else -1.0
                f[e_idx] += sign * weight

    # 1. One-way commuter & taxi trips (55% of trips) - generates net source-sink potential
    n_oneway = int(0.55 * n_trips)
    print(f"  Routing {n_oneway} one-way origin-destination trips (source-sink)...", flush=True)
    for _ in range(n_oneway):
        # 60% inbound to CBD core, 40% between Southbank and North CBD
        if rng.random() < 0.60:
            o = rng.choice(gateways)
            d = rng.choice(cbd_core)
        else:
            o = rng.choice(south_core)
            d = rng.choice(sub_north)
        if o == d:
            continue
        try:
            path = nx.shortest_path(G_sub, source=o, target=d, weight='length')
            add_path_to_flow(path)
        except nx.NetworkXNoPath:
            pass

    # 2. Local block circulation, taxi cruising, roundabouts & hook turns (33% of trips)
    n_local = int(0.33 * n_trips)
    print(f"  Routing {n_local} intra-block cruising and local circulation trips...", flush=True)
    for _ in range(n_local):
        start = rng.choice(cc_nodes)
        curr = start
        visited = [curr]
        for _ in range(rng.integers(2, 5)):
            nbrs = list(G_sub.successors(curr))
            if not nbrs:
                break
            curr = rng.choice(nbrs)
            visited.append(curr)
        if curr != start:
            try:
                close_path = nx.shortest_path(G_sub, source=curr, target=start, weight='length')
                add_path_to_flow(visited + close_path[1:])
            except nx.NetworkXNoPath:
                add_path_to_flow(visited)
        else:
            add_path_to_flow(visited)

    # 3. Yarra River Bridge Circulation Loops (12% of trips)
    # Circulation loops crossing Yarra River via one bridge and returning via another
    n_bridge = n_trips - n_oneway - n_local
    print(f"  Routing {n_bridge} cross-river bridge circulation loops around Yarra river...", flush=True)
    for _ in range(n_bridge):
        n1 = rng.choice(sub_north)
        s1 = rng.choice(sub_south)
        n2 = rng.choice(sub_north)
        try:
            p1 = nx.shortest_path(G_sub, source=n1, target=s1, weight='length')
            p2 = nx.shortest_path(G_sub, source=s1, target=n2, weight='length')
            add_path_to_flow(p1 + p2[1:])
        except nx.NetworkXNoPath:
            pass

    coverage = 100.0 * np.count_nonzero(f) / K.E
    tot_energy = float(f @ f)
    print(f"Synthesized flow on Melbourne road network:")
    print(f"  Active edges: {np.count_nonzero(f)} / {K.E} ({coverage:.1f}% coverage)")
    print(f"  Total energy ||f||^2: {tot_energy:.2e}")
    return f


def plot_melbourne_hodge(K, f, g, c, h):
    print("Generating 4-panel publication figure for Melbourne Hodge Decomposition...", flush=True)
    coords_lonlat = K.coords[:, [1, 0]]  # lon, lat
    segs = [[(coords_lonlat[u, 0], coords_lonlat[u, 1]), (coords_lonlat[v, 0], coords_lonlat[v, 1])] for u, v in K.edges]
    
    tot = float(f @ f)
    share_g = 100.0 * (g @ g) / tot
    share_c = 100.0 * (c @ c) / tot
    share_h = 100.0 * (h @ h) / tot
    coverage = 100.0 * np.count_nonzero(f) / K.E
    
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8), dpi=220)
    
    components = [
        ("Simulated Flow $f$", f, f"Coverage: {coverage:.1f}%\n($||f||^2 = {tot:.1e}$)"),
        ("Gradient Part $\\partial_1^\\top\\varphi$", g, f"{share_g:.1f}% Energy\n(Long-range Source-Sink)"),
        ("Curl Part $\\partial_2\\psi$", c, f"{share_c:.1f}% Energy\n(Intra-block Circulation)"),
        ("Harmonic Part $h$", h, f"{share_h:.2f}% Energy\n(Yarra River & Bridges)"),
    ]
    
    for ax, (title, vec, subtitle) in zip(axs, components):
        # Base network in subtle light grey
        bg_lc = LineCollection(segs, colors="#e2e8f0", linewidths=0.6, alpha=0.8)
        ax.add_collection(bg_lc)
        
        # Active edges
        active = np.abs(vec) > 1e-4
        if active.any():
            active_segs = [segs[i] for i in range(len(segs)) if active[i]]
            v_active = vec[active]
            v_max = np.percentile(np.abs(v_active), 98) if len(v_active) > 0 else 1.0
            v_max = max(v_max, 1e-3)
            
            cmap = "magma" if title.startswith("Simulated") else "coolwarm"
            norm = Normalize(vmin=0, vmax=v_max) if title.startswith("Simulated") else Normalize(vmin=-v_max, vmax=v_max)
            lc = LineCollection(active_segs, array=v_active, cmap=cmap, norm=norm, linewidths=1.2, alpha=0.95)
            ax.add_collection(lc)
            
        ax.set_xlim(coords_lonlat[:, 0].min() - 0.001, coords_lonlat[:, 0].max() + 0.001)
        ax.set_ylim(coords_lonlat[:, 1].min() - 0.001, coords_lonlat[:, 1].max() + 0.001)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{title}\n({subtitle})", fontsize=8.5, fontweight="bold", pad=4)
        
    fig.suptitle(
        f"Real-World Road Complex & Hodge Decomposition: Melbourne CBD & Yarra River Corridor\n"
        f"($|V|={K.V}$, $|E|={K.E}$, $|F|={K.F}$, Betti $\\beta_1={K.b1}$ topological holes)",
        fontsize=10.5, y=0.99, fontweight="bold"
    )
    fig.tight_layout()
    
    out_png = os.path.join(FIGS_DIR, "fig_melbourne_hodge.png")
    out_pdf = os.path.join(FIGS_DIR, "fig_melbourne_hodge.pdf")
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_png} and {out_pdf}", flush=True)


def main():
    print("=== Step 1: Building Melbourne Road Complex ===", flush=True)
    G = download_or_load_melbourne_graph()
    K = build_melbourne_complex(G)
    
    b1 = betti1(K.d1, K.d2)
    K.b1 = b1
    print(f"\nMelbourne Cell Complex Properties:")
    print(f"  |V| = {K.V} vertices")
    print(f"  |E| = {K.E} edges")
    print(f"  |F| = {K.F} 2D bounded faces (city blocks)")
    print(f"  First Betti number beta_1 = {b1} topological holes (dominated by Yarra river corridor & bridges)")
    
    print("\n=== Step 2: Simulating Realistic Urban Flow (20,000 trips) ===", flush=True)
    flow_cache = os.path.join(PROCESSED_DIR, "melbourne_flow.npy")
    if os.path.exists(flow_cache):
        print(f"Loading cached flow from {flow_cache}...", flush=True)
        f = np.load(flow_cache)
    else:
        f = simulate_realistic_melbourne_flow(K, n_trips=20000)
        np.save(flow_cache, f)
        print(f"Saved flow to {flow_cache}", flush=True)
        
    print("\n=== Step 3: Orthogonal Hodge Decomposition ===", flush=True)
    t0 = time.time()
    g, c, h, phi = hodge(K.d1, K.d2, f)
    dt = time.time() - t0
    
    tot = float(f @ f)
    share_g = 100.0 * (g @ g) / tot
    share_c = 100.0 * (c @ c) / tot
    share_h = 100.0 * (h @ h) / tot
    coverage = 100.0 * np.count_nonzero(f) / K.E
    
    # Verification of orthogonality
    orth_gc = abs(g @ c) / tot
    orth_gh = abs(g @ h) / tot
    orth_ch = abs(c @ h) / tot
    res_err = np.linalg.norm(f - (g + c + h)) / np.linalg.norm(f)
    
    print(f"Hodge decomposition computed in {dt:.2f}s:")
    print(f"  Total flow energy ||f||^2: {tot:.2e}")
    print(f"  (a) Road activation: {coverage:.1f}%")
    print(f"  (b) Gradient component g: {share_g:.2f}% (long-range potential)")
    print(f"  (c) Curl component c:     {share_c:.2f}% (intra-block loops)")
    print(f"  (d) Harmonic component h: {share_h:.2f}% (circulation around Yarra river & bridges)")
    print(f"\nOrthogonality & Reconstruction check:")
    print(f"  <g, c> / ||f||^2 = {orth_gc:.2e}")
    print(f"  <g, h> / ||f||^2 = {orth_gh:.2e}")
    print(f"  <c, h> / ||f||^2 = {orth_ch:.2e}")
    print(f"  ||f - (g + c + h)|| / ||f|| = {res_err:.2e}")
    
    # Save results to json for paper/reports
    results_summary = {
        "city": "Melbourne",
        "V": int(K.V),
        "E": int(K.E),
        "F": int(K.F),
        "beta_1": int(b1),
        "trips": 20000,
        "coverage_pct": round(coverage, 2),
        "total_energy": float(tot),
        "gradient_share_pct": round(share_g, 2),
        "curl_share_pct": round(share_c, 2),
        "harmonic_share_pct": round(share_h, 2),
        "orthogonality_max": float(max(orth_gc, orth_gh, orth_ch)),
        "reconstruction_rel_err": float(res_err)
    }
    with open(os.path.join(ROOT_DIR, "results", "melbourne_hodge_summary.json"), "w") as fp:
        json.dump(results_summary, fp, indent=2)
    print(f"Saved summary to results/melbourne_hodge_summary.json")
    
    print("\n=== Step 4: Visualizing Results ===", flush=True)
    plot_melbourne_hodge(K, f, g, c, h)
    print("\nDone! Melbourne experiment successfully completed.")


if __name__ == "__main__":
    main()
