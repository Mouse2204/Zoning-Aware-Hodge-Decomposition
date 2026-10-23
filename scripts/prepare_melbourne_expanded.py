"""
scripts/prepare_melbourne_expanded.py - Real-World Road Complex & Hodge Decomposition
for the complete Melbourne Metropolitan Area shown in the user's map (CBD, UniMelb, Docklands, Southbank, Botanic Gardens).
"""
import sys
import os
import json
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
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

from src.complex import Complex

PROCESSED_DIR = os.path.join(ROOT_DIR, "data/processed")
FIGS_DIR = os.path.join(ROOT_DIR, "figs")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FIGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def download_or_load_melbourne_expanded():
    graph_path = os.path.join(PROCESSED_DIR, "melbourne_expanded_graph.graphml")
    if os.path.exists(graph_path):
        print(f"Loading cached Melbourne expanded graph from {graph_path}...", flush=True)
        G = ox.load_graphml(graph_path)
    else:
        print("Downloading Melbourne expanded road network (CBD, Uni of Melbourne, Southbank, Botanic Gardens)...", flush=True)
        # Bounding box matching the user's screenshot exactly:
        # West: 144.925, South: -37.840, East: 144.995, North: -37.790
        bbox = (144.925, -37.840, 144.995, -37.790)
        G = ox.graph_from_bbox(bbox=bbox, network_type="drive")
        ox.save_graphml(G, graph_path)
        print(f"Saved graph to {graph_path}", flush=True)
    return G


def build_expanded_complex(G):
    """
    Constructs a 2D planar cell complex from the expanded road network.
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
    print("Polygonizing planar faces...", flush=True)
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
    
    # Compute topological components and Euler Betti number
    G_undir = nx.Graph()
    for u, v in edges:
        G_undir.add_edge(u, v)
    c = nx.number_connected_components(G_undir)
    b1 = E - V - F + c
    print(f"Topological properties: components c = {c}, Betti number beta_1 = {b1} topological holes!", flush=True)
    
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
    K.b1 = b1
    return K


def simulate_realistic_expanded_flow(K, n_trips=20000, seed=2026):
    """
    Simulates realistic urban mobility flows on the expanded Melbourne network:
    1. Inter-district trips: Outer Gateways / Suburbs <-> CBD, Uni of Melbourne, Southbank, Carlton
    2. Local block circulation, cruising, and parking search across Hoddle Grid & suburban blocks
    3. Cross-river bridge circulation around the Yarra River and around Botanic Gardens / UniMelb
    """
    print(f"Generating {n_trips} realistic OD trips across expanded Melbourne...", flush=True)
    rng = np.random.default_rng(seed)
    G = K.G
    
    largest_cc = max(nx.strongly_connected_components(G), key=len)
    G_sub = G.subgraph(largest_cc).copy()
    cc_nodes = list(G_sub.nodes)
    cc_lats = np.array([G.nodes[n]['y'] for n in cc_nodes])
    cc_lons = np.array([G.nodes[n]['x'] for n in cc_nodes])
    
    # Landmark Hub 1: The University of Melbourne & Parkville Hospitals (lat: -37.802 to -37.794, lon: 144.955 to 144.966)
    unimelb_hub = [n for i, n in enumerate(cc_nodes) 
                   if -37.804 <= cc_lats[i] <= -37.794 and 144.954 <= cc_lons[i] <= 144.966]
    
    # Landmark Hub 2: Melbourne CBD Core (lat: -37.818 to -37.810, lon: 144.955 to 144.970)
    cbd_hub = [n for i, n in enumerate(cc_nodes) 
               if -37.818 <= cc_lats[i] <= -37.810 and 144.955 <= cc_lons[i] <= 144.970]
               
    # Landmark Hub 3: Southbank, Arts Centre & Crown (lat: -37.828 to -37.820, lon: 144.955 to 144.970)
    southbank_hub = [n for i, n in enumerate(cc_nodes) 
                     if -37.828 <= cc_lats[i] <= -37.820 and 144.955 <= cc_lons[i] <= 144.970]
                     
    # Landmark Hub 4: Docklands & West Melbourne (lon <= 144.950)
    docklands_hub = [n for i, n in enumerate(cc_nodes) if cc_lons[i] <= 144.950]
    
    # Landmark Hub 5: Carlton & Melbourne Museum (lat: -37.808 to -37.800, lon: 144.966 to 144.975)
    carlton_hub = [n for i, n in enumerate(cc_nodes) 
                   if -37.808 <= cc_lats[i] <= -37.800 and 144.966 <= cc_lons[i] <= 144.975]
                   
    # Peripheral Gateways (vehicles entering from outer highway corridors)
    gateways = [n for i, n in enumerate(cc_nodes) 
                if cc_lats[i] < -37.834 or cc_lats[i] > -37.795 or cc_lons[i] < 144.932 or cc_lons[i] > 144.988]

    # Geographic North vs South of Yarra River (Yarra ~ lat -37.820)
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

    # 1. Inter-district commuting & taxi OD trips (55% of trips) -> produces Gradient potential
    n_oneway = int(0.55 * n_trips)
    print(f"  Routing {n_oneway} inter-district one-way trips (gateways & hubs)...", flush=True)
    all_major_hubs = unimelb_hub + cbd_hub + southbank_hub + carlton_hub + docklands_hub
    for _ in range(n_oneway):
        p_type = rng.random()
        if p_type < 0.35:
            # Outer gateway -> CBD or UniMelb
            o = rng.choice(gateways)
            d = rng.choice(unimelb_hub if rng.random() < 0.4 else cbd_hub)
        elif p_type < 0.65:
            # South of Yarra -> North (CBD / UniMelb) or vice versa
            o = rng.choice(sub_south)
            d = rng.choice(sub_north)
        elif p_type < 0.85:
            # Between major activity hubs (UniMelb <-> CBD <-> Southbank <-> Docklands)
            o = rng.choice(all_major_hubs)
            d = rng.choice(all_major_hubs)
        else:
            o = rng.choice(cc_nodes)
            d = rng.choice(all_major_hubs)
        if o == d:
            continue
        try:
            path = nx.shortest_path(G_sub, source=o, target=d, weight='length')
            add_path_to_flow(path)
        except nx.NetworkXNoPath:
            pass

    # 2. Local block circulation, delivery & cruising (33% of trips) -> produces Curl component
    n_local = int(0.33 * n_trips)
    print(f"  Routing {n_local} intra-block cruising and local circulation trips...", flush=True)
    for _ in range(n_local):
        start = rng.choice(cc_nodes)
        curr = start
        visited = [curr]
        for _ in range(rng.integers(2, 6)):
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

    # 3. Topological Loop Trips (12% of trips):
    # (a) Yarra River bridge crossings (crossing south on one bridge and north on another)
    # (b) Circulation around Royal Botanic Gardens & University of Melbourne
    n_loop = n_trips - n_oneway - n_local
    print(f"  Routing {n_loop} cross-river and topological void circulation loops...", flush=True)
    for _ in range(n_loop):
        if rng.random() < 0.70:
            # Cross Yarra River loop: North -> South -> North
            n1 = rng.choice(sub_north)
            s1 = rng.choice(sub_south)
            n2 = rng.choice(sub_north)
            try:
                p1 = nx.shortest_path(G_sub, source=n1, target=s1, weight='length')
                p2 = nx.shortest_path(G_sub, source=s1, target=n2, weight='length')
                add_path_to_flow(p1 + p2[1:])
            except nx.NetworkXNoPath:
                pass
        else:
            # Loop around University of Melbourne or Botanic Gardens
            hub = unimelb_hub if rng.random() < 0.5 else southbank_hub
            h1 = rng.choice(hub)
            h2 = rng.choice(hub)
            try:
                p1 = nx.shortest_path(G_sub, source=h1, target=h2, weight='length')
                p2 = nx.shortest_path(G_sub, source=h2, target=h1, weight='length')
                add_path_to_flow(p1 + p2[1:])
            except nx.NetworkXNoPath:
                pass

    coverage = 100.0 * np.count_nonzero(f) / K.E
    tot_energy = float(f @ f)
    print(f"Synthesized flow on expanded Melbourne network:")
    print(f"  Active edges: {np.count_nonzero(f)} / {K.E} ({coverage:.1f}% coverage)")
    print(f"  Total energy ||f||^2: {tot_energy:.2e}")
    return f


def fast_sparse_hodge(K, f):
    """
    Computes exact orthogonal Hodge decomposition using high-precision sparse least-squares:
        f = grad + curl + harm
    """
    t0 = time.time()
    # Gradient component: phi = argmin ||d1^T phi - f||
    phi = spl.lsqr(K.d1.T, f, atol=1e-12, btol=1e-12)[0]
    grad = K.d1.T @ phi
    
    # Curl component: psi = argmin ||d2 psi - f||
    if K.F > 0:
        psi = spl.lsqr(K.d2, f, atol=1e-12, btol=1e-12)[0]
        curl = K.d2 @ psi
    else:
        psi = np.zeros(0)
        curl = np.zeros_like(f)
        
    harm = f - grad - curl
    dt = time.time() - t0
    return grad, curl, harm, phi, dt


def plot_expanded_hodge(K, f, g, c, h):
    print("Generating 4-panel publication figure for expanded Melbourne...", flush=True)
    coords_lonlat = K.coords[:, [1, 0]]  # lon, lat
    segs = [[(coords_lonlat[u, 0], coords_lonlat[u, 1]), (coords_lonlat[v, 0], coords_lonlat[v, 1])] for u, v in K.edges]
    
    tot = float(f @ f)
    share_g = 100.0 * (g @ g) / tot
    share_c = 100.0 * (c @ c) / tot
    share_h = 100.0 * (h @ h) / tot
    coverage = 100.0 * np.count_nonzero(f) / K.E
    
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2), dpi=220)
    
    components = [
        ("Simulated Flow $f$", f, f"Coverage: {coverage:.1f}%\n($||f||^2 = {tot:.1e}$)"),
        ("Gradient Part $\\partial_1^\\top\\varphi$", g, f"{share_g:.1f}% Energy\n(Long-range Source-Sink)"),
        ("Curl Part $\\partial_2\\psi$", c, f"{share_c:.1f}% Energy\n(Intra-block Circulation)"),
        ("Harmonic Part $h$", h, f"{share_h:.2f}% Energy\n(Yarra River & Bridges)"),
    ]
    
    for ax, (title, vec, subtitle) in zip(axs, components):
        # Base network in subtle light grey
        bg_lc = LineCollection(segs, colors="#e2e8f0", linewidths=0.5, alpha=0.7)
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
            lc = LineCollection(active_segs, array=v_active, cmap=cmap, norm=norm, linewidths=1.0, alpha=0.92)
            ax.add_collection(lc)
            
        ax.set_xlim(coords_lonlat[:, 0].min() - 0.001, coords_lonlat[:, 0].max() + 0.001)
        ax.set_ylim(coords_lonlat[:, 1].min() - 0.001, coords_lonlat[:, 1].max() + 0.001)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{title}\n({subtitle})", fontsize=8.8, fontweight="bold", pad=4)
        
    fig.suptitle(
        f"Real-World Road Complex & Hodge Decomposition: Melbourne Metropolitan Network\n"
        f"($|V|={K.V}$, $|E|={K.E}$, $|F|={K.F}$, Betti $\\beta_1={K.b1}$ topological holes)",
        fontsize=11, y=0.99, fontweight="bold"
    )
    fig.tight_layout()
    
    out_png1 = os.path.join(FIGS_DIR, "fig_melbourne_expanded_hodge.png")
    out_pdf1 = os.path.join(FIGS_DIR, "fig_melbourne_expanded_hodge.pdf")
    out_png2 = os.path.join(FIGS_DIR, "fig_melbourne_hodge.png")
    out_pdf2 = os.path.join(FIGS_DIR, "fig_melbourne_hodge.pdf")
    
    fig.savefig(out_png1, bbox_inches="tight")
    fig.savefig(out_pdf1, bbox_inches="tight")
    fig.savefig(out_png2, bbox_inches="tight")
    fig.savefig(out_pdf2, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_png1} and {out_pdf1}", flush=True)


def main():
    print("=== Step 1: Building Expanded Melbourne Road Complex ===", flush=True)
    G = download_or_load_melbourne_expanded()
    K = build_expanded_complex(G)
    
    print(f"\nExpanded Melbourne Cell Complex Properties:")
    print(f"  |V| = {K.V} vertices (intersections)")
    print(f"  |E| = {K.E} edges (road segments)")
    print(f"  |F| = {K.F} 2D bounded faces (city blocks)")
    print(f"  First Betti number beta_1 = {K.b1} topological holes")
    
    print("\n=== Step 2: Simulating Realistic Urban Flow (20,000 trips) ===", flush=True)
    flow_cache = os.path.join(PROCESSED_DIR, "melbourne_expanded_flow.npy")
    if os.path.exists(flow_cache):
        print(f"Loading cached flow from {flow_cache}...", flush=True)
        f = np.load(flow_cache)
    else:
        f = simulate_realistic_expanded_flow(K, n_trips=20000)
        np.save(flow_cache, f)
        print(f"Saved flow to {flow_cache}", flush=True)
        
    print("\n=== Step 3: Fast & Exact Orthogonal Hodge Decomposition ===", flush=True)
    g, c, h, phi, dt = fast_sparse_hodge(K, f)
    
    tot = float(f @ f)
    share_g = 100.0 * (g @ g) / tot
    share_c = 100.0 * (c @ c) / tot
    share_h = 100.0 * (h @ h) / tot
    coverage = 100.0 * np.count_nonzero(f) / K.E
    
    # Orthogonality checks
    orth_gc = abs(g @ c) / tot
    orth_gh = abs(g @ h) / tot
    orth_ch = abs(c @ h) / tot
    res_err = np.linalg.norm(f - (g + c + h)) / np.linalg.norm(f)
    
    print(f"Hodge decomposition computed in {dt:.2f}s:")
    print(f"  Total flow energy ||f||^2: {tot:.2e}")
    print(f"  (a) Road activation: {coverage:.1f}% ({np.count_nonzero(f)} / {K.E} edges)")
    print(f"  (b) Gradient component g: {share_g:.2f}% (long-range potential across hubs)")
    print(f"  (c) Curl component c:     {share_c:.2f}% (intra-block circulation)")
    print(f"  (d) Harmonic component h: {share_h:.2f}% (circulation around Yarra river & bridges)")
    print(f"\nOrthogonality & Reconstruction check:")
    print(f"  <g, c> / ||f||^2 = {orth_gc:.2e}")
    print(f"  <g, h> / ||f||^2 = {orth_gh:.2e}")
    print(f"  <c, h> / ||f||^2 = {orth_ch:.2e}")
    print(f"  ||f - (g + c + h)|| / ||f|| = {res_err:.2e}")
    
    results_summary = {
        "city": "Melbourne (Expanded Core: CBD, UniMelb, Southbank, Botanic Gardens)",
        "V": int(K.V),
        "E": int(K.E),
        "F": int(K.F),
        "beta_1": int(K.b1),
        "trips": 20000,
        "coverage_pct": round(coverage, 2),
        "active_edges": int(np.count_nonzero(f)),
        "total_energy": float(tot),
        "gradient_share_pct": round(share_g, 2),
        "curl_share_pct": round(share_c, 2),
        "harmonic_share_pct": round(share_h, 2),
        "orthogonality_max": float(max(orth_gc, orth_gh, orth_ch)),
        "reconstruction_rel_err": float(res_err)
    }
    with open(os.path.join(RESULTS_DIR, "melbourne_expanded_hodge_summary.json"), "w") as fp:
        json.dump(results_summary, fp, indent=2)
    with open(os.path.join(RESULTS_DIR, "melbourne_hodge_summary.json"), "w") as fp:
        json.dump(results_summary, fp, indent=2)
    print(f"Saved summary metrics to results/melbourne_expanded_hodge_summary.json")
    
    print("\n=== Step 4: Visualizing Results ===", flush=True)
    plot_expanded_hodge(K, f, g, c, h)
    print("\nAll tasks for expanded Melbourne completed successfully!")


if __name__ == "__main__":
    main()
