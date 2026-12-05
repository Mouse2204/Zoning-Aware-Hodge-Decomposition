"""
src/barriers.py
Three-stage planar + grade-separated 2D CW complex builder from OpenStreetMap
using official projected metric CRSs (pyproj) and explicit barrier polygon exclusion.
"""
import json
import os
import networkx as nx
import numpy as np
import osmnx as ox
import pyproj
import scipy.sparse as sp
from shapely import normalize, wkt
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import polygonize, transform, unary_union
from shapely.strtree import STRtree

from src.complex import Complex


def audit_osm_selfloops(G, Gu, target_epsg, min_area_m2=10000.0):
    """
    Inspects all OSM multigraph self-loop records (u == v) in G and Gu,
    classifying each undirected closed way into:
      1. independent cycles (grade-separated or area >= min_area_m2),
      2. bounded turnaround disks (ground-level, deg_nonloop == 1, area < min_area_m2),
      3. reverse-direction duplicates of two-way closed ways merged by to_undirected.
    """
    sl_dir = [(u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True) if u == v]
    sl_undir = [(u, v, k, d) for u, v, k, d in Gu.edges(keys=True, data=True) if u == v]

    Gu_noloop = nx.MultiGraph()
    Gu_noloop.add_nodes_from(Gu.nodes(data=True))
    for u, v, k, d in Gu.edges(keys=True, data=True):
        if u != v:
            Gu_noloop.add_edge(u, v, key=k, **d)

    tf = pyproj.Transformer.from_crs("EPSG:4326", target_epsg, always_xy=True)
    indep_cnt = 0
    disk_cnt = 0
    areas_m2 = []
    degs = []
    details = []
    for u, v, k, d in sl_undir:
        deg_nl = int(Gu_noloop.degree(u))
        gr = bool(_edge_flag_true(d.get("bridge")) or _edge_flag_true(d.get("tunnel")))
        geom = d.get("geometry")
        if isinstance(geom, str):
            geom = wkt.loads(geom)
        area_m2 = 0.0
        if geom is not None and len(geom.coords) >= 4:
            xm, ym = tf.transform([c[0] for c in geom.coords], [c[1] for c in geom.coords])
            area_m2 = float(abs(Polygon(list(zip(xm, ym))).area))
        areas_m2.append(round(area_m2, 2))
        degs.append(deg_nl)
        if not gr and area_m2 < min_area_m2 and area_m2 > 0.0:
            cat = "bounded_turnaround_disk"
            disk_cnt += 1
        else:
            cat = "independent_cycle"
            indep_cnt += 1
        nm = d.get("name", "")
        if isinstance(nm, list):
            nm = " / ".join(str(x) for x in nm)
        details.append({
            "node": int(u) if str(u).isdigit() else str(u),
            "osmid": str(d.get("osmid", "")),
            "name": str(nm),
            "highway": str(d.get("highway", "")),
            "grade_separated": gr,
            "nonloop_degree": deg_nl,
            "enclosed_area_m2": round(area_m2, 2),
            "category": cat,
        })

    return {
        "directed_records": int(len(sl_dir)),
        "undirected_ways": int(len(sl_undir)),
        "reverse_duplicates_merged": int(len(sl_dir) - len(sl_undir)),
        "independent_cycles": int(indep_cnt),
        "bounded_turnaround_disks": int(disk_cnt),
        "all_ground_deg1_subthreshold": bool(
            indep_cnt == 0 and all(dg == 1 for dg in degs) and len(sl_undir) == disk_cnt
        ),
        "min_enclosed_area_m2": float(min(areas_m2)) if areas_m2 else 0.0,
        "max_enclosed_area_m2": float(max(areas_m2)) if areas_m2 else 0.0,
        "ways": details,
    }


def filter_candidate_faces_with_barriers(
    polys,
    barrier_geojson_path,
    target_epsg="EPSG:3763",
    min_area_m2=10000.0,
    min_overlap=0.30,
):
    """
    Filters candidate Shapely polygonize faces (projected into `target_epsg` meters) into:
      - kept_polys: topological-disk (D^2) 2-cells representing traversable city blocks;
      - excluded_items: excluded faces (annular non-disk faces with interiors, plus
        barrier holes with metric area >= min_area_m2 and barrier overlap >= min_overlap).

    Returns
    -------
    kept_polys : list[Polygon]
    excluded_items : list[dict]
    summary : dict
    """
    if not os.path.exists(barrier_geojson_path):
        raise FileNotFoundError(f"Barrier GeoJSON not found: {barrier_geojson_path}")

    proj_fn = pyproj.Transformer.from_crs("EPSG:4326", target_epsg, always_xy=True).transform

    with open(barrier_geojson_path, "r", encoding="utf-8") as fp:
        gj = json.load(fp)

    b_geoms_m = []
    b_classes = []
    for feat in gj.get("features", []):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        g = shape(geom_raw)
        if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty:
            continue
        bclass = feat.get("properties", {}).get("barrier_class", "park")
        b_geoms_m.append(transform(proj_fn, g))
        b_classes.append(bclass)

    tree = STRtree(b_geoms_m) if b_geoms_m else None

    kept_polys = []
    excluded_items = []
    class_counts = {"water": 0, "park": 0, "rail_cemetery": 0}
    annular_excluded = 0

    for poly in polys:
        pm = transform(proj_fn, poly)
        if not pm.is_valid:
            pm = pm.buffer(0)
        area_m2 = float(pm.area)

        # Exclude non-disk annular enclosures (polygons with interior rings)
        if len(poly.interiors) > 0:
            annular_excluded += 1
            excluded_items.append(
                {
                    "poly": poly,
                    "barrier_class": "annular",
                    "area_ha": area_m2 / 10000.0,
                    "overlap_frac": 0.0,
                }
            )
            continue

        if area_m2 < min_area_m2 or tree is None:
            kept_polys.append(poly)
            continue

        cand_idx = tree.query(pm)
        if len(cand_idx) == 0:
            kept_polys.append(poly)
            continue

        inter_all = []
        inter_by_class = {"water": [], "park": [], "rail_cemetery": []}
        for idx in cand_idx:
            bg = b_geoms_m[int(idx)]
            if not pm.intersects(bg):
                continue
            inter = pm.intersection(bg)
            if not inter.is_empty and inter.area > 0:
                inter_all.append(inter)
                cls = b_classes[int(idx)]
                if cls in inter_by_class:
                    inter_by_class[cls].append(inter)
                else:
                    inter_by_class["park"].append(inter)

        if not inter_all:
            kept_polys.append(poly)
            continue

        covered_area = float(unary_union(inter_all).area)
        overlap_frac = covered_area / max(area_m2, 1e-9)
        if overlap_frac >= min_overlap:
            class_areas = {
                cls: (float(unary_union(gs).area) if gs else 0.0)
                for cls, gs in inter_by_class.items()
            }
            primary_class = max(class_areas.items(), key=lambda kv: kv[1])[0]
            class_counts[primary_class] = class_counts.get(primary_class, 0) + 1
            excluded_items.append(
                {
                    "poly": poly,
                    "barrier_class": primary_class,
                    "area_ha": area_m2 / 10000.0,
                    "overlap_frac": overlap_frac,
                }
            )
        else:
            kept_polys.append(poly)

    barrier_excluded = sum(class_counts.values())
    summary = {
        "target_epsg": str(target_epsg),
        "F_cand": int(len(polys)),
        "F_kept": int(len(kept_polys)),
        "F_excluded": int(barrier_excluded),
        "F_annular_excluded": int(annular_excluded),
        "excluded_by_class": class_counts,
        "min_area_m2": float(min_area_m2),
        "min_overlap": float(min_overlap),
        "barrier_features_loaded": int(len(b_geoms_m)),
    }
    return kept_polys, excluded_items, summary


def _edge_flag_true(val):
    return val is not None and val not in ("no", False, "false", "0", 0)


def build_osm_cw_complex(
    graph_path,
    barrier_geojson_path,
    target_epsg,
    min_area_m2=10000.0,
    min_overlap=0.30,
    G=None,
):
    """
    Constructs the 2D regular CW complex K = (V, E, F) from an OSMnx road graph
    through three explicit stages:
      1. Undirected 1-skeleton via osmnx.convert.to_undirected(G), merging opposite
         directed arcs of the same road segment while preserving distinct parallel links
         as separate 1-cells, classified into ground-level vs. grade-separated (bridge/tunnel).
      2. Planar polygonization strictly over curved ground-level centerlines, followed
         by metric-CRS (target_epsg) annular and OSM barrier polygon exclusion.
      3. Attachment of grade-separated links as pure 1-cells (zero d2 incidence) and
         exact computation of (beta_1^bar, beta_1^grade, beta_1).
    """
    if G is None:
        G = ox.load_graphml(graph_path)
    Gu = ox.convert.to_undirected(G)
    selfloop_audit = audit_osm_selfloops(G, Gu, target_epsg=target_epsg, min_area_m2=min_area_m2)

    # Audit OSMnx undirected parallel-edge & grade-attribute preservation against G
    dir_pair_info = {}
    for u, v, k, d in G.edges(keys=True, data=True):
        if u == v:
            continue
        pk = (u, v) if str(u) <= str(v) else (v, u)
        gr = _edge_flag_true(d.get("bridge")) or _edge_flag_true(d.get("tunnel"))
        dir_pair_info.setdefault(pk, []).append((u, v, gr))

    undir_pair_info = {}
    for u, v, k, d in Gu.edges(keys=True, data=True):
        if u == v:
            continue
        pk = (u, v) if str(u) <= str(v) else (v, u)
        gr = _edge_flag_true(d.get("bridge")) or _edge_flag_true(d.get("tunnel"))
        undir_pair_info.setdefault(pk, []).append(gr)

    same_dir_parallel_lost = 0
    grade_ground_merged = 0
    for pk, lst in dir_pair_info.items():
        u0, v0 = lst[0][0], lst[0][1]
        c_fwd = sum(1 for x in lst if x[0] == u0 and x[1] == v0)
        c_rev = sum(1 for x in lst if x[0] == v0 and x[1] == u0)
        got_lst = undir_pair_info.get(pk, [])
        if len(got_lst) < max(c_fwd, c_rev):
            same_dir_parallel_lost += max(c_fwd, c_rev) - len(got_lst)
        if len(set(x[2] for x in lst)) > 1 and len(got_lst) == 1:
            grade_ground_merged += 1
    assert same_dir_parallel_lost == 0, f"Lost {same_dir_parallel_lost} same-direction parallel edges"
    assert grade_ground_merged == 0, f"Merged {grade_ground_merged} grade/ground pairs"

    node_list = list(Gu.nodes)
    node_idx = {n: i for i, n in enumerate(node_list)}
    V = len(node_list)
    coords = np.array([(Gu.nodes[n]["y"], Gu.nodes[n]["x"]) for n in node_list], dtype=float)

    transformer = pyproj.Transformer.from_crs("EPSG:4326", target_epsg, always_xy=True)
    vx_m, vy_m = transformer.transform(coords[:, 1], coords[:, 0])
    coords_metric = np.column_stack([vx_m, vy_m])

    ev = []
    is_bridge = []
    is_tunnel = []
    is_grade = []
    edge_geoms_ll = []
    edge_midpoints_metric = []
    edge_unit_dirs_metric = []
    edge_lengths_m = []
    pair_to_eids = {}
    ground_lines = []
    seg_lookup = {}
    full_seg_map = {}
    edge_subseg_counts = {}
    dup_ground_subsegs = 0

    for u, v, k, d in Gu.edges(keys=True, data=True):
        if u == v:
            continue
        iu, iv = node_idx[u], node_idx[v]
        pu = (round(float(Gu.nodes[u]["x"]), 7), round(float(Gu.nodes[u]["y"]), 7))
        pv = (round(float(Gu.nodes[v]["x"]), 7), round(float(Gu.nodes[v]["y"]), 7))

        if "geometry" in d and d["geometry"] is not None:
            geom = d["geometry"] if not isinstance(d["geometry"], str) else wkt.loads(d["geometry"])
            pts_ll = [(round(float(x), 7), round(float(y), 7)) for x, y in geom.coords]
        else:
            pts_ll = [pu, pv]

        if pts_ll[0] == pv and pts_ll[-1] == pu:
            iu, iv = iv, iu
        elif pts_ll[0] != pu or pts_ll[-1] != pv:
            # Ensure start/end align consistently with (iu, iv)
            dist_normal = (pts_ll[0][0] - pu[0]) ** 2 + (pts_ll[0][1] - pu[1]) ** 2
            dist_flip = (pts_ll[0][0] - pv[0]) ** 2 + (pts_ll[0][1] - pv[1]) ** 2
            if dist_flip < dist_normal:
                iu, iv = iv, iu

        e_idx = len(ev)
        ev.append((iu, iv))

        br_flag = _edge_flag_true(d.get("bridge"))
        tu_flag = _edge_flag_true(d.get("tunnel"))
        gr_flag = br_flag or tu_flag
        is_bridge.append(br_flag)
        is_tunnel.append(tu_flag)
        is_grade.append(gr_flag)

        ls_ll = LineString(pts_ll)
        edge_geoms_ll.append(ls_ll)

        xs_m, ys_m = transformer.transform([p[0] for p in pts_ll], [p[1] for p in pts_ll])
        ls_m = LineString(list(zip(xs_m, ys_m)))
        mid_pt = ls_m.interpolate(0.5, normalized=True)
        edge_midpoints_metric.append((float(mid_pt.x), float(mid_pt.y)))

        disp_vec = np.array([xs_m[-1] - xs_m[0], ys_m[-1] - ys_m[0]], dtype=float)
        nrm = float(np.linalg.norm(disp_vec))
        if nrm > 1e-9:
            edge_unit_dirs_metric.append(disp_vec / nrm)
        else:
            edge_unit_dirs_metric.append(np.array([1.0, 0.0], dtype=float))

        len_m = float(d.get("length", ls_m.length))
        edge_lengths_m.append(len_m)
        pair_key = (min(iu, iv), max(iu, iv))
        pair_to_eids.setdefault(pair_key, []).append((e_idx, len_m))

        if not gr_flag:
            ground_lines.append(ls_ll)
            # Align pts_oriented along ev[e_idx] = (iu -> iv) for full-polyline d2 verification
            iu_ll = (round(float(coords[iu, 1]), 7), round(float(coords[iu, 0]), 7))
            pts_oriented = pts_ll[::-1] if (pts_ll[0] != iu_ll and pts_ll[-1] == iu_ll) else pts_ll
            edge_subseg_counts[e_idx] = len(pts_oriented) - 1
            for si in range(len(pts_oriented) - 1):
                sf = (pts_oriented[si], pts_oriented[si + 1])
                sr = (pts_oriented[si + 1], pts_oriented[si])
                if sf in full_seg_map:
                    dup_ground_subsegs += 1
                full_seg_map[sf] = (e_idx, 1)
                full_seg_map[sr] = (e_idx, -1)

            registered = False
            for si in range(len(pts_ll) - 1):
                sf = (pts_ll[si], pts_ll[si + 1])
                sr = (pts_ll[si + 1], pts_ll[si])
                if sf not in seg_lookup and sr not in seg_lookup:
                    seg_lookup[sf] = (e_idx, 1)
                    seg_lookup[sr] = (e_idx, -1)
                    registered = True
                    break
            if not registered:
                sf = (pts_ll[0], pts_ll[1])
                sr = (pts_ll[1], pts_ll[0])
                seg_lookup[sf] = (e_idx, 1)
                seg_lookup[sr] = (e_idx, -1)

    E = len(ev)
    ev_arr = np.asarray(ev, dtype=int)
    is_bridge_arr = np.asarray(is_bridge, dtype=bool)
    is_tunnel_arr = np.asarray(is_tunnel, dtype=bool)
    is_grade_arr = np.asarray(is_grade, dtype=bool)

    d1 = sp.coo_matrix(
        (np.r_[np.ones(E), -np.ones(E)], (np.r_[ev_arr[:, 1], ev_arr[:, 0]], np.r_[np.arange(E), np.arange(E)])),
        shape=(V, E),
    ).tocsr()

    # Stage 2: Planar ground-level polygonization & barrier exclusion
    raw_polys = list(polygonize(ground_lines))
    noded_polys = list(polygonize(unary_union(ground_lines)))
    assert len(noded_polys) == len(raw_polys), (
        f"Ground linework not fully planar-noded: raw={len(raw_polys)} vs unary_union={len(noded_polys)}"
    )
    raw_wkb = sorted(normalize(p).wkb for p in raw_polys)
    noded_wkb = sorted(normalize(p).wkb for p in noded_polys)
    assert raw_wkb == noded_wkb, "Normalized polygon geometry mismatch between raw ground_lines and unary_union!"
    polys, excluded_items, barrier_summary = filter_candidate_faces_with_barriers(
        raw_polys,
        barrier_geojson_path,
        target_epsg=target_epsg,
        min_area_m2=min_area_m2,
        min_overlap=min_overlap,
    )
    F = len(polys)

    # Full-polyline exterior boundary incidence verification + assembly
    unmapped_face_segs = 0
    partial_edge_traversals = 0
    frows, fcols, fvals = [], [], []
    frows_chk, fcols_chk, fvals_chk = [], [], []
    for fi, poly in enumerate(polys):
        ext = [(round(float(x), 7), round(float(y), 7)) for x, y in poly.exterior.coords]
        net_hits = {}
        for i in range(len(ext) - 1):
            key = (ext[i], ext[i + 1])
            if key not in full_seg_map:
                unmapped_face_segs += 1
            else:
                eid_f, sgn_f = full_seg_map[key]
                net_hits[eid_f] = net_hits.get(eid_f, 0) + sgn_f
            if key in seg_lookup:
                eid, sgn = seg_lookup[key]
                frows_chk.append(eid)
                fcols_chk.append(fi)
                fvals_chk.append(sgn)
        for eid_f, tot_hits in net_hits.items():
            if tot_hits == 0:
                continue
            if abs(tot_hits) != edge_subseg_counts[eid_f]:
                partial_edge_traversals += 1
            frows.append(eid_f)
            fcols.append(fi)
            fvals.append(1 if tot_hits > 0 else -1)

    assert unmapped_face_segs == 0, f"Unmapped polygon exterior segments: {unmapped_face_segs}"
    assert partial_edge_traversals == 0, f"Partial edge traversals in polygon exteriors: {partial_edge_traversals}"

    d2 = sp.coo_matrix((fvals, (frows, fcols)), shape=(E, F)).tocsr() if F > 0 else sp.csr_matrix((E, 0))
    if F > 0:
        d2_chk = sp.coo_matrix((fvals_chk, (frows_chk, fcols_chk)), shape=(E, F)).tocsr()
        assert abs(d2 - d2_chk).max() == 0, "Full-polyline d2 disagrees with representative-segment d2"
    prod_err = abs(d1 @ d2).max() if F > 0 else 0
    assert prod_err == 0, f"Chain condition d1 @ d2 != 0 (err={prod_err})"

    # Stage 3: Homological split beta1_bar (ground subcomplex) + beta1_grade (non-planar links)
    G_ground = nx.MultiGraph()
    G_ground.add_nodes_from(range(V))
    G_all = nx.MultiGraph()
    G_all.add_nodes_from(range(V))
    for (iu, iv), gr in zip(ev_arr, is_grade_arr):
        G_all.add_edge(int(iu), int(iv))
        if not gr:
            G_ground.add_edge(int(iu), int(iv))

    c_ground = int(nx.number_connected_components(G_ground))
    c_all = int(nx.number_connected_components(G_all))
    E_ground = int((~is_grade_arr).sum())
    E_grade = int(is_grade_arr.sum())
    # Verify ground raw Euler identity prior to barrier removal
    b1_ground_raw = E_ground - V - len(raw_polys) + c_ground
    assert b1_ground_raw == 0, f"Expected raw ground beta_1=0, got {b1_ground_raw}"
    b1_bar = int(E_ground - V - F + c_ground)
    b1_total = int(E - V - F + c_all)
    b1_grade = int(b1_total - b1_bar)
    excess_parallel_edges = int(E - len(pair_to_eids))

    # Directed routing lookup (u, v) -> (e_idx, sign) picking shortest parallel 1-cell
    dir_edge_map = {}
    for u, v, k, d in G.edges(keys=True, data=True):
        if u == v:
            continue
        iu, iv = node_idx[u], node_idx[v]
        pkey = (min(iu, iv), max(iu, iv))
        cands = pair_to_eids.get(pkey, [])
        if not cands:
            continue
        best_eid, _ = min(cands, key=lambda x: x[1])
        ou, ov = ev_arr[best_eid]
        sgn = 1.0 if (ou == iu and ov == iv) else -1.0
        if (u, v) not in dir_edge_map:
            dir_edge_map[(u, v)] = (int(best_eid), sgn)

    K = Complex()
    K.V, K.E, K.F = V, E, F
    K.coords = coords
    K.coords_metric = coords_metric
    K.edges = ev_arr
    K.d1 = d1
    K.d2 = d2
    K.node_list = node_list
    K.node_idx = node_idx
    K.G = G
    K.Gu = Gu
    K.target_epsg = str(target_epsg)
    K.is_bridge = is_bridge_arr
    K.is_tunnel = is_tunnel_arr
    K.is_grade = is_grade_arr
    K.E_ground = E_ground
    K.E_grade = E_grade
    K.c_ground = c_ground
    K.c_all = c_all
    K.b1_ground_raw = int(b1_ground_raw)
    K.b1_bar = b1_bar
    K.b1_grade = b1_grade
    K.b1 = b1_total
    K.edge_geoms_ll = edge_geoms_ll
    K.edge_midpoints_metric = np.asarray(edge_midpoints_metric, dtype=float)
    K.edge_unit_dirs_metric = np.asarray(edge_unit_dirs_metric, dtype=float)
    K.edge_lengths_m = np.asarray(edge_lengths_m, dtype=float)
    K.dir_edge_map = dir_edge_map
    K.kept_polys = polys
    K.excluded_items = excluded_items
    K.F_cand = len(raw_polys)

    barrier_summary.update(
        {
            "V": int(V),
            "E": int(E),
            "E_ground": int(E_ground),
            "E_grade": int(E_grade),
            "E_bridge": int(is_bridge_arr.sum()),
            "E_tunnel": int(is_tunnel_arr.sum()),
            "c_ground": int(c_ground),
            "c_all": int(c_all),
            "b1_ground_raw": int(b1_ground_raw),
            "planar_noded_verified": True,
            "exact_wkb_polygonize_match": True,
            "duplicate_ground_subsegments": int(dup_ground_subsegs),
            "unmapped_face_segments": int(unmapped_face_segs),
            "partial_edge_traversals": int(partial_edge_traversals),
            "d2_full_geometry_verified": True,
            "same_dir_parallel_lost": int(same_dir_parallel_lost),
            "grade_ground_merged": int(grade_ground_merged),
            "excess_parallel_edges": int(excess_parallel_edges),
            "beta1_bar": int(b1_bar),
            "beta1_grade": int(b1_grade),
            "beta1": int(b1_total),
            "selfloop_audit": selfloop_audit,
        }
    )
    K.barrier_summary = barrier_summary
    return K


def build_osm_cw_complex_with_selfloops(
    graph_path,
    barrier_geojson_path,
    target_epsg,
    min_area_m2=10000.0,
    min_overlap=0.30,
    G=None,
):
    """
    Constructs a general CW complex K_loop extending build_osm_cw_complex(...) by retaining
    all undirected closed road ways (u == v in Gu) as 1-cells with d1(e) = 0, adding their
    enclosed (< min_area_m2) turnaround disk 2-cells, and subtracting those enclosed disks
    from any enclosing parent block faces to maintain d1 @ d2 == 0 and homology consistency.
    Returns (K_loop, loop_edge_ids).
    """
    K_base = build_osm_cw_complex(
        graph_path,
        barrier_geojson_path,
        target_epsg,
        min_area_m2=min_area_m2,
        min_overlap=min_overlap,
        G=G,
    )
    Gu = K_base.Gu
    tf = pyproj.Transformer.from_crs("EPSG:4326", target_epsg, always_xy=True)

    V = K_base.V
    node_idx = K_base.node_idx
    ev = list(map(tuple, K_base.edges))
    is_bridge = list(K_base.is_bridge)
    is_tunnel = list(K_base.is_tunnel)
    is_grade = list(K_base.is_grade)
    edge_geoms_ll = list(K_base.edge_geoms_ll)
    edge_midpoints_metric = list(map(tuple, K_base.edge_midpoints_metric))
    edge_unit_dirs_metric = list(K_base.edge_unit_dirs_metric)
    edge_lengths_m = list(K_base.edge_lengths_m)

    loop_polys_kept = []
    loop_edge_ids = []
    for u, v, k, d in Gu.edges(keys=True, data=True):
        if u != v:
            continue
        iu = node_idx[u]
        geom = d.get("geometry")
        if isinstance(geom, str):
            geom = wkt.loads(geom)
        pts_ll = [(round(float(x), 7), round(float(y), 7)) for x, y in geom.coords]
        ls_ll = LineString(pts_ll)
        xs_m, ys_m = tf.transform([p[0] for p in pts_ll], [p[1] for p in pts_ll])
        ls_m = LineString(list(zip(xs_m, ys_m)))
        mid_pt = ls_m.interpolate(0.5, normalized=True)
        p_a = ls_m.interpolate(0.49, normalized=True)
        p_b = ls_m.interpolate(0.51, normalized=True)
        tvec = np.array([p_b.x - p_a.x, p_b.y - p_a.y], dtype=float)
        tnrm = float(np.linalg.norm(tvec))
        udir = tvec / tnrm if tnrm > 1e-9 else np.array([1.0, 0.0], dtype=float)

        eid = len(ev)
        ev.append((iu, iu))
        br_flag = _edge_flag_true(d.get("bridge"))
        tu_flag = _edge_flag_true(d.get("tunnel"))
        gr_flag = br_flag or tu_flag
        is_bridge.append(br_flag)
        is_tunnel.append(tu_flag)
        is_grade.append(gr_flag)
        edge_geoms_ll.append(ls_ll)
        edge_midpoints_metric.append((float(mid_pt.x), float(mid_pt.y)))
        edge_unit_dirs_metric.append(udir)
        edge_lengths_m.append(float(d.get("length", ls_m.length)))
        loop_edge_ids.append(eid)
        loop_polys_kept.append((eid, Polygon(pts_ll)))

    E = len(ev)
    ev_arr = np.asarray(ev, dtype=int)
    d1 = sp.coo_matrix(
        (np.r_[np.ones(E), -np.ones(E)], (np.r_[ev_arr[:, 1], ev_arr[:, 0]], np.r_[np.arange(E), np.arange(E)])),
        shape=(V, E),
    ).tocsr()
    d1.eliminate_zeros()

    F_base = K_base.F
    F_new = F_base + len(loop_polys_kept)
    d2_coo = K_base.d2.tocoo()
    frows = list(d2_coo.row)
    fcols = list(d2_coo.col)
    fvals = list(d2_coo.data)

    for idx_l, (eid, lp) in enumerate(loop_polys_kept):
        fi_bulb = F_base + idx_l
        frows.append(eid)
        fcols.append(fi_bulb)
        fvals.append(1)
        rep_pt = lp.representative_point()
        for fi_parent, kp in enumerate(K_base.kept_polys):
            if kp.contains(rep_pt):
                frows.append(eid)
                fcols.append(fi_parent)
                fvals.append(-1)
                break

    d2 = sp.coo_matrix((fvals, (frows, fcols)), shape=(E, F_new)).tocsr()
    d2.eliminate_zeros()
    assert (abs(d1 @ d2).max() if F_new > 0 else 0) == 0

    K = Complex()
    K.V, K.E, K.F = V, E, F_new
    K.coords = K_base.coords
    K.coords_metric = K_base.coords_metric
    K.edges = ev_arr
    K.d1 = d1
    K.d2 = d2
    K.node_list = K_base.node_list
    K.node_idx = K_base.node_idx
    K.G = K_base.G
    K.Gu = Gu
    K.target_epsg = str(target_epsg)
    K.is_bridge = np.asarray(is_bridge, dtype=bool)
    K.is_tunnel = np.asarray(is_tunnel, dtype=bool)
    K.is_grade = np.asarray(is_grade, dtype=bool)
    K.E_ground = int((~K.is_grade).sum())
    K.E_grade = int(K.is_grade.sum())
    K.c_ground = K_base.c_ground
    K.c_all = K_base.c_all
    K.b1_bar = int(K.E_ground - K.V - K.F + K.c_ground)
    K.b1 = int(K.E - K.V - K.F + K.c_all)
    K.b1_grade = int(K.b1 - K.b1_bar)
    K.edge_geoms_ll = edge_geoms_ll
    K.edge_midpoints_metric = np.asarray(edge_midpoints_metric, dtype=float)
    K.edge_unit_dirs_metric = np.asarray(edge_unit_dirs_metric, dtype=float)
    K.edge_lengths_m = np.asarray(edge_lengths_m, dtype=float)
    K.dir_edge_map = K_base.dir_edge_map
    K.kept_polys = K_base.kept_polys
    K.excluded_items = K_base.excluded_items
    K.F_cand = K_base.F_cand + len(loop_polys_kept)
    K.barrier_summary = dict(K_base.barrier_summary)
    return K, loop_edge_ids
