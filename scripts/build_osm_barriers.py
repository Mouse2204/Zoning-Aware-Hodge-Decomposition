import json
import os
import sys
import time
import urllib.parse
import urllib.request
import warnings

import geopandas as gpd
import osmnx as ox
import pandas as pd
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

WATER_TAGS = {"water", "riverbank", "river", "canal", "dock", "basin", "reservoir"}
PARK_TAGS = {"park", "garden", "nature_reserve", "golf_course", "stadium", "recreation_ground", "wood"}
RAIL_CEMETERY_TAGS = {"railway", "cemetery"}


def classify_osm_tags(tags):
    """Classify OSM tag dict into 'water', 'park', 'rail_cemetery', or None."""
    if not isinstance(tags, dict):
        return None
    nat = tags.get("natural")
    wat = tags.get("waterway")
    lei = tags.get("leisure")
    lu = tags.get("landuse")
    if nat == "water" or wat in {"riverbank", "river", "canal", "dock"} or lu in {"basin", "reservoir"}:
        return "water"
    if lu in {"railway", "cemetery"}:
        return "rail_cemetery"
    if lei in {"park", "garden", "nature_reserve", "golf_course", "stadium"} or lu == "recreation_ground" or nat == "wood":
        return "park"
    return None


def extract_porto_barriers(
    cache_path="cache/24fece9e3eb2058fb3ad02c7565efe819b20e2ef.json",
    out_path="data/processed/porto_barriers.geojson",
):
    print(f"Extracting Porto barriers from cached OSM response: {cache_path}")
    with open(cache_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tags_spec = {
        "natural": ["water", "wood"],
        "waterway": ["riverbank", "river", "canal", "dock"],
        "leisure": ["park", "garden", "nature_reserve", "golf_course", "stadium"],
        "landuse": ["railway", "cemetery", "recreation_ground", "basin", "reservoir"],
    }
    porto_box = box(-8.65, 41.13, -8.58, 41.17)
    gdf = ox.features._create_gdf([data], porto_box, tags_spec)
    records = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        row_dict = {k: row[k] for k in ["natural", "waterway", "leisure", "landuse"] if k in gdf.columns and pd.notna(row[k])}
        bclass = classify_osm_tags(row_dict)
        if bclass is None:
            continue
        name = row["name"] if "name" in gdf.columns and pd.notna(row["name"]) else ""
        if not geom.is_valid:
            geom = geom.buffer(0)
        if not geom.is_empty:
            records.append({"barrier_class": bclass, "name": str(name), "geometry": geom})

    out_gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_gdf.to_file(out_path, driver="GeoJSON")
    print(f"Saved {len(out_gdf)} Porto barrier polygons to {out_path}")
    print(out_gdf["barrier_class"].value_counts().to_dict())
    return out_gdf


def _fetch_osm_map_tile(w, s, e, n, depth=0):
    url = f"https://api.openstreetmap.org/api/0.6/map.json?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}"
    req = urllib.request.Request(url, headers={"User-Agent": "ZoningHodgeResearch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            return [json.loads(resp.read().decode("utf-8"))]
    except Exception as exc:
        if depth >= 3:
            print(f"  Skipping tile ({w:.4f},{s:.4f},{e:.4f},{n:.4f}): {exc}")
            return []
        mx, my = 0.5 * (w + e), 0.5 * (s + n)
        res = []
        for cw, ce in [(w, mx), (mx, e)]:
            for cs, cn in [(s, my), (my, n)]:
                res.extend(_fetch_osm_map_tile(cw, cs, ce, cn, depth + 1))
        return res


def _fetch_nominatim_polygon(query, bclass):
    url = (
        "https://nominatim.openstreetmap.org/search?format=geojson&polygon_geojson=1&limit=3&q="
        + urllib.parse.quote(query)
    )
    req = urllib.request.Request(url, headers={"User-Agent": "ZoningHodgeResearch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            gj = json.loads(resp.read().decode("utf-8"))
        feats = []
        for feat in gj.get("features", []):
            geom = shape(feat["geometry"])
            if geom.geom_type in ("Polygon", "MultiPolygon"):
                if not geom.is_valid:
                    geom = geom.buffer(0)
                feats.append(
                    {
                        "barrier_class": bclass,
                        "name": feat.get("properties", {}).get("display_name", query).split(",")[0],
                        "geometry": geom,
                        "source_id": f"nom:{feat.get('properties', {}).get('osm_type', '')}:{feat.get('properties', {}).get('osm_id', '')}",
                    }
                )
        return feats
    except Exception as exc:
        print(f"  Nominatim lookup failed for '{query}': {exc}")
        return []


def extract_melbourne_barriers(out_path="data/processed/melbourne_barriers.geojson"):
    bbox_w, bbox_s, bbox_e, bbox_n = 144.925, -37.840, 144.995, -37.790
    print("Extracting Melbourne barriers via OSM 0.6 tiled map.json + Nominatim multipolygons...")
    nx, ny = 6, 5
    dx = (bbox_e - bbox_w) / nx
    dy = (bbox_n - bbox_s) / ny

    records_by_id = {}
    for ix in range(nx):
        for iy in range(ny):
            w = bbox_w + ix * dx
            e = bbox_w + (ix + 1) * dx
            s = bbox_s + iy * dy
            n = bbox_s + (iy + 1) * dy
            chunks = _fetch_osm_map_tile(w, s, e, n)
            for data in chunks:
                elems = data.get("elements", [])
                nodes = {el["id"]: (el["lon"], el["lat"]) for el in elems if el.get("type") == "node"}
                for el in elems:
                    if el.get("type") != "way":
                        continue
                    nds = el.get("nodes", [])
                    if len(nds) < 4 or nds[0] != nds[-1]:
                        continue
                    tags = el.get("tags", {})
                    bclass = classify_osm_tags(tags)
                    if bclass is None:
                        continue
                    coords = [nodes[nid] for nid in nds if nid in nodes]
                    if len(coords) < 4:
                        continue
                    poly = Polygon(coords)
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if poly.is_empty or poly.geom_type not in ("Polygon", "MultiPolygon"):
                        continue
                    sid = f"way:{el['id']}"
                    records_by_id[sid] = {
                        "barrier_class": bclass,
                        "name": tags.get("name", ""),
                        "geometry": poly,
                        "source_id": sid,
                    }

    named_landmarks = [
        ("Royal Botanic Gardens Melbourne, Victoria, Australia", "park"),
        ("Carlton Gardens, Melbourne, Victoria, Australia", "park"),
        ("Fitzroy Gardens, East Melbourne, Victoria, Australia", "park"),
        ("Flagstaff Gardens, West Melbourne, Victoria, Australia", "park"),
        ("Kings Domain, Melbourne, Victoria, Australia", "park"),
        ("Yarra Park, East Melbourne, Victoria, Australia", "park"),
        ("Fawkner Park, South Yarra, Victoria, Australia", "park"),
        ("Princes Park, Carlton North, Victoria, Australia", "park"),
        ("Birrarung Marr, Melbourne, Victoria, Australia", "park"),
        ("Alexandra Gardens, Melbourne, Victoria, Australia", "park"),
        ("Queen Victoria Gardens, Melbourne, Victoria, Australia", "park"),
        ("Treasury Gardens, East Melbourne, Victoria, Australia", "park"),
        ("Royal Park, Parkville, Victoria, Australia", "park"),
        ("Melbourne General Cemetery, Carlton North, Victoria, Australia", "rail_cemetery"),
        ("Yarra River, Melbourne, Victoria, Australia", "water"),
        ("Victoria Harbour, Docklands, Victoria, Australia", "water"),
        ("Southern Cross railway yard, Melbourne, Victoria, Australia", "rail_cemetery"),
    ]
    for query, bclass in named_landmarks:
        for feat in _fetch_nominatim_polygon(query, bclass):
            records_by_id[feat["source_id"]] = feat
        time.sleep(0.35)

    clip_box = Polygon([(bbox_w, bbox_s), (bbox_e, bbox_s), (bbox_e, bbox_n), (bbox_w, bbox_n)])
    cleaned = []
    for rec in records_by_id.values():
        g = rec["geometry"].intersection(clip_box)
        if g.is_empty:
            continue
        if g.geom_type in ("GeometryCollection",):
            polys = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty]
            if not polys:
                continue
            g = unary_union(polys)
        if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty:
            cleaned.append(
                {
                    "barrier_class": rec["barrier_class"],
                    "name": rec["name"],
                    "geometry": g,
                }
            )

    out_gdf = gpd.GeoDataFrame(cleaned, crs="EPSG:4326")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_gdf.to_file(out_path, driver="GeoJSON")
    print(f"Saved {len(out_gdf)} Melbourne barrier polygons to {out_path}")
    print(out_gdf["barrier_class"].value_counts().to_dict())
    return out_gdf


if __name__ == "__main__":
    extract_porto_barriers()
    extract_melbourne_barriers()

