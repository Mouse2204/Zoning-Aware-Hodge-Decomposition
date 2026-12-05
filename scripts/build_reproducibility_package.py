"""
scripts/build_reproducibility_package.py
Assembles a self-contained reproducibility bundle
(hodge_zoning_reproducibility.zip) for submission to Computers, Environment and Urban Systems.
"""
import json
import os
import zipfile

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_ZIP = os.path.join(ROOT_DIR, "hodge_zoning_reproducibility.zip")

README_MD = """# Reproducibility Package: Zoning-Aware Hodge Decomposition of Urban Flows

This archive reproduces all automated invariant tests, synthetic benchmark checks, computational scaling benchmarks, dual-city OpenStreetMap case studies (Porto and Melbourne), empirical corridor-distortion tables, and figures reported in the manuscript submitted to *Computers, Environment and Urban Systems*.

## 1. Environment Setup

- **Tested Environment:** Python `3.13.2` (64-bit), `GEOS 3.13.1`, GCC / C++17 (`-O2`) for the Stokes--Fenwick benchmark.
- **Install Python dependencies:**
  - Minimum version bounds: `pip install -r requirements.txt`
  - Direct top-level exact pins (`10` core scientific/GIS libraries): `pip install -r requirements-pins.txt`
  - Full transitive dependency lock (`28` packages covering the complete runtime closure verified in Python `3.13.2`): `pip install -r requirements-lock.txt` (or `pip install --no-deps -r requirements-lock.txt`)

## 2. Repository Structure

- `src/`: Core discrete exterior calculus and zoning modules:
  - `complex.py` (2D regular CW complex builder, Betti-1, harmonic basis)
  - `barriers.py` (OSM multigraph check, self-loop classification & `build_osm_cw_complex_with_selfloops`, exact WKB polygonize verification, barrier filter, full-polyline `d2` incidence check)
  - `hodge.py` (dense & sparse Hodge solvers, synthetic flow generator)
  - `quotient.py` (cellular quotient `K_Z`, chain maps `P0, P1`, Euler screening, direct per-zone homology audit)
  - `certificates.py` (gradient-energy bounds and spurious cycle leakage bounds)
  - `topazp.py` (TopAZP topology-aware regionalization heuristic + Classical AZP baseline)
  - `dynamic_hodge.py` (prefactored spatiotemporal Hodge decomposition & dynamic `Delta(t)`)
- `tests/`: Automated unit test suite:
  - `test_invariants.py` (`python tests/test_invariants.py`: verifies `d1 @ d2 == 0`, Hodge orthogonality, WKB polygonize equivalence, full `d2` coverage, closed-way CW topology (`beta_1(K_loop) == beta_1(K)`) AND harmonic invariance (`|E_h(K_loop) - E_h(K)| < eps`, `||h_loop|_{E_selfloop}||_2^2 < eps` across both zero-extended and re-snapped `porto_flow_selfloop_resnapped.npy`, plus mixed-grade `cos(h, h_clean) > 0.996`), chain-map identities, Euler/rank equality, energy bounds, and diurnal Lipschitz stability using packaged processed inputs)
- `code/`:
  - `run_main.py`, `hodge_zoning.py` (1,800 synthetic zoning--flow validation pairs)
  - `stokes_fenwick.cpp` (C++ single-threaded 2D Stokes--Fenwick benchmark)
- `scripts/`:
  - `build_osm_barriers.py`, `make_barrier_figure.py` (OSM barrier extraction, self-loop/geometry summary counts, and Figure 2)
  - `run_cw_audit_and_selfloop_sensitivity.py` (closed-way CW sensitivity audit on Porto and Melbourne)
  - `run_scaling.py` (sparse Hodge scaling + 5-level Galerkin coarse-Laplacian hierarchy)
  - `prepare_porto.py`, `make_porto_figs.py` (Porto OSM complex, 23 passive checks, `MISSING_DATA` check, Europe/Lisbon 24-bin diurnal extraction)
  - `run_porto_topazp_and_24h.py` (24-bin diurnal Hodge profile & stability checks)
  - `prepare_melbourne_expanded.py`, `run_melbourne_benchmark.py` (Melbourne OSM complex & flow generator)
  - `run_ceus_revision_benchmarks.py` (Porto GPS diagnostics across scanned and matched-20,000 cohorts, 5-seed regionalization suites, hyperparameter ablation, and barrier sensitivity)
  - `run_porto_corridor_analysis.py` (empirical Porto urban corridor-distortion audit, Table 9, and mixed-elevation GPS sensitivity)
  - `make_figs.py`, `update_all_figs_and_macros.py` (publication figure & LaTeX macro generation)
- `data/processed/`: Pre-extracted OpenStreetMap GraphML complexes, OSM barrier GeoJSON layers, and processed/derived flow arrays for Porto and Melbourne (`porto_graph.graphml`, `porto_barriers.geojson`, `porto_flow.npy`, `porto_real_temporal_flows.npy`, `porto_flow_mixed_grade_clean.npy`, `porto_flow_selfloop_resnapped.npy`, `melbourne_expanded_graph.graphml`, `melbourne_barriers.geojson`, `melbourne_expanded_flow.npy`).
- `results/`: Authoritative CSV/JSON outputs corresponding to Tables 1--11 (`ceus_revision_stats.json`, `osm_cw_and_selfloop_audit.json`, etc.).

## 3. Reproducing All Tests and Experiments

All commands below should be run from the archive root directory:

0. **Automated Invariant & Geometry Tests (runs from packaged `data/processed/`, ~10 s):**
   ```bash
   python tests/test_invariants.py
   ```
1. **Synthetic Benchmark Validation (Tables 1--2, Figures 3--6):**
   ```bash
   cd code && python run_main.py && cd ..
   ```
2. **Solver Scaling & Galerkin Hierarchy (Tables 4--5, Figure 7b):**
   ```bash
   python scripts/run_scaling.py
   ```
3. **Stokes--Fenwick Index (Table 3, Figure 7a):**
   ```bash
   g++ -O2 -std=c++17 code/stokes_fenwick.cpp -o stokes_fenwick
   ./stokes_fenwick > results/fenwick.csv
   ```
4. **OSM CW / Self-Loop Audit, Porto, TopAZP, Corridors, Diurnal Dynamics & Melbourne Validation (Tables 6--11, Figures 8--12):**
   ```bash
   python scripts/make_barrier_figure.py
   python scripts/run_cw_audit_and_selfloop_sensitivity.py
   python scripts/make_porto_figs.py
   python scripts/run_porto_topazp_and_24h.py
   python scripts/run_melbourne_benchmark.py
   python scripts/run_ceus_revision_benchmarks.py
   python scripts/run_porto_corridor_analysis.py
   ```
5. **Regenerate Publication Figures:**
   ```bash
   python scripts/make_figs.py
   python scripts/update_all_figs_and_macros.py
   ```

## 4. Data Provenance & Raw UCI Trajectory Setup

- **Road Networks:** OpenStreetMap contributors via `osmnx` (Open Database License, ODbL).
- **Porto Taxi Trajectories:** ECML/PKDD 2015 Taxi Service Trajectory Dataset, UCI Machine Learning Repository (`https://doi.org/10.24432/C55W25`), introduced alongside Moreira-Matias, L., Gama, J., Ferreira, M., Mendes-Moreira, J., & Damas, L. (2013), *IEEE Transactions on Intelligent Transportation Systems*, 14(3), 1393--1402 (`https://doi.org/10.1109/TITS.2013.2262376`).
- **Raw CSV Exclusion, Workflow Matrix & Download Instructions (~1.81 GiB uncompressed):** To keep this archive portable (~2 MB), the raw UCI file `train.csv` is omitted. Both the base pre-extracted flows (`porto_flow.npy`, `porto_real_temporal_flows.npy`, `porto_gps_diagnostics.json`) and the two derived GPS sensitivity arrays (`porto_flow_mixed_grade_clean.npy`, `porto_flow_selfloop_resnapped.npy`) are bundled in `data/processed/`. When `data/raw/train.csv` is absent, all unit tests, Table 9 corridor + mixed-grade sensitivity audits, and `K_loop` self-loop sensitivity audits automatically load these packaged arrays instead of reading `train.csv`; only regenerating raw GPS flows or per-ping KD-tree counts from scratch requires downloading `train.csv`:

  | Task / Script | Requires raw `data/raw/train.csv`? | Data used when raw CSV is absent |
  | --- | --- | --- |
  | Unit tests (`tests/test_invariants.py`) | No | `data/processed/*.graphml`, `*.geojson`, `*.npy` |
  | Synthetic, Stokes--Fenwick, Galerkin & Melbourne benchmarks (`code/run_main.py`, `code/stokes_fenwick.cpp`, `scripts/run_scaling.py`, `scripts/run_melbourne_benchmark.py`) | No | Synthetic grids + Melbourne processed files |
  | Porto zoning, 24-bin diurnal dynamics & barrier sensitivity (`scripts/run_ceus_revision_benchmarks.py`, `scripts/run_porto_topazp_and_24h.py`) | No (GPS ping scan loads `results/porto_gps_diagnostics.json`) | `porto_graph.graphml`, `porto_barriers.geojson`, `porto_flow.npy`, `porto_real_temporal_flows.npy` |
  | Table 9 corridor + mixed-grade sensitivity (`scripts/run_porto_corridor_analysis.py`) | No | `porto_flow.npy` + `porto_flow_mixed_grade_clean.npy` |
  | Closed-way `K_loop` self-loop audit (`scripts/run_cw_audit_and_selfloop_sensitivity.py`) | No | `porto_flow_selfloop_resnapped.npy` + `melbourne_expanded_flow.npy` |
  | Re-extract raw GPS flows & ping-level KD-tree diagnostics from scratch (`scripts/prepare_porto.py`, raw-CSV branch of `run_ceus_revision_benchmarks.py` / `run_porto_corridor_analysis.py` / `run_cw_audit_and_selfloop_sensitivity.py`) | Yes | -- (recomputes `.npy` and JSON directly from raw CSV) |

  To recompute all raw GPS flows and ping-level diagnostics from scratch:
  1. Download `train.csv.zip` from `https://doi.org/10.24432/C55W25`.
  2. Unzip and place the file at `data/raw/train.csv`.
  3. Verify exact file integrity: size `1,942,848,724` bytes, SHA-256 `2891d03ea99ce0fc203daedd434848a1a8baa7a8fb6da10f8d7ff26559efff6d`.
  4. Run `python scripts/prepare_porto.py`, `python scripts/run_ceus_revision_benchmarks.py`, `python scripts/run_porto_corridor_analysis.py`, and `python scripts/run_cw_audit_and_selfloop_sensitivity.py`.

## 5. Software Environment, Data Retrieval Dates, Parameters, and Random Seeds

- **Tested Library & Compiler Versions:** Python `3.13.2` (64-bit), `osmnx==2.1.1`, `networkx==3.4.2`, `shapely==2.1.2` (`GEOS 3.13.1`), `pyproj==3.8.0`, `scipy==1.16.2`, `numpy==2.2.4`, `pandas==2.2.3`, `h3==4.5.0`, `matplotlib==3.10.7`, `seaborn==0.13.2`, and `g++ -O2 -std=c++17` (Stokes--Fenwick benchmark on regular `H x W` hole-free grid-face complexes: `200,000` random updates followed by `300` sampled rectangle cross-checks per configuration).
- **OpenStreetMap Retrieval Dates & Bounding Boxes:**
  - **Central Porto (`porto_graph.graphml`):** `[-8.65, -8.58]` deg lon, `[41.13, 41.17]` deg lat (`drive` network), retrieved `2026-10-09 19:56:13` (`OSMnx 2.1.1`).
  - **Central Melbourne (`melbourne_expanded_graph.graphml`):** `[144.925, 144.995]` deg lon, `[-37.840, -37.790]` deg lat (`drive` network), retrieved `2026-10-11 15:15:11` (`OSMnx 2.1.1`; `154` grade-separated links across `144` bridges and `14` tunnels, `4` dual-tagged).
  - **OSM Polygon Barrier Layers (`porto_barriers.geojson`, `melbourne_barriers.geojson`):** extracted `2026-12-03` covering water bodies, parks/woodlands, and rail/cemetery landuse tags. Note that road graphs (`2026-10-09`, `2026-10-11`) and barrier layers (`2026-12-03`) were retrieved at distinct OpenStreetMap timestamps; both snapshot sets are bundled in `data/processed/` so the resulting complexes match the manuscript exactly.
- **Coordinate Reference Systems, Data Filtering & Timezone:**
  - **Porto:** `EPSG:3763` (ETRS89 / PT-TM06, meters) for polygon areas, overlap ratios, KD-tree edge-midpoint snapping (`r = 500 m`), and strict three-way projected chord orientation signs `sgn_0((p_{i+1}-p_i) . v_e) in {-1, 0, +1}` (assigning `0` whenever projected displacement vanishes; across `727,989` steps, `7,880` or `1.08%` have dot product `0`, all `7,880` being exact zero-length dwells with `0` non-zero orthogonal steps). Both `scripts/prepare_porto.py` and `scripts/run_ceus_revision_benchmarks.py` read `MISSING_DATA` directly from CSV: in the first `22,034` rows (`porto_flow.npy`, `20,000` matched trips: `90.77%` of scanned records, `92.36%` of `21,654` valid `>= 2`-fix trajectories), `MISSING_DATA=True` count is `0`, `94` empty, `286` single-fix; in-box snapping rates are `97.89%` (`100 m`), `99.41%` (`200 m`), `99.88%` (`500 m`) over the `661,852` in-box fixes of the `20,000` matched trips (`97.88%`, `99.40%`, `99.87%` over all `661,923` in-box fixes of `22,034` scanned records). Under the 2D midpoint snapping ambiguity audit (`results/porto_gps_diagnostics.json`), `2.04%` (`14,882`) of originating steps have a mixed-elevation (`E_ground` vs. `E_grade`) near-tie (`d2 - d1 <= 15 m` or `d2/d1 <= 1.25`); excluding them preserves `cos(h, h_clean) = 0.9967` and `cos(h|_{E_grade}, h_clean|_{E_grade}) = 0.9907`. In the first `80,000` rows (`porto_real_temporal_flows.npy`, `F in R^{E x 24}`, `72,953` matched trips: `91.19%` of scanned rows, `92.68%` of `78,719` valid `>= 2`-fix rows), `MISSING_DATA=True` count is `0`, `297` empty, `984` single-fix, binned by originating fix hour-of-day (`00:00`--`23:00` `Europe/Lisbon`) over `2013-07-01 01:00` to `2013-07-17 17:42` without day-count normalization (bins `01:00`--`16:00` pool 17 full days; `17:00` pools 16 full days + 42 min; `00:00` and `18:00`--`23:00` pool 16 days). Diurnal certificates in Table/Figure 10d use a 50-zone `Graph-Voronoi` partition (`seed = 101`).
  - **Melbourne:** `EPSG:7855` (GDA2020 / MGA Zone 55, meters) for polygon areas, overlap ratios, and synthetic routed trips (`seed = 2026`, `20,000` shortest-path trips).
  - **H3-Derived, Connectivity-Adjusted Baseline (`h3==4.5.0`):** Building on Uber H3 (`https://www.uber.com/blog/h3/` and `https://uber.github.io/h3-py/`), vertices are assigned to H3 hexagonal cells at resolutions `7`, `8`, and `9` via `h3.latlng_to_cell` on WGS84 coordinates, and any disconnected cell induced subgraph `G[V_i]` is split into its connected components so every zone is connected.
- **Polygonization, Self-Loop Audit & Barrier-Filtering Rules (`src/barriers.py`):**
  - Opposite directed street arcs are merged via `ox.convert.to_undirected(G)` while preserving parallel street segments (`31` duplicates in Porto, `47` in Melbourne) and separating ground links (`E_ground`) from bridges/tunnels (`E_grade`).
  - Excluded self-loops (`u == v`) number `10` directed records (`8` undirected closed ways + `2` reverse arcs) in Porto and `7` (`6` + `1`) in Melbourne; all `8` Porto loops (`162.6`--`959.1 m^2`) and all `6` Melbourne loops (`95.9`--`5,953.3 m^2`) are ground-level `deg = 1` turnarounds bounding sub-threshold disks (`results/osm_cw_and_selfloop_audit.json`), so retaining them via `build_osm_cw_complex_with_selfloops` leaves fine `beta_1` (`104`, `132`) and harmonic shares (`11.05%`, `12.64%`) unchanged.
  - Ground-level centerlines are rounded to `1e-7` deg, planar-noded, and verified against `polygonize(unary_union(ground_lines))` via exact normalized WKB equality and `0.0` symmetric-difference area, with `100%` exterior segment mapping (`0` partial edge traversals) in `d2`.
  - Non-disk annular faces (`len(poly.interiors) > 0`) are excluded unconditionally; default barrier filter removes ground polygons with metric area `>= 1.0 ha` (`10,000 m^2`) and barrier overlap `>= 30%`, with sensitivity sweeps at `(0.5 ha, 20%)` and `(2.0 ha, 40%)`.
- **Deterministic Random Seeds & Optimizer Hyperparameters:**
  - Synthetic 1,800 benchmark (`code/run_main.py`, `results/main_meta.json`): single generator `SEED = 20261009`, `rng = np.random.default_rng(20261009)` used sequentially for the 3 synthetic flows and 600 Voronoi/square-tile zonings (`np.random.default_rng(11)` in `scripts/make_figs.py` for Fig. 3 schematic).
  - C++ Stokes--Fenwick benchmark (`code/stokes_fenwick.cpp`): `std::mt19937_64 rng(12345)` across `200,000` random updates and `300` sampled queries per configuration.
  - Passive `Graph-Voronoi` (Tables 6, 7, 9, and 10): sequential draws from `np.random.default_rng(2026)` across scales (`m in [10, 25, 50, 100]` for Porto; `m in [25, 50, 100]` for Melbourne), with Table 10 advancing cleanly to the identical `m = 50` seed state.
  - Melbourne routed trip flow (`scripts/prepare_melbourne_expanded.py`): `seed = 2026` (`20,000` shortest-path trips).
  - `Classical AZP` & `TopAZP` (Tables 7, 8, 9, and 10): seeds `1000 + m + trial` (Porto) and `2000 + m + trial` (Melbourne) for `trial in {0, 1, 2, 3, 4}`, `max_iter = 120`, `temp_init = 5e-4`, `cooling = 0.96`, `lambda_bal = 0.05`, `mu_topo = 0.05`.
"""

REPRODUCIBILITY_MANIFEST = {
    "manuscript_journal": "Computers, Environment and Urban Systems",
    "software_versions": {
        "python": "3.13.2",
        "osmnx": "2.1.1",
        "networkx": "3.4.2",
        "shapely": "2.1.2",
        "geos": "3.13.1",
        "pyproj": "3.8.0",
        "scipy": "1.16.2",
        "numpy": "2.2.4",
        "pandas": "2.2.3",
        "h3": "4.5.0",
        "matplotlib": "3.10.7",
        "seaborn": "0.13.2",
        "cpp_compiler": "g++ -O2 -std=c++17",
    },
    "dependency_files": {
        "requirements.txt": "Minimum tested library bounds",
        "requirements-pins.txt": "10 direct top-level exact version pins",
        "requirements-lock.txt": "28-package complete transitive dependency closure verified in Python 3.13.2",
    },
    "raw_uci_dataset": {
        "doi": "10.24432/C55W25",
        "expected_path": "data/raw/train.csv",
        "size_bytes": 1942848724,
        "sha256": "2891d03ea99ce0fc203daedd434848a1a8baa7a8fb6da10f8d7ff26559efff6d",
        "included_in_zip": False,
        "packaged_derived_arrays": [
            "data/processed/porto_flow.npy",
            "data/processed/porto_real_temporal_flows.npy",
            "data/processed/porto_flow_mixed_grade_clean.npy",
            "data/processed/porto_flow_selfloop_resnapped.npy",
        ],
        "note": "Omitted for size; bundled data/processed/*.npy arrays and results/porto_gps_diagnostics.json allow all unit tests, benchmarks, Table 9 corridor/mixed-grade checks, and K_loop self-loop sensitivity scripts to run without raw CSV.",
    },
    "osm_retrieval_dates": {
        "porto_graph_graphml": "2026-10-09 19:56:13",
        "melbourne_expanded_graph_graphml": "2026-10-11 15:15:11",
        "barrier_geojson_layers": "2026-12-03",
        "note": "Road networks (2026-10-09, 2026-10-11) and polygon barriers (2026-12-03) were retrieved at distinct OSM snapshots and are both bundled in data/processed/.",
    },
    "study_extents_wgs84": {
        "porto_bbox": [-8.65, 41.13, -8.58, 41.17],
        "melbourne_bbox": [144.925, -37.840, 144.995, -37.790],
    },
    "coordinate_reference_systems": {
        "porto_metric": "EPSG:3763",
        "melbourne_metric": "EPSG:7855",
        "melbourne_grade_links": "154 unique (144 bridges, 14 tunnels, 4 dual-tagged)",
        "porto_timezone": "Europe/Lisbon",
        "porto_missing_data_true_count": {"first_22034_rows": 0, "first_80000_rows": 0},
        "porto_cohort_retention_and_snapping": {
            "matched_of_scanned_22034_pct": 90.77,
            "matched_of_valid_ge2_21654_pct": 92.36,
            "matched_20k_in_bbox_snap_pct": {"100m": 97.89, "200m": 99.41, "500m": 99.88, "in_bbox_fixes": 661852},
            "scanned_22034_in_bbox_snap_pct": {"100m": 97.88, "200m": 99.40, "500m": 99.87, "in_bbox_fixes": 661923},
        },
        "gps_flow_sign_rule": "sgn_0((p_{i+1}-p_i).v_e) in {-1, 0, +1} (7,880 or 1.08% zero-dot steps, all 7,880 exact zero-length dwells, 0 nonzero orthogonal)",
        "gps_mixed_grade_midpoint_audit": "2.04% (14,882 originating steps) with mixed-elevation top-2 near-tie (d2-d1 <= 15m or d2/d1 <= 1.25); excluding preserves cos(h)=0.9967 and cos(h_grade)=0.9907",
        "uber_h3_rule": "H3-derived connectivity-adjusted baseline: h3-py 4.5.0 latlng_to_cell on vertex WGS84 coordinates split into connected subgraphs G[V_i]",
        "porto_diurnal_partition": "50-zone Graph-Voronoi (seed=101)",
        "porto_diurnal_profile": "24 hour-of-day bins aggregated from 2013-07-01 01:00 to 2013-07-17 17:42 (17 full days in 01:00-16:00, 16 full days + 42 min in 17:00, 16 days in 00:00 and 18:00-23:00)",
    },
    "polygonization_selfloop_and_barrier_parameters": {
        "undirected_conversion": "osmnx.convert.to_undirected(G)",
        "osm_selfloop_audit": {
            "porto": {"directed": 10, "undirected_ways": 8, "reverse_duplicates": 2, "all_deg1_ground_disks": True, "area_m2_range": [162.6, 959.1]},
            "melbourne": {"directed": 7, "undirected_ways": 6, "reverse_duplicates": 1, "all_deg1_ground_disks": True, "area_m2_range": [95.9, 5953.3]},
        },
        "coord_rounding_deg": 1e-7,
        "polygonize_input": "ground-level planar-noded centerlines only (grade-separated bridges/tunnels excluded from noding)",
        "exact_wkb_polygonize_verified": True,
        "d2_full_polyline_incidence_verified": True,
        "exclude_annular_polygons": True,
        "default_min_area_m2": 10000.0,
        "default_min_overlap": 0.30,
        "sensitivity_thresholds": [[0.5, 0.20], [1.0, 0.30], [2.0, 0.40]],
    },
    "random_seeds": {
        "synthetic_main_benchmark": 20261009,
        "synthetic_main_note": "Single np.random.default_rng(20261009) shared sequentially across the 3 synthetic flows and 600 zonings in code/run_main.py",
        "synthetic_fig3_schematic": 11,
        "stokes_fenwick_cpp_mt19937_64": 12345,
        "stokes_fenwick_protocol": "200,000 random edge updates then 300 sampled rectangle cross-checks per configuration",
        "city_voronoi_sequential": 2026,
        "porto_diurnal_voronoi": 101,
        "melbourne_routed_trips": 2026,
        "porto_azp_topazp": "1000 + m + trial (trial=0..4)",
        "melbourne_azp_topazp": "2000 + m + trial (trial=0..4)",
    },
}

REQUIREMENTS_TXT = """numpy>=1.26
scipy>=1.11
pandas>=2.1
networkx>=3.2
shapely>=2.0
pyproj>=3.6
osmnx>=1.9
h3>=4.0
matplotlib>=3.8
seaborn>=0.13
"""

FILES_TO_INCLUDE = [
    # lockfile & tests
    "requirements-pins.txt",
    "requirements-lock.txt",
    "tests/test_invariants.py",
    # src
    "src/__init__.py",
    "src/complex.py",
    "src/barriers.py",
    "src/hodge.py",
    "src/quotient.py",
    "src/certificates.py",
    "src/topazp.py",
    "src/dynamic_hodge.py",
    # code
    "code/hodge_zoning.py",
    "code/run_main.py",
    "code/stokes_fenwick.cpp",
    # scripts
    "scripts/build_osm_barriers.py",
    "scripts/make_barrier_figure.py",
    "scripts/run_cw_audit_and_selfloop_sensitivity.py",
    "scripts/run_scaling.py",
    "scripts/prepare_porto.py",
    "scripts/make_porto_figs.py",
    "scripts/run_advanced_experiments.py",
    "scripts/run_porto_topazp_and_24h.py",
    "scripts/prepare_melbourne_expanded.py",
    "scripts/run_melbourne_benchmark.py",
    "scripts/run_ceus_revision_benchmarks.py",
    "scripts/run_porto_corridor_analysis.py",
    "scripts/make_figs.py",
    "scripts/update_all_figs_and_macros.py",
    # processed data (no raw 1.81 GiB csv; includes exact extracted complexes, barriers & flow arrays)
    "data/processed/porto_graph.graphml",
    "data/processed/porto_barriers.geojson",
    "data/processed/porto_flow.npy",
    "data/processed/porto_real_temporal_flows.npy",
    "data/processed/porto_flow_mixed_grade_clean.npy",
    "data/processed/porto_flow_selfloop_resnapped.npy",
    "data/processed/melbourne_expanded_graph.graphml",
    "data/processed/melbourne_barriers.geojson",
    "data/processed/melbourne_expanded_flow.npy",
    # results
    "results/main.csv",
    "results/main_meta.json",
    "results/fenwick.csv",
    "results/scaling.csv",
    "results/scaling_meta.json",
    "results/hierarchy.csv",
    "results/hierarchy_meta.json",
    "results/barrier_filtering_summary.json",
    "results/osm_cw_and_selfloop_audit.json",
    "results/porto_hodge_summary.json",
    "results/porto_temporal_diagnostics.json",
    "results/porto_real_results.csv",
    "results/porto_gps_diagnostics.json",
    "results/frontier1_topazp_benchmark.csv",
    "results/porto_corridor_distortion.csv",
    "results/porto_corridor_summary.json",
    "results/topazp_sensitivity.csv",
    "results/barrier_threshold_sensitivity.csv",
    "results/frontier2_temporal_hodge.csv",
    "results/melbourne_expanded_hodge_summary.json",
    "results/melbourne_zoning_benchmark.csv",
    "results/ceus_revision_stats.json",
    # macros/bib for figure & table reproduction
    "refs.bib",
    "numbers.tex",
]

_USER_HOME_NAME = os.path.basename(os.path.expanduser("~"))
FORBIDDEN_TOKENS = (
    ([_USER_HOME_NAME] if _USER_HOME_NAME else [])
    + ["C:\\Users", "C:/Users", "ijgis", "tgis20", "Mouse2204", "tgis_revision", "build_tgis"]
)


def build_package():
    leaks = []
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for tok in FORBIDDEN_TOKENS:
            if tok.lower() in README_MD.lower():
                leaks.append(("README.md", tok))
        zf.writestr("README.md", README_MD)
        zf.writestr("requirements.txt", REQUIREMENTS_TXT)
        manifest_str = json.dumps(REPRODUCIBILITY_MANIFEST, indent=2)
        for tok in FORBIDDEN_TOKENS:
            if tok.lower() in manifest_str.lower():
                leaks.append(("REPRODUCIBILITY_MANIFEST.json", tok))
        zf.writestr("REPRODUCIBILITY_MANIFEST.json", manifest_str)
        for rel in FILES_TO_INCLUDE:
            full = os.path.join(ROOT_DIR, rel)
            if not os.path.exists(full):
                raise FileNotFoundError(f"Missing required archive file: {full}")
            if rel.endswith((".py", ".cpp", ".json", ".csv", ".md", ".txt", ".tex")):
                with open(full, "r", encoding="utf-8", errors="ignore") as fp:
                    txt = fp.read()
                for tok in FORBIDDEN_TOKENS:
                    if tok.lower() in txt.lower():
                        leaks.append((rel, tok))
            zf.write(full, arcname=rel)

    for blind_doc in ["main.tex", "highlights.tex"]:
        bpath = os.path.join(ROOT_DIR, blind_doc)
        if os.path.exists(bpath):
            with open(bpath, "r", encoding="utf-8", errors="ignore") as fp:
                btxt = fp.read()
            for tok in FORBIDDEN_TOKENS + ["Transactions in GIS", "Wiley"]:
                if tok.lower() in btxt.lower():
                    leaks.append((blind_doc, tok))

    for stale_check in [
        ("README.md", README_MD),
        ("REPRODUCIBILITY_MANIFEST.json", json.dumps(REPRODUCIBILITY_MANIFEST)),
    ]:
        for tok in ["Transactions in GIS", "Wiley"]:
            if tok.lower() in stale_check[1].lower():
                leaks.append((stale_check[0], tok))

    for pub_doc in ["title_page.tex"]:
        ppath = os.path.join(ROOT_DIR, pub_doc)
        if os.path.exists(ppath):
            with open(ppath, "r", encoding="utf-8", errors="ignore") as fp:
                ptxt = fp.read()
            for tok in ["Transactions in GIS", "Wiley"]:
                if tok.lower() in ptxt.lower():
                    leaks.append((pub_doc, tok))

    size_mb = os.path.getsize(OUT_ZIP) / (1024 * 1024)
    print(f"Created {OUT_ZIP} ({size_mb:.2f} MB, {len(FILES_TO_INCLUDE) + 3} files)")

    # Post-write readback scan across every text entry in OUT_ZIP
    zip_tokens = FORBIDDEN_TOKENS + ["Transactions in GIS", "Wiley"]
    with zipfile.ZipFile(OUT_ZIP, "r") as zf_check:
        for name in zf_check.namelist():
            if name.endswith((".py", ".cpp", ".json", ".csv", ".md", ".txt", ".tex", ".bib")):
                content = zf_check.read(name).decode("utf-8", errors="ignore")
                if name == "refs.bib":
                    # Preserve legitimate bibliography venue citation for kim2026
                    content = content.replace("journal = {Transactions in GIS},", "")
                low = content.lower()
                for tok in zip_tokens:
                    if tok.lower() in low:
                        leaks.append((f"zip:{name}", tok))

    if leaks:
        print("WARNING - potential identifying/stale tokens found:", leaks)
        raise RuntimeError(f"Hygiene scan failed: {leaks}")
    else:
        print("Hygiene scan PASSED: 0 identifying/stale tokens found.")


if __name__ == "__main__":
    build_package()
