# Reproducibility Package: Zoning-Aware Hodge Decomposition of Urban Flows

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
