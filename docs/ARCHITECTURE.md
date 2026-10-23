# Repository Architecture & Directory Structure

```
d:/paper_source/paper/
├── config/                  # Experiment configuration files
│   ├── synthetic.json       # Benchmark hyperparameters (grid, flows, zonings)
│   └── porto.json           # Real-world Porto taxi experiment configuration
│
├── data/                    # Datasets storage
│   ├── raw/                 # Downloaded raw CSVs (e.g., train.csv)
│   ├── processed/           # Cached graphs (GraphML) & map-matched flows
│   └── README.md            # Data download & setup instructions
│
├── docs/                    # Documentation & Paper
│   ├── THEORY.md            # Mathematical proofs & theorems overview
│   ├── ARCHITECTURE.md      # Codebase guide & pipelines
│   └── paper/               # LaTeX paper source & compiled PDF
│
├── src/                     # Core Python library
│   ├── __init__.py          # Package initialization
│   ├── complex.py           # Planar cell complex & homology (beta_1, H basis)
│   ├── quotient.py          # Cellular quotient, chain maps P0/P1, Euler gate
│   ├── hodge.py             # Orthogonal Hodge decomposition solvers
│   ├── certificates.py      # Energy sandwich & spurious leakage bounds
│   ├── hodge_zoning.py      # Facade module for backward compatibility
│   └── index/
│       └── stokes_fenwick.cpp # Dynamic 2D Fenwick tree circulation index (C++)
│
├── scripts/                 # Runnable scripts & pipelines
│   ├── run_synthetic.py     # Reproduces Experiment A (Theorems 1-3)
│   ├── run_scaling.py       # Reproduces Experiments B & D (Sparse solves & Galerkin)
│   ├── make_figs.py         # Generates publication-ready figures & LaTeX macros
│   ├── prepare_porto.py     # Pipeline for real-world Porto mobility data
│   └── test/                # Unit & integration test suite
│       ├── sanity.py        # Fast smoke test
│       ├── test_complex.py  # Tests on chain property and homology
│       └── test_theorems.py # Tests verifying Theorems 1, 2, 3
│
├── results/                 # Output CSVs, metadata, and logs
└── figs/                    # Output publication PDF figures
```

## Quick Start Commands

### 1. Run Unit Tests
```bash
python scripts/test/sanity.py
python -m unittest discover -s scripts/test
```

### 2. Run Synthetic Experiment Pipeline
```bash
python scripts/run_synthetic.py --config config/synthetic.json
python scripts/run_scaling.py
python scripts/make_figs.py
```

### 3. Compile C++ Stokes-Fenwick Index
```bash
g++ -O2 src/index/stokes_fenwick.cpp -o stokes_fenwick
./stokes_fenwick
```
