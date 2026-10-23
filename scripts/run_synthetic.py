"""
scripts/run_synthetic.py - Main runner for Experiment A (Theorems 1-3 verification).
Reads configuration from config/synthetic.json.
"""
import sys
import os
import json
import time
import csv
import argparse
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.complex import build_complex, betti1, harmonic_basis
from src.quotient import quotient, voronoi_zoning, tile_zoning, zones_contractible, relabel
from src.hodge import hodge, make_flow
from src.certificates import compute_certificates


def parse_args():
    parser = argparse.ArgumentParser(description="Run synthetic Hodge zoning experiments.")
    parser.add_argument("--config", type=str, default="config/synthetic.json", help="Path to config JSON file")
    parser.add_argument("--zonings", type=int, default=None, help="Override number of zonings per setting")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = json.load(f)
    
    seed = cfg.get("seed", 20261009)
    rng = np.random.default_rng(seed)
    
    L = cfg["grid"]["L"]
    holes = [tuple(h) for h in cfg["grid"]["holes"]]
    K = build_complex(L, holes)
    beta1 = betti1(K.d1, K.d2)
    H = harmonic_basis(K.d1, K.d2)
    
    nflows = cfg["flows"]["nflows"]
    flows = []
    for _ in range(nflows):
        f, _ = make_flow(K, rng, noise=cfg["flows"]["noise"], harm_scale=cfg["flows"]["harm_scale"])
        g, c, h, phi = hodge(K.d1, K.d2, f)
        flows.append(dict(f=f, g=g, c=c, h=h, phi=phi, z=f - g))
        
    print(f"Cell complex built: |V|={K.V}, |E|={K.E}, |F|={K.F}, beta_1={beta1}")
    
    NZ = args.zonings if args.zonings is not None else cfg["zonings"]["num_zonings_per_setting"]
    vor_seeds = cfg["zonings"]["voronoi_seeds"]
    tile_sides = cfg["zonings"]["tile_sides"]
    
    families = [("voronoi", m) for m in vor_seeds] + [("tile", s) for s in tile_sides]
    rows = []
    t0 = time.time()
    
    for fam, par in families:
        for t in range(NZ):
            lab = voronoi_zoning(K, par, rng) if fam == "voronoi" else tile_zoning(K, par, rng)
            lab = relabel(lab)
            Q = quotient(K, lab)
            contractible, nbad = zones_contractible(K, lab)
            b1Z = betti1(Q.d1, Q.d2)
            HZ = harmonic_basis(Q.d1, Q.d2)
            
            for k, fl in enumerate(flows):
                cert = compute_certificates(K, Q, fl)
                G = HZ.T @ (Q.P1 @ H) if HZ.shape[1] and H.shape[1] else np.zeros((0, 0))
                sv = np.linalg.svd(G, compute_uv=False) if G.size else np.array([0.0])
                
                row = dict(
                    fam=fam, par=par, trial=t, flow=k, m=Q.m, EZ_edges=Q.EZ,
                    contractible=int(contractible), nbad=nbad, beta1Z=b1Z,
                    sv_min=float(sv.min()) if G.size else 0.0,
                    E=cert["E"], Ecross=cert["Ecross"], Eint=cert["Eint"],
                    Delta=cert["Delta"], EZ=cert["EZ"], lower=cert["lower"],
                    leakE=cert["leakE"], div_res=cert["div_res"], grad_eq=cert["grad_eq"],
                    hnorm=cert["hnorm"], Phnorm=cert["Phnorm"], hZznorm=cert["hZznorm"],
                    hdiff=cert["hdiff"],
                    hZ_energy=float(cert["hZ"] @ cert["hZ"]),
                    cZ_energy=float(cert["cZ"] @ cert["cZ"]),
                    h_energy=float(fl["h"] @ fl["h"]),
                    c_energy=float(fl["c"] @ fl["c"]),
                    total_in=cert["total_in"], total_out=cert["total_out"]
                )
                rows.append(row)
        print(f"[{fam} {par}] Done in {time.time()-t0:.1f}s", flush=True)

    results_dir = cfg["output_paths"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    out_csv = cfg["output_paths"]["main_csv"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        
    out_meta = cfg["output_paths"]["main_meta"]
    json.dump(
        dict(seed=seed, L=L, holes=holes, V=K.V, E=K.E, F=K.F, beta1=int(beta1), nflows=nflows, NZ=NZ),
        open(out_meta, "w")
    )
    print(f"Saved {len(rows)} rows to {out_csv} and metadata to {out_meta}")


if __name__ == "__main__":
    main()
