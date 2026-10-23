"""
scripts/test/sanity.py - Fast sanity check for the modularized codebase.
"""
import sys
import os
import time
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.complex import build_complex, betti1
from src.hodge import hodge, make_flow
from src.quotient import quotient, voronoi_zoning, zones_contractible
from src.certificates import compute_certificates


def main():
    print("=== Running Quick Sanity Check ===")
    rng = np.random.default_rng(0)
    holes = [(6, 9, 7, 12), (18, 22, 5, 8), (14, 17, 20, 25)]
    K = build_complex(30, holes)
    print(f"[1] Complex built: |V|={K.V}, |E|={K.E}, |F|={K.F}")
    
    t0 = time.time()
    b1 = betti1(K.d1, K.d2)
    print(f"[2] Betti number computed: beta_1={b1} in {time.time()-t0:.3f}s")
    assert b1 == 3, f"Expected beta_1=3, got {b1}"
    
    f, H = make_flow(K, rng)
    g, c, h, phi = hodge(K.d1, K.d2, f)
    total_energy = g @ g + c @ c + h @ h
    print(f"[3] Hodge energies: grad={g@g:.2f}, curl={c@c:.2f}, harm={h@h:.2f}, sum={total_energy:.2f}, ||f||^2={f@f:.2f}")
    assert abs(total_energy - f @ f) < 1e-7, "Orthogonal Hodge decomposition energy conservation failed!"
    
    lab = voronoi_zoning(K, 40, rng)
    Q = quotient(K, lab)
    is_contr, n_bad = zones_contractible(K, lab)
    b1Z = betti1(Q.d1, Q.d2)
    print(f"[4] Quotient: m={Q.m}, cross_edges={Q.EZ}, contractible={is_contr} (bad={n_bad}), beta_1(K_Z)={b1Z}")
    
    flow_dict = dict(f=f, g=g, c=c, h=h, phi=phi, z=f - g)
    cert = compute_certificates(K, Q, flow_dict)
    print(f"[5] Certificates: E_Z={cert['EZ']:.2f}, E_cross={cert['Ecross']:.2f}, Delta={cert['Delta']:.2f}, leak={cert['leakE']:.2f}")
    assert cert["checks"]["ok_up"], "Upper bound failed!"
    assert cert["checks"]["ok_lo"], "Lower bound failed!"
    assert cert["checks"]["ok_leak"], "Leakage bound failed!"
    print("=== Sanity Check Passed Successfully! ===")


if __name__ == "__main__":
    main()
