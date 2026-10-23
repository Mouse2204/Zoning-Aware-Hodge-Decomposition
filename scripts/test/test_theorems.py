"""
scripts/test/test_theorems.py - Unit tests verifying Theorems 1, 2, and 3.
"""
import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.complex import build_complex, betti1, harmonic_basis
from src.quotient import quotient, voronoi_zoning, zones_contractible
from src.hodge import hodge, make_flow
from src.certificates import compute_certificates


class TestTheorems(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)
        self.holes = [(6, 9, 7, 12), (18, 22, 5, 8), (14, 17, 20, 25)]
        self.K = build_complex(30, self.holes)
        self.f, self.H = make_flow(self.K, self.rng)
        self.g, self.c, self.h, self.phi = hodge(self.K.d1, self.K.d2, self.f)
        self.flow_dict = dict(f=self.f, g=self.g, c=self.c, h=self.h, phi=self.phi, z=self.f - self.g)

    def test_theorem_1_topology(self):
        """Theorem 1: If all zones contractible, beta_1(K_Z) == beta_1(K)."""
        # Pick 32 seeds: with m=32 Voronoi zones are contractible
        for _ in range(5):
            lab = voronoi_zoning(self.K, 32, self.rng)
            is_contr, _ = zones_contractible(self.K, lab)
            if is_contr:
                Q = quotient(self.K, lab)
                b1Z = betti1(Q.d1, Q.d2)
                self.assertEqual(b1Z, 3, "Theorem 1 violated: contractible zoning altered beta_1!")
                break

    def test_theorems_2_and_3_energy_and_leakage(self):
        """Theorems 2 & 3: Sandwich bounds and leakage upper bound."""
        for m in [8, 16, 32]:
            lab = voronoi_zoning(self.K, m, self.rng)
            Q = quotient(self.K, lab)
            res = compute_certificates(self.K, Q, self.flow_dict)
            checks = res["checks"]
            self.assertTrue(checks["ok_up"], f"Upper bound failed at m={m}")
            self.assertTrue(checks["ok_lo"], f"Lower bound failed at m={m}")
            self.assertTrue(checks["ok_leak"], f"Leakage bound failed at m={m}")
            self.assertTrue(checks["ok_hdiff"], f"Harmonic diff bound failed at m={m}")
            self.assertTrue(checks["ok_hmono"], f"Harmonic monotonicity failed at m={m}")
            self.assertTrue(checks["ok_tot"], f"Flow norm contraction failed at m={m}")


if __name__ == "__main__":
    unittest.main()
