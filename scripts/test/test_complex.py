"""
scripts/test/test_complex.py - Unit tests for Cell Complex and Chain Map properties.
"""
import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.complex import build_complex, betti1, harmonic_basis
from src.quotient import quotient, voronoi_zoning, tile_zoning


class TestComplex(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.holes = [(6, 9, 7, 12), (18, 22, 5, 8), (14, 17, 20, 25)]
        self.K = build_complex(30, self.holes)

    def test_chain_property(self):
        """Verify d1 @ d2 == 0 on the fine cell complex."""
        max_diff = abs(self.K.d1 @ self.K.d2).max()
        self.assertEqual(max_diff, 0)

    def test_betti_number(self):
        """Verify beta_1 equals the number of topological holes."""
        b1 = betti1(self.K.d1, self.K.d2)
        self.assertEqual(b1, 3)

    def test_harmonic_basis(self):
        """Verify harmonic basis is orthonormal and lies in ker d1 and ker d2^T."""
        H = harmonic_basis(self.K.d1, self.K.d2)
        self.assertEqual(H.shape[1], 3)
        # Check orthonormality
        gram = H.T @ H
        np.testing.assert_allclose(gram, np.eye(3), atol=1e-10)
        # Check kernel conditions
        self.assertLess(np.abs(self.K.d1 @ H).max(), 1e-10)
        self.assertLess(np.abs(self.K.d2.T @ H).max(), 1e-10)

    def test_quotient_chain_map(self):
        """Verify chain map identities on quotient complex (Lemma 2)."""
        lab = voronoi_zoning(self.K, 16, self.rng)
        Q = quotient(self.K, lab)
        # d1_Z @ d2_Z == 0
        self.assertEqual(abs(Q.d1 @ Q.d2).max(), 0)
        # d1_Z @ P1 == P0 @ d1
        diff = abs(Q.d1 @ Q.P1 - Q.P0 @ self.K.d1).max()
        self.assertEqual(diff, 0)


if __name__ == "__main__":
    unittest.main()
