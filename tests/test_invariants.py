"""
tests/test_invariants.py
Automated unit test suite verifying discrete exterior calculus identities,
OSM polygonization and d2 incidence geometry, self-loop CW extension invariance,
chain-map commutation, Euler-vs-rank equivalence, and energy/leakage bounds.
Run with: python tests/test_invariants.py
"""
import os
import sys
import unittest

import numpy as np
from shapely import normalize
from shapely.ops import polygonize, unary_union

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.barriers import build_osm_cw_complex, build_osm_cw_complex_with_selfloops
from src.certificates import compute_certificates
from src.complex import betti1, build_complex
from src.hodge import hodge, make_flow
from src.quotient import quotient, relabel, verify_zones_homology, voronoi_zoning


class TestHodgeZoningInvariants(unittest.TestCase):
    def test_synthetic_chain_hodge_and_bounds(self):
        rng = np.random.default_rng(20261009)
        K = build_complex(16, [(4, 6, 4, 7)])
        b1 = betti1(K.d1, K.d2)
        self.assertEqual(b1, 1)
        self.assertEqual(abs(K.d1 @ K.d2).max(), 0)

        f, _ = make_flow(K, rng, noise=0.05, harm_scale=3.0)
        g, c, h, phi = hodge(K.d1, K.d2, f)
        self.assertLess(np.linalg.norm(f - (g + c + h)), 1e-10)
        self.assertLess(abs(g @ c), 1e-10)
        self.assertLess(abs(g @ h), 1e-10)
        self.assertLess(abs(c @ h), 1e-10)
        self.assertLess(float(np.abs(K.d1 @ h).max()), 1e-10)
        self.assertLess(float(np.abs(K.d2.T @ h).max()), 1e-10)

        flow_dict = {"f": f, "g": g, "c": c, "h": h, "phi": phi, "z": f - g}
        for _ in range(5):
            lab = relabel(voronoi_zoning(K, 12, rng))
            Q = quotient(K, lab)
            self.assertEqual(abs(Q.d1 @ Q.P1 - Q.P0 @ K.d1).max(), 0)
            self.assertEqual(abs(Q.d1 @ Q.d2).max(), 0)
            certs = compute_certificates(K, Q, flow_dict)
            self.assertTrue(all(certs["checks"].values()))
            z_hom = verify_zones_homology(K, lab)
            self.assertEqual(z_hom["euler_homology_mismatch"], 0)
            if z_hom["acyclic_contractible_zones"] == Q.m:
                self.assertEqual(betti1(Q.d1, Q.d2), b1)

    def test_porto_osm_geometry_selfloops_and_quotient(self):
        gpath = os.path.join(ROOT_DIR, "data/processed/porto_graph.graphml")
        bpath = os.path.join(ROOT_DIR, "data/processed/porto_barriers.geojson")
        fpath = os.path.join(ROOT_DIR, "data/processed/porto_flow.npy")
        tpath = os.path.join(ROOT_DIR, "data/processed/porto_real_temporal_flows.npy")

        K = build_osm_cw_complex(gpath, bpath, "EPSG:3763")
        self.assertEqual(K.V, 2738)
        self.assertEqual(K.E, 3858)
        self.assertEqual(K.F, 1017)
        self.assertEqual(K.b1, 104)
        self.assertTrue(K.barrier_summary["exact_wkb_polygonize_match"])
        self.assertTrue(K.barrier_summary["d2_full_geometry_verified"])
        self.assertEqual(K.barrier_summary["unmapped_face_segments"], 0)
        self.assertEqual(K.barrier_summary["partial_edge_traversals"], 0)

        # Normalized WKB and zero symmetric-difference area
        glines = [ls for ls, gr in zip(K.edge_geoms_ll, K.is_grade) if not gr]
        p_raw = list(polygonize(glines))
        p_uu = list(polygonize(unary_union(glines)))
        self.assertEqual(sorted(normalize(p).wkb for p in p_raw), sorted(normalize(p).wkb for p in p_uu))
        self.assertAlmostEqual(unary_union(p_raw).symmetric_difference(unary_union(p_uu)).area, 0.0, places=12)

        # General CW self-loop extension preserves beta_1 = 104 and harmonic energy/share
        K_loop, loop_eids = build_osm_cw_complex_with_selfloops(gpath, bpath, "EPSG:3763")
        self.assertEqual(len(loop_eids), 8)
        self.assertEqual(abs(K_loop.d1 @ K_loop.d2).max(), 0)
        self.assertEqual(betti1(K_loop.d1, K_loop.d2), 104)

        f = np.load(fpath)
        g, c, h, phi = hodge(K.d1, K.d2, f)
        eh_base = float(h @ h)
        sh_base = 100.0 * eh_base / float(f @ f)

        # Zero-extended flow on K_loop preserves E_h(K_loop) == E_h(K) and zero harmonic mass on loop edges
        f_loop_zero = np.r_[f, np.zeros(len(loop_eids), dtype=float)]
        _, _, h_l0, _ = hodge(K_loop.d1, K_loop.d2, f_loop_zero)
        eh_l0 = float(h_l0 @ h_l0)
        self.assertLess(abs(eh_l0 - eh_base), 1e-6)
        self.assertLess(abs(100.0 * eh_l0 / float(f_loop_zero @ f_loop_zero) - sh_base), 1e-9)
        self.assertLess(float(np.sum(h_l0[loop_eids] ** 2)), 1e-12)

        # Empirical re-snapped GPS flow on K_loop keeps harmonic energy on loop edges ~0 and share unchanged (11.05%)
        resnap_path = os.path.join(ROOT_DIR, "data/processed/porto_flow_selfloop_resnapped.npy")
        f_loop_resnap = np.load(resnap_path)
        _, _, h_lr, _ = hodge(K_loop.d1, K_loop.d2, f_loop_resnap)
        self.assertLess(float(np.sum(h_lr[loop_eids] ** 2)), 1e-12)
        sh_lr = 100.0 * float(h_lr @ h_lr) / float(f_loop_resnap @ f_loop_resnap)
        self.assertLess(abs(sh_lr - sh_base), 0.01)

        # Mixed-grade ambiguity filtered flow preserves harmonic vector alignment cos(h, h_clean) > 0.996
        clean_path = os.path.join(ROOT_DIR, "data/processed/porto_flow_mixed_grade_clean.npy")
        f_clean = np.load(clean_path)
        _, _, h_cl, _ = hodge(K.d1, K.d2, f_clean)
        cos_clean = float((h @ h_cl) / (np.linalg.norm(h) * np.linalg.norm(h_cl)))
        self.assertGreater(cos_clean, 0.996)

        fl = {"f": f, "g": g, "c": c, "h": h, "phi": phi, "z": f - g}
        rng = np.random.default_rng(101)
        lab = relabel(voronoi_zoning(K, 50, rng))
        Q = quotient(K, lab)
        certs = compute_certificates(K, Q, fl)
        self.assertTrue(all(certs["checks"].values()))
        self.assertEqual(verify_zones_homology(K, lab)["euler_homology_mismatch"], 0)

        # Diurnal Lipschitz stability bound check across all 23 transitions
        F_24 = np.load(tpath)
        H_cols = [hodge(K.d1, K.d2, F_24[:, t])[2] for t in range(F_24.shape[1])]
        for t in range(23):
            df_norm = float(np.linalg.norm(F_24[:, t + 1] - F_24[:, t]))
            dh_norm = float(np.linalg.norm(H_cols[t + 1] - H_cols[t]))
            self.assertLessEqual(dh_norm, df_norm * (1.0 + 1e-10))

    def test_melbourne_osm_geometry_and_selfloops(self):
        gpath = os.path.join(ROOT_DIR, "data/processed/melbourne_expanded_graph.graphml")
        bpath = os.path.join(ROOT_DIR, "data/processed/melbourne_barriers.geojson")
        K = build_osm_cw_complex(gpath, bpath, "EPSG:7855")
        self.assertEqual(K.V, 5444)
        self.assertEqual(K.E, 8539)
        self.assertEqual(K.F, 2964)
        self.assertEqual(K.b1, 132)
        self.assertTrue(K.barrier_summary["exact_wkb_polygonize_match"])
        self.assertTrue(K.barrier_summary["d2_full_geometry_verified"])

        K_loop, loop_eids = build_osm_cw_complex_with_selfloops(gpath, bpath, "EPSG:7855")
        self.assertEqual(len(loop_eids), 6)
        self.assertEqual(abs(K_loop.d1 @ K_loop.d2).max(), 0)
        self.assertEqual(K_loop.b1, 132)

        f_m = np.load(os.path.join(ROOT_DIR, "data/processed/melbourne_expanded_flow.npy"))
        _, _, h_m, _ = hodge(K.d1, K.d2, f_m)
        f_m_loop = np.r_[f_m, np.zeros(len(loop_eids), dtype=float)]
        _, _, h_ml, _ = hodge(K_loop.d1, K_loop.d2, f_m_loop)
        eh_m = float(h_m @ h_m)
        eh_ml = float(h_ml @ h_ml)
        self.assertLess(abs(eh_ml - eh_m), 1e-6)
        self.assertLess(
            abs(100.0 * eh_ml / float(f_m_loop @ f_m_loop) - 100.0 * eh_m / float(f_m @ f_m)),
            1e-9,
        )
        self.assertLess(float(np.sum(h_ml[loop_eids] ** 2)), 1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)

