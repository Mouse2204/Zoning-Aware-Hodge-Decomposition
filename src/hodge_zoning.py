"""
src/hodge_zoning.py - Backward-compatible facade module.
"""
from src.complex import Complex, build_complex, betti1, harmonic_basis, adjacency, components
from src.quotient import Quotient, quotient, zones_contractible, voronoi_zoning, tile_zoning, relabel
from src.hodge import hodge, sparse_hodge, smooth_field, make_flow
from src.certificates import compute_certificates

__all__ = [
    "Complex", "build_complex", "betti1", "harmonic_basis", "adjacency", "components",
    "Quotient", "quotient", "zones_contractible", "voronoi_zoning", "tile_zoning", "relabel",
    "hodge", "sparse_hodge", "smooth_field", "make_flow",
    "compute_certificates",
]
