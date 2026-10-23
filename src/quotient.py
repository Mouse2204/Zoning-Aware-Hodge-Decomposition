"""
src/quotient.py - Cellular Quotient Complex, Chain Maps, and Topology Gate
"""
import numpy as np
import scipy.sparse as sp
from collections import deque
from src.complex import adjacency, components


class Quotient:
    """Represents the cellular quotient complex K_Z = K / (A_1, ..., A_m)."""
    def __init__(self):
        self.lab = None
        self.m = None
        self.cross = None
        self.ce = None
        self.EZ = None
        self.P0 = None
        self.P1 = None
        self.d1 = None
        self.d2 = None
        self.keepF = None


def relabel(lab):
    """Relabels zone IDs to consecutive integers 0, ..., m-1."""
    _, new = np.unique(lab, return_inverse=True)
    return new


def voronoi_zoning(K, m, rng):
    """
    Graph-Voronoi zoning from m random seed nodes (multi-source BFS).
    Zones are connected by construction.
    """
    A = adjacency(K)
    indptr, indices = A.indptr, A.indices
    seeds = rng.choice(K.V, size=m, replace=False)
    lab = -np.ones(K.V, int)
    dq = deque()
    for i, s in enumerate(seeds):
        lab[s] = i
        dq.append(s)
    while dq:
        x = dq.popleft()
        for y in indices[indptr[x]:indptr[x + 1]]:
            if lab[y] < 0:
                lab[y] = lab[x]
                dq.append(y)
    return lab


def tile_zoning(K, s, rng):
    """
    Square tiles of side s with random offset, each tile split into connected components.
    """
    off_r, off_c = rng.integers(0, s, size=2)
    rc = K.coords
    tile = ((rc[:, 0] + off_r) // s) * (K.L // s + 2) + ((rc[:, 1] + off_c) // s)
    return components(K, tile)


def quotient(K, lab):
    """
    Builds the quotient complex K_Z and aggregation operators P0, P1.
    Verifies chain map identities:
      d1_Z @ P1 == P0 @ d1
      d1_Z @ d2_Z == 0
    """
    lab = relabel(lab)
    m = int(lab.max()) + 1
    u, v = K.edges[:, 0], K.edges[:, 1]
    cross = lab[u] != lab[v]
    ce = np.where(cross)[0]
    EZ = len(ce)
    
    P1 = sp.coo_matrix((np.ones(EZ), (np.arange(EZ), ce)), shape=(EZ, K.E)).tocsr()
    P0 = sp.coo_matrix((np.ones(K.V), (lab, np.arange(K.V))), shape=(m, K.V)).tocsr()
    
    if hasattr(K, 'faces') and K.faces is not None and len(K.faces) > 0:
        keepF = np.array([not (lab[a] == lab[b] == lab[d] == lab[e2]) for (a, b, d, e2) in K.faces], bool)
    else:
        P1_d2 = P1 @ K.d2
        keepF = np.asarray(abs(P1_d2).sum(axis=0) > 0).ravel()
    fidx = np.where(keepF)[0]
    d2Z = (P1 @ K.d2)[:, fidx]
    
    cu, cv = lab[u[ce]], lab[v[ce]]
    d1Z = sp.coo_matrix((np.r_[np.ones(EZ), -np.ones(EZ)],
                         (np.r_[cv, cu], np.r_[np.arange(EZ), np.arange(EZ)])),
                        shape=(m, EZ)).tocsr()
    
    Q = Quotient()
    Q.lab, Q.m, Q.cross, Q.ce, Q.EZ = lab, m, cross, ce, EZ
    Q.P0, Q.P1, Q.d1, Q.d2, Q.keepF = P0, P1, d1Z, d2Z, keepF
    
    # Assert exact chain map identities (Lemma 2)
    assert abs(d1Z @ d2Z).max() == 0, "Quotient complex boundary condition d1^Z @ d2^Z == 0 failed!"
    assert abs(d1Z @ P1 - P0 @ K.d1).max() == 0, "Chain map commutation d1^Z @ P1 == P0 @ d1 failed!"
    return Q


def zones_contractible(K, lab):
    """
    Contractibility test of every zone subcomplex A_i (Lemma 3 / Algorithm 2).
    A_i is contractible iff chi(A_i) = |V_i| - |E_i| + |F_i| == 1.
    
    Returns:
        tuple (is_contractible: bool, n_bad_zones: int)
    """
    lab = relabel(lab)
    m = lab.max() + 1
    u, v = K.edges[:, 0], K.edges[:, 1]
    Vi = np.bincount(lab, minlength=m)
    
    internal = lab[u] == lab[v]
    Ei = np.bincount(lab[u][internal], minlength=m)
    
    if hasattr(K, 'faces') and K.faces is not None and len(K.faces) > 0:
        inner = np.array([lab[a] == lab[b] == lab[d] == lab[e2] for (a, b, d, e2) in K.faces], bool)
        Fi = np.bincount(lab[K.faces[inner, 0]], minlength=m)
    else:
        cross = ~internal
        ce = np.where(cross)[0]
        EZ = len(ce)
        P1 = sp.coo_matrix((np.ones(EZ), (np.arange(EZ), ce)), shape=(EZ, K.E)).tocsr()
        P1_d2 = P1 @ K.d2
        inner = np.asarray(abs(P1_d2).sum(axis=0) == 0).ravel()
        if inner.any():
            d2_csc = K.d2.tocsc()
            face_zone = np.zeros(K.F, int)
            for fi in np.where(inner)[0]:
                e_idx = d2_csc.indices[d2_csc.indptr[fi]]
                face_zone[fi] = lab[u[e_idx]]
            Fi = np.bincount(face_zone[inner], minlength=m)
        else:
            Fi = np.zeros(m, int)
    
    chi = Vi - Ei + Fi
    
    # Connectedness check
    A = sp.coo_matrix((np.ones(internal.sum()), (u[internal], v[internal])), shape=(K.V, K.V))
    ncomp, comp = sp.csgraph.connected_components(A, directed=False)
    connected = ncomp == m
    
    return bool(connected and np.all(chi == 1)), int((chi != 1).sum())
