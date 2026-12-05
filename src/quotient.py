"""
src/quotient.py - Cellular Quotient Complex, Chain Maps, and Topology Gate
"""
import numpy as np
import scipy.sparse as sp
from collections import deque
from src.complex import adjacency, betti1, components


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


def quotient_b1_split(K, Q):
    """
    Computes exact total 1-homology dimension beta_1(K_Z) together with the
    canonical decomposition into ground-level barrier classes beta_1^bar(K_Z)
    and grade-separated bridge/tunnel crossing classes beta_1^grade(K_Z).
    """
    b1_tot = int(betti1(Q.d1, Q.d2))
    if not hasattr(K, "is_grade") or K.is_grade is None:
        return {"beta1": b1_tot, "beta1_bar": b1_tot, "beta1_grade": 0}

    ce_ground_mask = ~K.is_grade[Q.ce]
    d1_ground = Q.d1[:, ce_ground_mask]
    d2_ground = Q.d2[ce_ground_mask, :]
    b1_bar = int(betti1(d1_ground, d2_ground))
    b1_grade = int(b1_tot - b1_bar)
    return {"beta1": b1_tot, "beta1_bar": b1_bar, "beta1_grade": b1_grade}


def verify_zones_homology(K, lab):
    """
    Direct per-zone algebraic homology verification for every zone subcomplex A_i:
      - Connectedness beta_0(A_i) == 1
      - Exact rank of internal 2-cell boundary operator d2|_{A_i}
      - Exact beta_2(A_i) = |F_i| - rank(d2|_{A_i})
      - Exact beta_1(A_i) = |E_i| - (|V_i| - beta_0(A_i)) - rank(d2|_{A_i})
    Compares Euler-admissible rate (beta_0 == 1 & chi == 1) directly against
    homological acyclicity/contractibility rate (beta_0 == 1 & beta_1 == 0 & beta_2 == 0).
    """
    lab = relabel(lab)
    m = int(lab.max()) + 1
    u, v = K.edges[:, 0], K.edges[:, 1]
    internal = lab[u] == lab[v]
    int_edges = np.where(internal)[0]

    # Pre-index internal faces per zone
    if hasattr(K, "faces") and K.faces is not None and len(K.faces) > 0:
        inner = np.array([lab[a] == lab[b] == lab[d] == lab[e2] for (a, b, d, e2) in K.faces], bool)
        inner_idx = np.where(inner)[0]
        face_zone = lab[K.faces[inner_idx, 0]]
    else:
        cross = ~internal
        ce = np.where(cross)[0]
        P1 = sp.coo_matrix((np.ones(len(ce)), (np.arange(len(ce)), ce)), shape=(len(ce), K.E)).tocsr()
        inner = np.asarray(abs(P1 @ K.d2).sum(axis=0) == 0).ravel()
        inner_idx = np.where(inner)[0]
        d2_csc = K.d2.tocsc()
        face_zone = np.empty(len(inner_idx), dtype=int)
        for idx_pos, fi in enumerate(inner_idx):
            e_idx = d2_csc.indices[d2_csc.indptr[fi]]
            face_zone[idx_pos] = lab[u[e_idx]]

    zone_nodes = [np.where(lab == i)[0] for i in range(m)]
    zone_edges = [[] for _ in range(m)]
    for eid in int_edges:
        zone_edges[int(lab[u[eid]])].append(int(eid))
    zone_faces = [[] for _ in range(m)]
    for fi, zi in zip(inner_idx, face_zone):
        zone_faces[int(zi)].append(int(fi))

    has_grade = hasattr(K, "is_grade") and K.is_grade is not None
    euler_ok = 0
    acyclic_ok = 0
    nonplanar_zones = 0
    mismatches = 0
    max_b2 = 0

    for zi in range(m):
        v_ids = zone_nodes[zi]
        e_ids = zone_edges[zi]
        f_ids = zone_faces[zi]
        vi_cnt = len(v_ids)
        ei_cnt = len(e_ids)
        fi_cnt = len(f_ids)

        if has_grade and ei_cnt > 0 and bool(np.any(K.is_grade[e_ids])):
            nonplanar_zones += 1

        # Exact beta_0(A_i) via internal edges restricted to local vertex indexing
        local_idx = {int(gnode): idx for idx, gnode in enumerate(v_ids)}
        if ei_cnt > 0:
            rows = [local_idx[int(u[eid])] for eid in e_ids]
            cols = [local_idx[int(v[eid])] for eid in e_ids]
            adj = sp.coo_matrix((np.ones(ei_cnt), (rows, cols)), shape=(vi_cnt, vi_cnt))
            b0 = int(sp.csgraph.connected_components(adj, directed=False)[0])
        else:
            b0 = vi_cnt

        # Exact rank(d2|_{A_i})
        if fi_cnt > 0 and ei_cnt > 0:
            sub_d2 = K.d2[e_ids][:, f_ids].toarray()
            r2 = int(np.linalg.matrix_rank(sub_d2))
        else:
            r2 = 0

        b2 = int(fi_cnt - r2)
        b1 = int(ei_cnt - (vi_cnt - b0) - r2)
        chi = int(vi_cnt - ei_cnt + fi_cnt)
        max_b2 = max(max_b2, b2)

        is_eu = (b0 == 1) and (chi == 1)
        is_ac = (b0 == 1) and (b1 == 0) and (b2 == 0)
        if is_eu:
            euler_ok += 1
        if is_ac:
            acyclic_ok += 1
        if is_eu != is_ac:
            mismatches += 1

    return {
        "m": int(m),
        "euler_admissible_zones": int(euler_ok),
        "acyclic_contractible_zones": int(acyclic_ok),
        "euler_admissible_rate": float(euler_ok / m * 100.0),
        "acyclic_contractible_rate": float(acyclic_ok / m * 100.0),
        "nonplanar_zones": int(nonplanar_zones),
        "max_zone_beta2": int(max_b2),
        "euler_homology_mismatch": int(mismatches),
    }
