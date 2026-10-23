"""
Core library: cell complex of a planar grid road network with holes, zoning as a
cellular quotient (chain map), Hodge decomposition, and the quantities used in
Theorems 1-3 of the paper.  Dense linear algebra is used on purpose: the complexes
are small enough and this keeps every quantity (ranks, projections) exact to
machine precision.
"""
import numpy as np
import scipy.sparse as sp
from collections import deque


# ----------------------------------------------------------------------------
# Fine complex
# ----------------------------------------------------------------------------
class Complex:
    pass


def build_complex(L, holes):
    """L x L vertex grid.  Each hole is an inclusive vertex rectangle
    (r0, r1, c0, c1) that is deleted (vertices, incident edges, incident faces).
    Edges oriented right/down.  Faces are unit squares with all 4 corners present."""
    removed = np.zeros((L, L), bool)
    for (r0, r1, c0, c1) in holes:
        removed[r0:r1 + 1, c0:c1 + 1] = True
    idx = -np.ones((L, L), int)
    coords = []
    for r in range(L):
        for c in range(L):
            if not removed[r, c]:
                idx[r, c] = len(coords)
                coords.append((r, c))
    V = len(coords)
    edges = []
    for r in range(L):
        for c in range(L):
            if idx[r, c] < 0:
                continue
            if c + 1 < L and idx[r, c + 1] >= 0:
                edges.append((idx[r, c], idx[r, c + 1]))
            if r + 1 < L and idx[r + 1, c] >= 0:
                edges.append((idx[r, c], idx[r + 1, c]))
    E = len(edges)
    eid = {e: i for i, e in enumerate(edges)}
    faces = []
    frows, fcols, fvals = [], [], []
    for r in range(L - 1):
        for c in range(L - 1):
            a, b, d, e2 = idx[r, c], idx[r, c + 1], idx[r + 1, c], idx[r + 1, c + 1]
            if min(a, b, d, e2) < 0:
                continue
            fi = len(faces)
            faces.append((a, b, d, e2))
            for (ed, s) in [((a, b), 1), ((b, e2), 1), ((d, e2), -1), ((a, d), -1)]:
                frows.append(eid[ed]); fcols.append(fi); fvals.append(s)
    F = len(faces)
    ev = np.array(edges)
    d1 = sp.coo_matrix((np.r_[np.ones(E), -np.ones(E)],
                        (np.r_[ev[:, 1], ev[:, 0]], np.r_[np.arange(E), np.arange(E)])),
                       shape=(V, E)).tocsr()
    d2 = sp.coo_matrix((fvals, (frows, fcols)), shape=(E, F)).tocsr()
    K = Complex()
    K.L, K.V, K.E, K.F = L, V, E, F
    K.edges, K.faces, K.coords = ev, np.array(faces), np.array(coords)
    K.idx, K.removed = idx, removed
    K.d1, K.d2 = d1, d2
    assert abs(d1 @ d2).max() == 0
    return K


# ----------------------------------------------------------------------------
# Hodge decomposition (dense, exact projections)
# ----------------------------------------------------------------------------
def hodge(d1, d2, f):
    """Orthogonal decomposition f = grad + curl + harm w.r.t. the Euclidean inner
    product.  grad in im(d1^T), curl in im(d2), harm in ker d1 cap ker d2^T."""
    d1 = np.asarray(d1.todense()) if sp.issparse(d1) else d1
    d2 = np.asarray(d2.todense()) if sp.issparse(d2) else d2
    phi = np.linalg.lstsq(d1.T, f, rcond=None)[0]
    grad = d1.T @ phi
    if d2.shape[1] > 0:
        psi = np.linalg.lstsq(d2, f, rcond=None)[0]
        curl = d2 @ psi
    else:
        curl = np.zeros_like(f)
    harm = f - grad - curl
    return grad, curl, harm, phi


def betti1(d1, d2):
    d1 = np.asarray(d1.todense()) if sp.issparse(d1) else d1
    d2 = np.asarray(d2.todense()) if sp.issparse(d2) else d2
    E = d1.shape[1]
    r1 = np.linalg.matrix_rank(d1)
    r2 = np.linalg.matrix_rank(d2) if d2.shape[1] > 0 else 0
    return E - r1 - r2


def harmonic_basis(d1, d2):
    d1 = np.asarray(d1.todense()) if sp.issparse(d1) else d1
    d2 = np.asarray(d2.todense()) if sp.issparse(d2) else d2
    M = np.vstack([d1, d2.T]) if d2.shape[1] > 0 else d1
    u, s, vt = np.linalg.svd(M, full_matrices=True)
    tol = max(M.shape) * np.finfo(float).eps * s[0]
    rank = int((s > tol).sum())
    return vt[rank:].T  # E x beta1, orthonormal


# ----------------------------------------------------------------------------
# Zonings
# ----------------------------------------------------------------------------
def adjacency(K):
    V = K.V
    u, v = K.edges[:, 0], K.edges[:, 1]
    A = sp.coo_matrix((np.ones(2 * K.E), (np.r_[u, v], np.r_[v, u])), shape=(V, V)).tocsr()
    return A


def components(K, mask_labels):
    """Split a labelling so that every class is graph-connected (use edges whose
    endpoints share a label).  Returns new labels."""
    V = K.V
    u, v = K.edges[:, 0], K.edges[:, 1]
    same = mask_labels[u] == mask_labels[v]
    A = sp.coo_matrix((np.ones(same.sum()), (u[same], v[same])), shape=(V, V))
    n, lab = sp.csgraph.connected_components(A, directed=False)
    return lab


def voronoi_zoning(K, m, rng):
    """Graph-Voronoi zoning from m random seeds (multi-source BFS).  Zones are
    connected by construction."""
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
    """Square tiles of side s with a random offset; each tile is split into its
    connected components (so zones are connected)."""
    off_r, off_c = rng.integers(0, s, size=2)
    rc = K.coords
    tile = ((rc[:, 0] + off_r) // s) * (K.L // s + 2) + ((rc[:, 1] + off_c) // s)
    return components(K, tile)


def relabel(lab):
    _, new = np.unique(lab, return_inverse=True)
    return new


# ----------------------------------------------------------------------------
# Quotient complex K_Z and chain map P
# ----------------------------------------------------------------------------
class Quotient:
    pass


def quotient(K, lab):
    lab = relabel(lab)
    m = int(lab.max()) + 1
    u, v = K.edges[:, 0], K.edges[:, 1]
    cross = lab[u] != lab[v]
    ce = np.where(cross)[0]
    EZ = len(ce)
    P1 = sp.coo_matrix((np.ones(EZ), (np.arange(EZ), ce)), shape=(EZ, K.E)).tocsr()
    P0 = sp.coo_matrix((np.ones(K.V), (lab, np.arange(K.V))), shape=(m, K.V)).tocsr()
    keepF = np.array([not (lab[a] == lab[b] == lab[d] == lab[e2]) for (a, b, d, e2) in K.faces], bool)
    fidx = np.where(keepF)[0]
    d2Z = (P1 @ K.d2)[:, fidx]
    cu, cv = lab[u[ce]], lab[v[ce]]
    d1Z = sp.coo_matrix((np.r_[np.ones(EZ), -np.ones(EZ)],
                         (np.r_[cv, cu], np.r_[np.arange(EZ), np.arange(EZ)])),
                        shape=(m, EZ)).tocsr()
    Q = Quotient()
    Q.lab, Q.m, Q.cross, Q.ce, Q.EZ = lab, m, cross, ce, EZ
    Q.P0, Q.P1, Q.d1, Q.d2, Q.keepF = P0, P1, d1Z, d2Z, keepF
    # chain-map identities
    assert abs(d1Z @ d2Z).max() == 0
    assert abs(d1Z @ P1 - P0 @ K.d1).max() == 0
    return Q


def zones_contractible(K, lab):
    """Contractibility test of every zone subcomplex A_i (vertices, internal edges,
    faces with all 4 corners in the zone).  A_i is connected by construction for
    graph-connected zones; for a connected planar 2-complex beta_0 = 1 and
    beta_2 = 0, so chi = 1 - beta_1 and contractible <=> chi == 1."""
    lab = relabel(lab)
    m = lab.max() + 1
    u, v = K.edges[:, 0], K.edges[:, 1]
    Vi = np.bincount(lab, minlength=m)
    internal = lab[u] == lab[v]
    Ei = np.bincount(lab[u][internal], minlength=m)
    inner = np.array([lab[a] == lab[b] == lab[d] == lab[e2] for (a, b, d, e2) in K.faces], bool)
    Fi = np.bincount(lab[K.faces[inner, 0]], minlength=m)
    chi = Vi - Ei + Fi
    # connectivity check
    A = sp.coo_matrix((np.ones(internal.sum()), (u[internal], v[internal])), shape=(K.V, K.V))
    ncomp, comp = sp.csgraph.connected_components(A, directed=False)
    connected = ncomp == m
    return bool(connected and np.all(chi == 1)), int((chi != 1).sum())


# ----------------------------------------------------------------------------
# Flow generation with known ground truth
# ----------------------------------------------------------------------------
def smooth_field(coords, L, rng, nmodes=4):
    x = coords[:, 1] / L
    y = coords[:, 0] / L
    out = np.zeros(len(coords))
    for _ in range(nmodes):
        kx, ky = rng.integers(0, 4, size=2)
        ph = rng.uniform(0, 2 * np.pi, size=2)
        out += rng.normal() * np.cos(2 * np.pi * kx * x + ph[0]) * np.cos(2 * np.pi * ky * y + ph[1])
    return out


def make_flow(K, rng, noise=0.05, curl_scale=1.0, harm_scale=1.0):
    phi = smooth_field(K.coords, K.L, rng)
    g = K.d1.T @ phi
    # smooth face potential: evaluate on face centres
    fc = K.coords[K.faces].mean(axis=1)
    psi = smooth_field(fc, K.L, rng) * curl_scale
    cu = K.d2 @ psi
    H = harmonic_basis(K.d1, K.d2)
    h = H @ (rng.normal(size=H.shape[1]) * harm_scale) if H.shape[1] else np.zeros(K.E)
    f = g + cu + h + noise * rng.normal(size=K.E)
    return f, H
