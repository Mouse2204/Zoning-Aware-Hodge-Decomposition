"""
src/complex.py - Planar Cell Complex Construction & Homology Tools
"""
import numpy as np
import scipy.sparse as sp


class Complex:
    """Represents a 2D planar cell complex with vertices, edges, and 2D faces."""
    def __init__(self):
        self.L = None
        self.V = None
        self.E = None
        self.F = None
        self.edges = None
        self.faces = None
        self.coords = None
        self.idx = None
        self.removed = None
        self.d1 = None
        self.d2 = None


def build_complex(L, holes):
    """
    Builds an L x L vertex grid cell complex with rectangular holes removed.
    
    Parameters:
        L (int): Grid side length.
        holes (list of tuple): Each hole is (r0, r1, c0, c1) representing deleted vertices/faces.
    
    Returns:
        Complex: The constructed cell complex with boundary matrices d1 and d2.
    """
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
                frows.append(eid[ed])
                fcols.append(fi)
                fvals.append(s)
    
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
    assert abs(d1 @ d2).max() == 0, "Boundary operator chain condition d1 @ d2 == 0 violated!"
    return K


def betti1(d1, d2):
    """
    Computes the first Betti number beta_1(K) = dim ker d1 - dim im d2 = |E| - rank(d1) - rank(d2).
    """
    d1_mat = np.asarray(d1.todense()) if sp.issparse(d1) else d1
    d2_mat = np.asarray(d2.todense()) if sp.issparse(d2) else d2
    E = d1_mat.shape[1]
    r1 = np.linalg.matrix_rank(d1_mat)
    r2 = np.linalg.matrix_rank(d2_mat) if d2_mat.shape[1] > 0 else 0
    return E - r1 - r2


def harmonic_basis(d1, d2):
    """
    Extracts an orthonormal basis for the harmonic space ker d1 cap ker d2^T (shape E x beta_1).
    """
    d1_mat = np.asarray(d1.todense()) if sp.issparse(d1) else d1
    d2_mat = np.asarray(d2.todense()) if sp.issparse(d2) else d2
    M = np.vstack([d1_mat, d2_mat.T]) if d2_mat.shape[1] > 0 else d1_mat
    u, s, vt = np.linalg.svd(M, full_matrices=True)
    tol = max(M.shape) * np.finfo(float).eps * s[0]
    rank = int((s > tol).sum())
    return vt[rank:].T


def adjacency(K):
    """Returns sparse symmetric adjacency matrix of complex K."""
    V = K.V
    u, v = K.edges[:, 0], K.edges[:, 1]
    return sp.coo_matrix((np.ones(2 * K.E), (np.r_[u, v], np.r_[v, u])), shape=(V, V)).tocsr()


def components(K, mask_labels):
    """
    Splits labels such that every resulting zone is graph-connected.
    """
    V = K.V
    u, v = K.edges[:, 0], K.edges[:, 1]
    same = mask_labels[u] == mask_labels[v]
    A = sp.coo_matrix((np.ones(same.sum()), (u[same], v[same])), shape=(V, V))
    n, lab = sp.csgraph.connected_components(A, directed=False)
    return lab
