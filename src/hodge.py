"""
src/hodge.py - Hodge Decomposition Solvers and Flow Generation
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import time
from src.complex import harmonic_basis


def hodge(d1, d2, f):
    """
    Orthogonal Hodge decomposition:
        f = grad + curl + harm
    w.r.t. the Euclidean inner product.
        grad in im(d1^T)
        curl in im(d2)
        harm in ker(d1) cap ker(d2^T)
    """
    if sp.issparse(d1) and d1.shape[1] > 600:
        d1_csr = d1.tocsr()
        phi = spl.lsqr(d1_csr.T, f, atol=1e-13, btol=1e-13, iter_lim=20000)[0]
        grad = d1_csr.T @ phi
        if d2.shape[1] > 0:
            d2_csc = d2.tocsc() if sp.issparse(d2) else sp.csc_matrix(d2)
            psi = spl.lsqr(d2_csc, f, atol=1e-13, btol=1e-13, iter_lim=20000)[0]
            curl = d2_csc @ psi
        else:
            curl = np.zeros_like(f)
    else:
        d1_mat = np.asarray(d1.todense()) if sp.issparse(d1) else d1
        d2_mat = np.asarray(d2.todense()) if sp.issparse(d2) else d2

        phi = np.linalg.lstsq(d1_mat.T, f, rcond=None)[0]
        grad = d1_mat.T @ phi

        if d2_mat.shape[1] > 0:
            psi = np.linalg.lstsq(d2_mat, f, rcond=None)[0]
            curl = d2_mat @ psi
        else:
            curl = np.zeros_like(f)

    harm = f - grad - curl
    return grad, curl, harm, phi


def sparse_hodge(K, f):
    """
    Fast sparse Hodge solver using sparse LU factorization.
    """
    t0 = time.time()
    d = K.d1 @ f
    L0 = (K.d1 @ K.d1.T).tocsc()
    keep = np.arange(K.V - 1)  # Pin last vertex
    lu = spl.splu(L0[keep][:, keep].tocsc())
    phi = np.zeros(K.V)
    phi[:-1] = lu.solve(d[:-1])
    grad = K.d1.T @ phi
    t1 = time.time()
    
    D2 = (K.d2.T @ K.d2).tocsc()
    lu2 = spl.splu(D2)
    psi = lu2.solve(K.d2.T @ f)
    curl = K.d2 @ psi
    t2 = time.time()
    
    harm = f - grad - curl
    res = {
        "t_grad": t1 - t0,
        "t_curl": t2 - t1,
        "t_total": t2 - t0,
        "orth": float(abs(grad @ curl) / np.linalg.norm(f) ** 2),
        "div_harm": float(np.abs(K.d1 @ harm).max()),
        "curl_harm": float(np.abs(K.d2.T @ harm).max())
    }
    return grad, curl, harm, phi, res


def smooth_field(coords, L, rng, nmodes=4):
    """Generates a smooth potential scalar field using random cosine modes."""
    x = coords[:, 1] / L
    y = coords[:, 0] / L
    out = np.zeros(len(coords))
    for _ in range(nmodes):
        kx, ky = rng.integers(0, 4, size=2)
        ph = rng.uniform(0, 2 * np.pi, size=2)
        out += rng.normal() * np.cos(2 * np.pi * kx * x + ph[0]) * np.cos(2 * np.pi * ky * y + ph[1])
    return out


def make_flow(K, rng, noise=0.05, curl_scale=1.0, harm_scale=1.0):
    """
    Generates a synthetic flow vector with ground-truth decomposition:
        f = grad + curl + harm + noise
    """
    phi = smooth_field(K.coords, K.L, rng)
    g = K.d1.T @ phi
    
    # Smooth face potential evaluated on face centers
    fc = K.coords[K.faces].mean(axis=1)
    psi = smooth_field(fc, K.L, rng) * curl_scale
    cu = K.d2 @ psi
    
    H = harmonic_basis(K.d1, K.d2)
    h = H @ (rng.normal(size=H.shape[1]) * harm_scale) if H.shape[1] else np.zeros(K.E)
    f = g + cu + h + noise * rng.normal(size=K.E)
    return f, H
