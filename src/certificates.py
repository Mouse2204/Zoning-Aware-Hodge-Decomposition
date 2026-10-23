"""
src/certificates.py - Energy Certificates & Spurious Leakage Bounds
Implements Theorems 2 and 3 of the paper.
"""
import numpy as np
from src.hodge import hodge


def compute_certificates(K, Q, flow_dict):
    """
    Computes coarse Hodge components, energy certificates (Delta),
    and leakage bounds for a given flow and quotient.
    
    Parameters:
        K (Complex): Fine cell complex
        Q (Quotient): Quotient complex
        flow_dict (dict): Dictionary with keys 'f', 'g', 'c', 'h', 'phi', 'z'
    
    Returns:
        dict: All coarse measurements, certificates, and check flags.
    """
    f = flow_dict["f"]
    g = flow_dict["g"]
    phi = flow_dict["phi"]
    z = flow_dict["z"]
    h = flow_dict["h"]
    
    cross = Q.cross
    E = float(g @ g)
    Ecross = float((g[cross] ** 2).sum())
    Eint = E - Ecross
    
    # Lift of zone mean potential
    cnt = np.asarray(Q.P0.sum(axis=1)).ravel()
    ubar = (Q.P0 @ phi) / cnt
    ut = Q.P0.T @ ubar
    gu = K.d1.T @ ut
    Delta = float(((g[cross] - gu[cross]) ** 2).sum())
    
    Pf = Q.P1 @ f
    gZ, cZ, hZ, _ = hodge(Q.d1, Q.d2, Pf)
    EZ = float(gZ @ gZ)
    
    Pg = Q.P1 @ g
    gZg, _, _, _ = hodge(Q.d1, Q.d2, Pg)
    
    div_res = float(np.abs(Q.d1 @ Pf - Q.P0 @ (K.d1 @ f)).max())
    grad_eq = float(np.linalg.norm(gZg - gZ))
    leakE = float(Pg @ Pg - gZg @ gZg)  # = Ecross - EZ by Pythagoras
    
    Pz = Q.P1 @ z
    _, _, hZz, _ = hodge(Q.d1, Q.d2, Pz)
    Ph = Q.P1 @ h
    
    hnorm = float(np.linalg.norm(h))
    Phnorm = float(np.linalg.norm(Ph))
    hZznorm = float(np.linalg.norm(hZz))
    hdiff = float(np.linalg.norm(hZ - hZz))
    
    tol = 1e-8
    checks = {
        "ok_up": EZ <= Ecross * (1 + tol) + tol,
        "ok_lo": EZ >= (Ecross - Delta) * (1 - tol) - tol,
        "ok_leak": (leakE >= -tol) and (leakE <= Delta + 1e-8),
        "ok_hdiff": hdiff <= np.sqrt(max(leakE, 0.0)) + 1e-7,
        "ok_hmono": (hZznorm <= Phnorm + 1e-8) and (Phnorm <= hnorm + 1e-8),
        "ok_tot": float(Pf @ Pf) <= float(f @ f) + 1e-8,
    }
    
    return {
        "E": E,
        "Ecross": Ecross,
        "Eint": Eint,
        "Delta": Delta,
        "EZ": EZ,
        "lower": Ecross - Delta,
        "leakE": leakE,
        "div_res": div_res,
        "grad_eq": grad_eq,
        "hnorm": hnorm,
        "Phnorm": Phnorm,
        "hZznorm": hZznorm,
        "hdiff": hdiff,
        "checks": checks,
        "gZ": gZ,
        "cZ": cZ,
        "hZ": hZ,
        "total_in": float(f @ f),
        "total_out": float(Pf @ Pf),
    }
