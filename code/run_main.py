"""Experiment A: verification of Theorems 1-3 over thousands of random zonings."""
import numpy as np, csv, time, sys, json
from hodge_zoning import *

SEED = 20261009
rng = np.random.default_rng(SEED)
L = 30
holes = [(6, 9, 7, 12), (18, 22, 5, 8), (14, 17, 20, 25)]
K = build_complex(L, holes)
beta1 = betti1(K.d1, K.d2)
H = harmonic_basis(K.d1, K.d2)
nflows = 3
flows = []
for _ in range(nflows):
    f, _ = make_flow(K, rng, noise=0.05, harm_scale=3.0)
    g, c, h, phi = hodge(K.d1, K.d2, f)
    flows.append(dict(f=f, g=g, c=c, h=h, phi=phi, z=f - g))
print("complex", K.V, K.E, K.F, "beta1", beta1, flush=True)

NZ = int(sys.argv[1]) if len(sys.argv) > 1 else 40
families = [("voronoi", m) for m in [4, 8, 16, 32, 64, 128, 256]] + \
           [("tile", s) for s in [15, 10, 8, 6, 5, 4, 3, 2]]
rows = []
t0 = time.time()
for fam, par in families:
    for t in range(NZ):
        lab = voronoi_zoning(K, par, rng) if fam == "voronoi" else tile_zoning(K, par, rng)
        lab = relabel(lab)
        Q = quotient(K, lab)
        contractible, nbad = zones_contractible(K, lab)
        b1Z = betti1(Q.d1, Q.d2)
        HZ = harmonic_basis(Q.d1, Q.d2)
        for k, fl in enumerate(flows):
            f, g, phi, z, h = fl["f"], fl["g"], fl["phi"], fl["z"], fl["h"]
            cross = Q.cross
            E = g @ g
            Ecross = (g[cross] ** 2).sum()
            # zone mean potential
            cnt = np.asarray(Q.P0.sum(axis=1)).ravel()
            ubar = (Q.P0 @ phi) / cnt
            ut = Q.P0.T @ ubar
            gu = K.d1.T @ ut
            Delta = ((g[cross] - gu[cross]) ** 2).sum()
            Pf = Q.P1 @ f
            gZ, cZ, hZ, _ = hodge(Q.d1, Q.d2, Pf)
            EZ = gZ @ gZ
            Pg = Q.P1 @ g
            gZg, _, _, _ = hodge(Q.d1, Q.d2, Pg)
            div_res = np.abs(Q.d1 @ Pf - Q.P0 @ (K.d1 @ f)).max()
            grad_eq = np.linalg.norm(gZg - gZ)
            leakE = Pg @ Pg - gZg @ gZg           # = Ecross - EZ by Pythagoras
            Pz = Q.P1 @ z
            _, _, hZz, _ = hodge(Q.d1, Q.d2, Pz)
            Ph = Q.P1 @ h
            hnorm, Phnorm, hZznorm = np.linalg.norm(h), np.linalg.norm(Ph), np.linalg.norm(hZz)
            hdiff = np.linalg.norm(hZ - hZz)
            G = HZ.T @ (Q.P1 @ H) if HZ.shape[1] and H.shape[1] else np.zeros((0, 0))
            sv = np.linalg.svd(G, compute_uv=False) if G.size else np.array([0.0])
            rows.append(dict(
                fam=fam, par=par, trial=t, flow=k, m=Q.m, EZ_edges=Q.EZ,
                contractible=int(contractible), nbad=nbad, beta1Z=b1Z,
                sv_min=float(sv.min()) if G.size else 0.0,
                E=E, Ecross=Ecross, Eint=E - Ecross, Delta=Delta, EZ=EZ,
                lower=Ecross - Delta, leakE=leakE,
                div_res=div_res, grad_eq=grad_eq,
                hnorm=hnorm, Phnorm=Phnorm, hZznorm=hZznorm, hdiff=hdiff,
                hZ_energy=hZ @ hZ, cZ_energy=cZ @ cZ, h_energy=h @ h, c_energy=fl["c"] @ fl["c"],
                total_in=f @ f, total_out=Pf @ Pf))
    print(f"{fam} {par}: done, elapsed {time.time()-t0:.0f}s", flush=True)

with open("../results/main.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
json.dump(dict(seed=SEED, L=L, holes=holes, V=K.V, E=K.E, F=K.F, beta1=int(beta1), nflows=nflows, NZ=NZ),
          open("../results/main_meta.json", "w"))
print("saved", len(rows), "rows", flush=True)
