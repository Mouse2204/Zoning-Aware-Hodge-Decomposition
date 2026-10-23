import numpy as np, pandas as pd, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from hodge_zoning import *

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "figure.dpi": 150})
C = dict(blue="#1f4e9c", red="#c0392b", green="#2e8b57", orange="#e08e0b", grey="#6b6b6b", purple="#7b4b9e")
OUT = "../figs/"

# ------------------------------------------------------------------ numbers
d = pd.read_csv("../results/main.csv")
meta = json.load(open("../results/main_meta.json"))
tol = 1e-8
d["ok_up"] = d.EZ <= d.Ecross * (1 + tol) + tol
d["ok_lo"] = d.EZ >= d.lower * (1 - tol) - tol
d["ok_leak"] = (d.leakE >= -tol) & (np.abs(d.leakE - (d.Ecross - d.EZ)) < 1e-7) & (d.leakE <= d.Delta + 1e-8)
d["ok_hdiff"] = d.hdiff <= np.sqrt(np.maximum(d.leakE, 0)) + 1e-7
d["ok_hmono"] = (d.hZznorm <= d.Phnorm + 1e-8) & (d.Phnorm <= d.hnorm + 1e-8)
d["ok_tot"] = d.total_out <= d.total_in + 1e-8
zon = d[d.flow == 0]
N_pairs, N_zon = len(d), len(zon)
contr = zon[zon.contractible == 1]; nonc = zon[zon.contractible == 0]
cd = d[d.contractible == 1]
num = {
 "NPairs": N_pairs, "NZon": N_zon, "NFlows": meta["nflows"], "NVor": int((zon.fam == "voronoi").sum()), "NTile": int((zon.fam == "tile").sum()),
 "V": meta["V"], "E": meta["E"], "F": meta["F"], "Lgrid": meta["L"], "BetaOne": meta["beta1"],
 "NContr": len(contr), "NNonc": len(nonc),
 "BetaKeptContr": int((contr.beta1Z == meta["beta1"]).sum()),
 "BetaKeptNonc": int((nonc.beta1Z == meta["beta1"]).sum()),
 "BetaLostNonc": int((nonc.beta1Z < meta["beta1"]).sum()),
 "BetaZeroNonc": int((nonc.beta1Z == 0).sum()),
 "SvMinContr": f"{cd.sv_min.min():.3f}",
 "OkUp": int(d.ok_up.sum()), "OkLo": int(d.ok_lo.sum()), "OkLeak": int(d.ok_leak.sum()),
 "OkHdiff": int(d.ok_hdiff.sum()), "OkHmono": int(d.ok_hmono.sum()), "OkTot": int(d.ok_tot.sum()),
 "DivRes": f"{d.div_res.max():.1e}", "GradEq": f"{d.grad_eq.max():.1e}",
}
d["rho_c"] = d.EZ / d.Ecross
d["lo_c"] = 1 - d.Delta / d.Ecross
num["RhoCMed"] = f"{d.rho_c.median():.2f}"
num["RhoCMin"] = f"{d.rho_c.min():.2f}"
num["LoVacuous"] = f"{100*(d.lo_c <= 0).mean():.0f}"
num["LeakOverDeltaMed"] = f"{(d.leakE/d.Delta).median():.2f}"
num["LeakOverDeltaMax"] = f"{(d.leakE/d.Delta).max():.2f}"

# ---------------------------------------------------------------- Fig: zoning schematic
rng = np.random.default_rng(11)
holes = meta["holes"]
K = build_complex(meta["L"], holes)
for _ in range(200):
    lab = relabel(voronoi_zoning(K, 24, rng))
    if zones_contractible(K, lab)[0]:
        break
Q = quotient(K, lab)
cmap = ListedColormap(plt.cm.tab20(np.linspace(0, 1, 20)))
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.35))
grid = np.full((K.L, K.L), np.nan)
for v, (r, c) in enumerate(K.coords):
    grid[r, c] = lab[v] % 20
ax[0].pcolormesh(np.arange(K.L + 1) - .5, np.arange(K.L + 1) - .5, grid, cmap=cmap, shading="flat", alpha=.8, vmin=0, vmax=19)
segs = [[(K.coords[u][1], K.coords[u][0]), (K.coords[v][1], K.coords[v][0])] for u, v in K.edges]
ax[0].add_collection(LineCollection(segs, colors="#ffffff", linewidths=0.35, alpha=.9))
for (r0, r1, c0, c1) in holes:
    ax[0].add_patch(plt.Rectangle((c0 - .5, r0 - .5), c1 - c0 + 1, r1 - r0 + 1, fc="white", ec=C["red"], lw=1.0, hatch="////"))
ax[0].set_xlim(-.7, K.L - .3); ax[0].set_ylim(K.L - .3, -.7); ax[0].set_aspect("equal"); ax[0].axis("off")
ax[0].set_title(r"(a) fine complex $K$ and zoning $Z$ (hatched: holes)")
cent = np.zeros((Q.m, 2))
for i in range(Q.m):
    cent[i] = K.coords[lab == i].mean(axis=0)[::-1]
u, v = K.edges[:, 0], K.edges[:, 1]
pairs = {}
for e in Q.ce:
    key = tuple(sorted((lab[u[e]], lab[v[e]])))
    pairs[key] = pairs.get(key, 0) + 1
cs = [[cent[a_], cent[b_]] for (a_, b_) in pairs]
lw = [0.35 + 0.28 * n for n in pairs.values()]
ax[1].add_collection(LineCollection(cs, colors="#444444", linewidths=lw, alpha=.8))
ax[1].scatter(cent[:, 0], cent[:, 1], c=np.arange(Q.m) % 20, cmap=cmap, s=46, edgecolors="k", linewidths=.5, vmin=0, vmax=19, zorder=3)
for (r0, r1, c0, c1) in holes:
    ax[1].add_patch(plt.Rectangle((c0 - .5, r0 - .5), c1 - c0 + 1, r1 - r0 + 1, fc="white", ec=C["red"], lw=1.0, hatch="////", zorder=1))
ax[1].set_xlim(-.7, K.L - .3); ax[1].set_ylim(K.L - .3, -.7); ax[1].set_aspect("equal"); ax[1].axis("off")
ax[1].set_title(r"(b) quotient $K_Z$ (line width $\propto$ number of parallel 1-cells)")
fig.tight_layout(); fig.savefig(OUT + "fig_zoning.pdf", bbox_inches="tight"); plt.close(fig)
num["ExM"] = Q.m; num["ExEZ"] = Q.EZ; num["ExFZ"] = int(Q.keepF.sum()); num["ExPairs"] = len(pairs)

# ---------------------------------------------------------------- Fig: Hodge components
rng = np.random.default_rng(2)
f, H = make_flow(K, rng, noise=0.0, harm_scale=4.0, curl_scale=1.0)
g, c, h, _ = hodge(K.d1, K.d2, f)
tot = f @ f
mid = np.array([(K.coords[a] + K.coords[b]) / 2 for a, b in K.edges])
dirv = np.array([[K.coords[b][1] - K.coords[a][1], K.coords[b][0] - K.coords[a][0]] for a, b in K.edges], float)
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.3))
names = [r"(a) flow $f$", r"(b) gradient $\partial_1^{\top}\varphi$", r"(c) curl $\partial_2\psi$", r"(d) harmonic $h$"]
segs = [[(K.coords[a_][1], K.coords[a_][0]), (K.coords[b_][1], K.coords[b_][0])] for a_, b_ in K.edges]
for a, (nm, vec) in zip(axs, zip(names, [f, g, c, h])):
    s_ = np.abs(vec).max()
    lc = LineCollection(segs, array=vec, cmap="RdBu_r", linewidths=1.5, norm=matplotlib.colors.Normalize(-s_, s_))
    a.add_collection(lc)
    for (r0, r1, c0, c1) in holes:
        a.add_patch(plt.Rectangle((c0 - .5, r0 - .5), c1 - c0 + 1, r1 - r0 + 1, fc="#f2f2f2", ec="k", lw=0.7, hatch="////"))
    a.set_xlim(-1, K.L); a.set_ylim(K.L, -1); a.set_aspect("equal"); a.axis("off")
    sub_t = (r"$\|f\|^2=$" + f"{tot:.0f}") if nm[1] == "a" else (f"{100*(vec@vec)/tot:.0f}" + r"% of $\|f\|^2$")
    a.set_title(nm + "\n" + sub_t, fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_hodge.pdf", bbox_inches="tight"); plt.close(fig)
num["HodgeShareG"] = f"{100*(g@g)/tot:.0f}"; num["HodgeShareC"] = f"{100*(c@c)/tot:.0f}"; num["HodgeShareH"] = f"{100*(h@h)/tot:.1f}"
num["HodgeOrth"] = f"{abs(g@c)/tot:.0e}"

# ---------------------------------------------------------------- Fig: bounds
agg = d.groupby(["fam", "par"]).agg(m=("m", "mean")).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6))
for fam, col, mk in [("voronoi", C["blue"], "o"), ("tile", C["orange"], "s")]:
    sub = d[d.fam == fam]
    ax[0].scatter(sub.m, sub.rho_c, s=3, color=col, alpha=.18, linewidths=0)
    gm = sub.groupby("par").agg(m=("m", "mean"), med=("rho_c", "median"), q1=("rho_c", lambda x: x.quantile(.25)), q3=("rho_c", lambda x: x.quantile(.75)),
                                lo=("lo_c", "median")).sort_values("m")
    ax[0].plot(gm.m, gm.med, color=col, marker=mk, ms=3.5, lw=1.1, label=("graph-Voronoi" if fam=="voronoi" else "square tiles") + " (median)")
ax[0].axhline(1, color=C["grey"], lw=0.7); ax[0].axhline(0, color=C["grey"], lw=0.4, ls=":")
ax[0].set_xscale("log"); ax[0].set_ylim(0, 1.05); ax[0].set_xlabel("number of zones $m$"); ax[0].set_ylabel(r"$E_Z / E_\times$")
ax[0].set_title(r"(a) coarse gradient energy, $E_Z/E_\times\leq 1$"); ax[0].legend(loc="lower right", frameon=False)
for fam, col, mk in [("voronoi", C["blue"], "o"), ("tile", C["orange"], "s")]:
    sub = d[d.fam == fam]
    ax[1].scatter(sub.Delta, sub.leakE, s=4, color=col, alpha=.4, linewidths=0, marker=mk, label="graph-Voronoi" if fam == "voronoi" else "square tiles")
lim = [d.leakE[d.leakE > 0].min() * .5, d.Delta.max() * 2]
ax[1].plot(lim, lim, color="k", lw=0.8, label=r"$\|\ell\|^2=\Delta$")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel(r"certificate $\Delta$"); ax[1].set_ylabel(r"measured leakage energy $\|\ell\|^2=E_\times-E_Z$")
ax[1].set_title("(b) leakage into the cycle space"); ax[1].legend(loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(OUT + "fig_bounds.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig: topology & harmonic
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5))
for fam, col, mk in [("voronoi", C["blue"], "o"), ("tile", C["orange"], "s")]:
    z = zon[zon.fam == fam].groupby("par").agg(m=("m", "mean"), contr=("contractible", "mean"), kept=("beta1Z", lambda x: (x == meta["beta1"]).mean())).sort_values("m")
    ax[0].plot(z.m, z.contr, color=col, marker=mk, ms=4, lw=1.1, label=("graph-Voronoi" if fam == "voronoi" else "square tiles") + ": zones contractible")
    ax[0].plot(z.m, z.kept, color=col, marker="x", ms=6, lw=0, mew=1.0, label=("graph-Voronoi" if fam == "voronoi" else "square tiles") + r": $\beta_1(K_Z)=\beta_1(K)$")
ax[0].set_xscale("log"); ax[0].set_ylim(-0.03, 1.05); ax[0].set_xlabel("number of zones $m$"); ax[0].set_ylabel("fraction of zonings")
ax[0].set_title(r"(a) contractible zones vs. $\beta_1$ preserved", fontsize=7.5)
ax[0].legend(loc="center right", frameon=False, fontsize=6)
for fam, col, mk in [("voronoi", C["blue"], "o"), ("tile", C["orange"], "s")]:
    sub = cd[cd.fam == fam].copy()
    sub["hr"] = np.sqrt(sub.hZznorm ** 2) / sub.hnorm
    gm = sub.groupby("par").agg(m=("m", "mean"), med=("hr", "median"), q1=("hr", lambda x: x.quantile(.1)), q3=("hr", lambda x: x.quantile(.9))).sort_values("m")
    ax[1].errorbar(gm.m, gm.med, yerr=[gm.med - gm.q1, gm.q3 - gm.med], color=col, marker=mk, ms=3.5, lw=1.0, capsize=2, label="graph-Voronoi" if fam == "voronoi" else "square tiles")
ax[1].axhline(1, color="k", lw=0.7)
ax[1].set_xscale("log"); ax[1].set_xlabel("number of zones $m$"); ax[1].set_ylabel(r"$\|h_Z(P_1 z)\|\,/\,\|h\|$")
ax[1].set_title("(b) harmonic norm after zoning (10/50/90%)", fontsize=7.5); ax[1].legend(loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(OUT + "fig_topology.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig: performance
fw = pd.read_csv("../results/fenwick.csv"); sc = pd.read_csv("../results/scaling.csv")
sc_meta = json.load(open("../results/scaling_meta.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5))
big = fw[fw.query_side == fw.n_faces_side // 2]
ax[0].loglog(big.n_faces_side, big.t_area_us, "s-", color=C["red"], ms=3.5, lw=1.0, label=r"face sum, $O(|R|)$")
ax[0].loglog(big.n_faces_side, big.t_boundary_us, "^-", color=C["orange"], ms=3.5, lw=1.0, label=r"boundary walk, $O(\mathrm{perim})$")
ax[0].loglog(big.n_faces_side, big.t_bit_us, "o-", color=C["blue"], ms=3.5, lw=1.0, label=r"Stokes--Fenwick, $O(\log^2 n)$")
ax[0].set_xlabel(r"grid side $N$ (faces); query side $N/2$"); ax[0].set_ylabel(r"time per query ($\mu$s)")
ax[0].set_xticks([128,256,512,1024,2048]); ax[0].set_xticklabels(["128","256","512","1024","2048"]); ax[0].minorticks_off(); ax[0].set_title("(a) circulation queries (C++, 1 thread)"); ax[0].legend(frameon=False, loc="upper left")
ax[1].loglog(sc.V, sc.t_total, "o-", color=C["blue"], ms=3.5, lw=1.0, label="gradient + curl solves")
ref = sc.t_total.iloc[2] * (sc.V / sc.V.iloc[2])
ax[1].loglog(sc.V, ref, "--", color=C["grey"], lw=0.8, label="linear reference")
ax[1].set_xlabel("vertices $|V|$"); ax[1].set_ylabel("time (s)")
ax[1].set_title(f"(b) sparse Hodge decomposition (fitted slope {sc_meta['slope']:.2f})"); ax[1].legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "fig_perf.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- tables
def tex_table_perf():
    rows = []
    for _, r in fw.iterrows():
        rows.append(f"{int(r.n_faces_side)} & {int(r.query_side)} & {r.t_area_us:.2f} & {r.t_boundary_us:.2f} & {r.t_bit_us:.2f} & {r.t_update_us:.2f} & {r.t_update_naive_us:.2f} \\\\")
    return "\n".join(rows)
open("tab_fenwick.tex", "w").write(tex_table_perf())
open("tab_scaling.tex", "w").write("\n".join(
    f"{int(r.V):,} & {int(r.E):,} & {r.t_grad:.2f} & {r.t_curl:.2f} & {r.t_total:.2f} & {max(r.div_harm, r.curl_harm):.0e} \\\\".replace(",", "{,}") for _, r in sc.iterrows()))
hi = pd.read_csv("../results/hierarchy.csv")
open("tab_hier.tex", "w").write("\n".join(
    f"{int(r.tile)} & {int(r.zones):,} & {int(r.cross_edges):,} & {int(r.nnz_L):,} & {1e3*r.t_direct:.1f} & {1e3*r.t_galerkin:.1f} & {r.max_abs_diff:.0f} \\\\".replace(",", "{,}") for _, r in hi.iterrows()))
meta_h = json.load(open("../results/hierarchy_meta.json"))
num["HierV"] = f"{meta_h['V']:,}".replace(",", "{,}"); num["HierE"] = f"{meta_h['E']:,}".replace(",", "{,}")
num["SolveV"] = f"{int(sc.V.iloc[-1]):,}".replace(",", "{,}"); num["SolveT"] = f"{sc.t_total.iloc[-1]:.1f}"; num["SolveSlope"] = f"{sc_meta['slope']:.2f}"
big2 = fw[(fw.n_faces_side == 2048) & (fw.query_side == 1024)].iloc[0]
num["FenArea"] = f"{big2.t_area_us:.0f}"; num["FenBnd"] = f"{big2.t_boundary_us:.1f}"; num["FenBit"] = f"{big2.t_bit_us:.2f}"
num["FenMism"] = int(fw.mismatches.sum())
# per-scale summary table
sm = d.groupby(["fam", "par"]).agg(m=("m", "mean"), contr=("contractible", "mean"), rho=("rho_c", "median"), lo=("lo_c", "median"),
                                   leak=("leakE", "median"), delta=("Delta", "median")).reset_index()
sm = sm.sort_values(["fam", "m"], ascending=[False, True])
lines = []
for _, r in sm.iterrows():
    name = f"V-{int(r.par)}" if r.fam == "voronoi" else f"T-{int(r.par)}"
    lines.append(f"{name} & {r.m:.0f} & {100*r.contr:.0f} & {r.rho:.2f} & {r.lo:.2f} & {r.leak:.2f} & {r.delta:.1f} \\\\")
open("tab_scales.tex", "w").write("\n".join(lines))
with open("numbers.tex", "w") as fh:
    for k, v in num.items():
        fh.write(f"\\newcommand{{\\num{k}}}{{{v}}}\n")
print(json.dumps({k: str(v) for k, v in num.items()}, indent=1))
