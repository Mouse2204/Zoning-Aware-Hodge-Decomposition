"""
scripts/make_barrier_figure.py
Builds both 3-stage barrier-filtered CW complexes (Porto & Melbourne), saves exact
homological split & barrier summary metrics, and plots figs/fig_complex_barriers.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from scripts.prepare_porto import build_porto_complex
from scripts.prepare_melbourne_expanded import download_or_load_melbourne_expanded, build_expanded_complex


def _poly_coords_list(polys):
    verts = []
    for poly in polys:
        if poly.geom_type == "Polygon":
            verts.append(np.asarray(poly.exterior.coords)[:, :2])
        elif poly.geom_type == "MultiPolygon":
            for p in poly.geoms:
                verts.append(np.asarray(p.exterior.coords)[:, :2])
    return verts


def _edge_segments(K, mask):
    segs = []
    for geom in np.asarray(K.edge_geoms_ll, dtype=object)[mask]:
        coords = np.asarray(geom.coords)[:, :2]
        segs.append(coords)
    return segs


def build_barrier_summary_and_figure():
    K_porto = build_porto_complex(os.path.join(ROOT_DIR, "data/processed/porto_graph.graphml"))
    G_melb = download_or_load_melbourne_expanded()
    K_melb = build_expanded_complex(G_melb)

    summary = {
        "porto": dict(K_porto.barrier_summary),
        "melbourne": dict(K_melb.barrier_summary),
    }

    out_json = os.path.join(ROOT_DIR, "results/barrier_filtering_summary.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(f"Saved barrier summary to {out_json}:")
    print(json.dumps(summary, indent=2))

    plt.rcParams.update({"font.family": "serif", "font.size": 9.5})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=240)

    panels = [
        (axes[0], K_porto, "(a) Central Porto"),
        (axes[1], K_melb, "(b) Central Melbourne"),
    ]
    class_colors = {
        "water": "#38bdf8",
        "park": "#4ade80",
        "rail_cemetery": "#fb923c",
    }

    for ax, K, label in panels:
        coords_lonlat = K.coords[:, [1, 0]]
        kept_verts = _poly_coords_list(K.kept_polys)
        if kept_verts:
            pc_kept = PolyCollection(kept_verts, facecolors="#f5f0e6", edgecolors="none", alpha=0.88, zorder=1)
            ax.add_collection(pc_kept)

        for cls_name, color in class_colors.items():
            cls_polys = [it["poly"] for it in K.excluded_items if it["barrier_class"] == cls_name]
            cls_verts = _poly_coords_list(cls_polys)
            if cls_verts:
                pc_ex = PolyCollection(
                    cls_verts, facecolors=color, edgecolors="#1e293b", linewidths=0.55, alpha=0.82, zorder=2
                )
                ax.add_collection(pc_ex)

        ground_segs = _edge_segments(K, ~K.is_grade)
        grade_segs = _edge_segments(K, K.is_grade)
        if ground_segs:
            ax.add_collection(LineCollection(ground_segs, colors="#64748b", linewidths=0.45, alpha=0.72, zorder=3))
        if grade_segs:
            ax.add_collection(LineCollection(grade_segs, colors="#be123c", linewidths=1.55, alpha=0.95, zorder=4))

        ax.set_xlim(coords_lonlat[:, 0].min() - 0.001, coords_lonlat[:, 0].max() + 0.001)
        ax.set_ylim(coords_lonlat[:, 1].min() - 0.001, coords_lonlat[:, 1].max() + 0.001)
        ax.set_aspect("equal")
        ax.set_xlabel("Longitude ($^\\circ$)", fontsize=9)
        ax.set_ylabel("Latitude ($^\\circ$)", fontsize=9)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
        ax.tick_params(labelsize=8)
        bs = K.barrier_summary
        ax.set_title(
            f"{label}\n"
            f"$|V|={K.V:,}$, $|E|={K.E:,}$, $|F_{{\\mathrm{{kept}}}}|={K.F:,}$ ($F_{{\\mathrm{{excl}}}}={bs['F_excluded']}$ barriers)\n"
            f"$\\beta_1={K.b1}$ ($\\beta_1^{{\\mathrm{{bar}}}}={K.b1_bar} + \\beta_1^{{\\mathrm{{grade}}}}={K.b1_grade}$)",
            fontsize=9.0,
            fontweight="bold",
            pad=5,
        )

    legend_handles = [
        Patch(facecolor="#f5f0e6", edgecolor="#94a3b8", label="Filled City Blocks ($F_{\\mathrm{kept}}$)"),
        Patch(facecolor="#38bdf8", edgecolor="#1e293b", label="Excluded Barrier: Water"),
        Patch(facecolor="#4ade80", edgecolor="#1e293b", label="Excluded Barrier: Park / Garden"),
        Patch(facecolor="#fb923c", edgecolor="#1e293b", label="Excluded Barrier: Rail / Cemetery"),
        Line2D([0], [0], color="#64748b", lw=1.0, label="Ground Road 1-Cells ($E_{\\mathrm{ground}}$)"),
        Line2D([0], [0], color="#be123c", lw=2.0, label="Grade-Separated Bridges/Tunnels ($E_{\\mathrm{grade}}$)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.3,
        bbox_to_anchor=(0.5, -0.015),
    )
    fig.tight_layout(rect=[0, 0.14, 1, 1])

    out_pdf = os.path.join(ROOT_DIR, "figs/fig_complex_barriers.pdf")
    out_png = os.path.join(ROOT_DIR, "figs/fig_complex_barriers.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved barrier figure to {out_pdf} and {out_png}")


if __name__ == "__main__":
    build_barrier_summary_and_figure()
