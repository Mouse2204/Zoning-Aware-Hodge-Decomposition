"""
scripts/update_all_figs_and_macros.py
Generates clean, publication-grade non-ANN figures (PDF fonttype 42, zero glyph bugs)
from the authoritative CSV results, updates numbers.tex, and prints exact summary stats.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIGS_DIR = os.path.join(ROOT_DIR, "figs")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(FIGS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.02)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})


def make_figs_and_macros():
    df_f1 = pd.read_csv(os.path.join(RESULTS_DIR, "frontier1_topazp_benchmark.csv"))
    df_f2 = pd.read_csv(os.path.join(RESULTS_DIR, "frontier2_temporal_hodge.csv"))
    df_melb = pd.read_csv(os.path.join(RESULTS_DIR, "melbourne_zoning_benchmark.csv"))
    with open(os.path.join(RESULTS_DIR, "melbourne_expanded_hodge_summary.json")) as fp:
        melb_meta = json.load(fp)
    with open(os.path.join(RESULTS_DIR, "porto_hodge_summary.json")) as fp:
        porto_meta = json.load(fp)
    with open(os.path.join(RESULTS_DIR, "porto_gps_diagnostics.json")) as fp:
        gps_diag = json.load(fp)
    with open(os.path.join(RESULTS_DIR, "barrier_filtering_summary.json")) as fp:
        barrier_meta = json.load(fp)

    b1_porto = int(barrier_meta["porto"]["beta1"])
    b1_melb = int(barrier_meta["melbourne"]["beta1"])

    palette = {
        "TopAZP (Ours)": "#27ae60",
        "Classical AZP": "#d35400",
        "Graph-Voronoi": "#e74c3c",
        "Uber-H3": "#2980b9",
    }
    matched_methods = ["Graph-Voronoi", "Classical AZP", "TopAZP (Ours)"]
    matched_palette = {k: palette[k] for k in matched_methods}
    df_f1_plot = df_f1.copy()
    df_f1_plot["Family"] = df_f1_plot["Method"].apply(lambda s: "Uber-H3" if "H3" in str(s) else str(s))
    df_f1_matched = df_f1_plot[df_f1_plot["Family"].isin(matched_methods)].copy()

    # ------------------------------------------------------------------
    # 1. fig_topazp_optimization.pdf (Porto Frontier 1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4))
    sns.barplot(
        data=df_f1_matched, x="Scale_m", y="Contractibility_Rate", hue="Family",
        hue_order=matched_methods, palette=matched_palette,
        errorbar="sd", ax=axes[0],
    )
    axes[0].set_title(r"(a) Euler-Admissible / Contractible Zones (%)", fontweight="bold")
    axes[0].set_xlabel("Number of Zones (m)")
    axes[0].set_ylabel("Admissible / Contractible (%)")
    axes[0].set_ylim(0, 108)

    sns.lineplot(
        data=df_f1_plot, x="Scale_m", y="Beta1_Kept", hue="Family", style="Family",
        palette=palette, markers=True, dashes=False, lw=2.4, markersize=7, errorbar="sd", ax=axes[1],
    )
    axes[1].axhline(b1_porto, color="black", linestyle=":", lw=1.4, label=rf"True $\beta_1(K)={b1_porto}$")
    axes[1].set_title(r"(b) Preserved 1-Homology $\beta_1(K_Z)$", fontweight="bold")
    axes[1].set_xlabel("Number of Zones (m)")
    axes[1].set_ylabel(r"Coarse Betti Number $\beta_1(K_Z)$")
    axes[1].set_xscale("log")
    axes[1].legend(loc="lower right", fontsize=8.5)

    sns.lineplot(
        data=df_f1_plot, x="Scale_m", y="Leakage", hue="Family", style="Family",
        palette=palette, markers=True, dashes=False, lw=2.4, markersize=7, errorbar="sd", ax=axes[2],
    )
    axes[2].set_title(r"(c) Spurious Cycle Leakage $\|\ell\|^2$", fontweight="bold")
    axes[2].set_xlabel("Number of Zones (m)")
    axes[2].set_ylabel(r"Leakage Energy $\|\ell\|^2$")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        plt.savefig(os.path.join(FIGS_DIR, f"fig_topazp_optimization.{ext}"), dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 2. fig_spatiotemporal_hodge.pdf (Porto Frontier 2: Real 24h)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4))
    axes[0].plot(df_f2["Hour"], df_f2["Share_Gradient"], label="Gradient (Source-Sink)", color="#2980b9", lw=2.4)
    axes[0].plot(df_f2["Hour"], df_f2["Share_Curl"], label="Curl (Local Loops)", color="#e67e22", lw=2.4)
    axes[0].plot(df_f2["Hour"], df_f2["Share_Harmonic"], label="Harmonic (Douro Bridges)", color="#27ae60", lw=2.4)
    axes[0].set_title("(a) 24-Bin Diurnal Profile: Hour-of-Day Energy Shares (%)", fontweight="bold")
    axes[0].set_xlabel("Local Hour of Day (Europe/Lisbon, UTC+1)")
    axes[0].set_ylabel("Share of Total Flow Energy (%)")
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].legend(loc="center right", fontsize=8.5)

    axes[1].plot(df_f2["Hour"], df_f2["Delta_Certificate"], label=r"Certificate Envelope $\Delta(t)$", color="#c0392b", lw=2.2, ls="--")
    axes[1].plot(df_f2["Hour"], df_f2["Leakage"], label=r"Actual Leakage $\|\ell(t)\|^2$", color="#8e44ad", lw=2.4)
    axes[1].fill_between(df_f2["Hour"], 0, df_f2["Leakage"], color="#8e44ad", alpha=0.22)
    axes[1].set_title("(b) Diurnal Certificate Envelope vs. Spurious Leakage", fontweight="bold")
    axes[1].set_xlabel("Local Hour of Day (Europe/Lisbon, UTC+1)")
    axes[1].set_ylabel("Energy")
    axes[1].set_xticks(range(0, 24, 3))
    axes[1].legend(loc="upper right", fontsize=8.5)

    axes[2].plot(df_f2["Hour"], df_f2["E_Harmonic"], color="#16a085", lw=2.4, marker="o", markersize=4.5)
    axes[2].set_title(r"(c) Douro River Diurnal Harmonic Circulation $E_h(b)$", fontweight="bold")
    axes[2].set_xlabel("Local Hour of Day (Europe/Lisbon, UTC+1)")
    axes[2].set_ylabel(r"Harmonic Energy $\|h(t)\|^2$")
    axes[2].set_xticks(range(0, 24, 3))

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        plt.savefig(os.path.join(FIGS_DIR, f"fig_spatiotemporal_hodge.{ext}"), dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 3. fig_master_unified_dashboard.pdf (Clean 2x2 Porto Dashboard)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    sns.barplot(
        data=df_f1_matched, x="Scale_m", y="Contractibility_Rate", hue="Family",
        hue_order=matched_methods, palette=matched_palette,
        errorbar="sd", ax=ax1,
    )
    ax1.set_title("(a) Topology-Aware Regionalization: Admissible / Contractible (%)", fontweight="bold")
    ax1.set_xlabel("Number of Zones (m)")
    ax1.set_ylabel("Admissible / Contractible (%)")
    ax1.set_ylim(0, 108)
    ax1.legend(loc="upper left", fontsize=8.0)

    sns.lineplot(
        data=df_f1_plot, x="Scale_m", y="Beta1_Kept", hue="Family", style="Family",
        palette=palette, markers=True, dashes=False, lw=2.4, markersize=7, errorbar="sd", ax=ax2,
    )
    ax2.axhline(b1_porto, color="black", linestyle=":", lw=1.3, label=rf"True $\beta_1 = {b1_porto}$")
    ax2.set_title(r"(b) Topology-Aware Regionalization: 1-Homology $\beta_1(K_Z)$", fontweight="bold")
    ax2.set_xlabel("Number of Zones (m)")
    ax2.set_ylabel(r"Coarse Betti Number $\beta_1(K_Z)$")
    ax2.set_xscale("log")
    ax2.legend(loc="lower right", fontsize=8.5)

    ax3.plot(df_f2["Hour"], df_f2["Share_Gradient"], label="Gradient", color="#2980b9", lw=2.3)
    ax3.plot(df_f2["Hour"], df_f2["Share_Curl"], label="Curl", color="#e67e22", lw=2.3)
    ax3.plot(df_f2["Hour"], df_f2["Share_Harmonic"], label="Harmonic", color="#27ae60", lw=2.3)
    ax3.set_title("(c) 24-Bin Diurnal Profile: Hour-of-Day Energy Shares (%)", fontweight="bold")
    ax3.set_xlabel("Local Hour of Day (Europe/Lisbon, UTC+1)")
    ax3.set_ylabel("Energy Share (%)")
    ax3.set_xticks(range(0, 24, 3))
    ax3.legend(loc="center right", fontsize=8.5)

    ax4.plot(df_f2["Hour"], df_f2["Delta_Certificate"], label=r"$\Delta(t)$ Bound", color="#c0392b", lw=2.2, ls="--")
    ax4.plot(df_f2["Hour"], df_f2["Leakage"], label=r"Actual Leakage $\|\ell(t)\|^2$", color="#8e44ad", lw=2.3)
    ax4.fill_between(df_f2["Hour"], 0, df_f2["Leakage"], color="#8e44ad", alpha=0.22)
    ax4.set_title("(d) Diurnal Certificate Envelope vs. Spurious Leakage", fontweight="bold")
    ax4.set_xlabel("Local Hour of Day (Europe/Lisbon, UTC+1)")
    ax4.set_ylabel("Energy")
    ax4.set_xticks(range(0, 24, 3))
    ax4.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "ZONING OPTIMIZATION AND 24-BIN DIURNAL HODGE PROFILE ON PORTO FLOWS",
        fontsize=13, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ["png", "pdf"]:
        plt.savefig(os.path.join(FIGS_DIR, f"fig_master_unified_dashboard.{ext}"), dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 4. fig_melbourne_zoning.pdf (Cross-city validation chart)
    # ------------------------------------------------------------------
    df_melb_plot = df_melb.copy()
    df_melb_plot["Family"] = df_melb_plot["Method"].apply(lambda s: "Uber-H3" if "H3" in str(s) else str(s))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    sns.lineplot(
        data=df_melb_plot, x="Scale_m", y="Beta1_Kept", hue="Family", style="Family",
        palette=palette, markers=True, dashes=False, lw=2.3, markersize=7, errorbar="sd", ax=axes[0],
    )
    axes[0].axhline(b1_melb, color="black", linestyle=":", lw=1.3, label=rf"True $\beta_1(K)={b1_melb}$")
    axes[0].set_title(r"(a) Melbourne 1-Homology Retention $\beta_1(K_Z)$", fontweight="bold")
    axes[0].set_xlabel("Number of Zones (m)")
    axes[0].set_ylabel(r"Coarse Betti Number $\beta_1(K_Z)$")
    axes[0].legend(loc="lower right", fontsize=8.5)

    sns.lineplot(
        data=df_melb_plot, x="Scale_m", y="EZ_over_Ex", hue="Family", style="Family",
        palette=palette, markers=True, dashes=False, lw=2.3, markersize=7, errorbar="sd", ax=axes[1],
    )
    axes[1].axhline(1.0, color="#6b6b6b", linestyle="--", lw=1.1, label=r"Upper Bound $E_Z \leq E_\times$")
    axes[1].set_title(r"(b) Melbourne Gradient Retention $E_Z / E_\times$", fontweight="bold")
    axes[1].set_xlabel("Number of Zones (m)")
    axes[1].set_ylabel(r"$E_Z / E_\times$")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        plt.savefig(os.path.join(FIGS_DIR, f"fig_melbourne_zoning.{ext}"), dpi=300, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 5. Clean numbers.tex (remove GNN macros, add Melbourne macros)
    # ------------------------------------------------------------------
    num_path = os.path.join(ROOT_DIR, "numbers.tex")
    with open(num_path, "r", encoding="utf-8") as fp:
        lines = [
            ln for ln in fp
            if not ln.startswith("\\newcommand{\\numGnn")
            and not ln.startswith("\\newcommand{\\numMelb")
            and not ln.startswith("\\newcommand{\\numPorto")
        ]
    lines = [ln for ln in lines if ln.strip()] + ["\n"]
    lines.extend([
        f"\\newcommand{{\\numPortoV}}{{{porto_meta['V']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numPortoE}}{{{porto_meta['E']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numPortoEground}}{{{porto_meta['E_ground']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numPortoEgrade}}{{{porto_meta['E_grade']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numPortoF}}{{{porto_meta['F']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numPortoBetaOne}}{{{porto_meta['beta_1']}}}\n",
        f"\\newcommand{{\\numPortoBetaOneBar}}{{{porto_meta['beta1_bar']}}}\n",
        f"\\newcommand{{\\numPortoBetaOneGrade}}{{{porto_meta['beta1_grade']}}}\n",
        f"\\newcommand{{\\numPortoCground}}{{{barrier_meta['porto']['c_ground']}}}\n",
        f"\\newcommand{{\\numPortoActiveEdges}}{{{porto_meta['active_edges']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numPortoCoverage}}{{{porto_meta['coverage_pct']}}}\n",
        f"\\newcommand{{\\numPortoShareG}}{{{porto_meta['gradient_share_pct']}}}\n",
        f"\\newcommand{{\\numPortoShareC}}{{{porto_meta['curl_share_pct']}}}\n",
        f"\\newcommand{{\\numPortoShareH}}{{{porto_meta['harmonic_share_pct']}}}\n",
        "\\newcommand{\\numPortoTrips}{20{,}000}\n",
        f"\\newcommand{{\\numPortoSampled}}{{{gps_diag['raw_rows_scanned']:,}}}".replace(",", "{,}") + "\n",
        "\n",
        f"\\newcommand{{\\numMelbV}}{{{melb_meta['V']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numMelbE}}{{{melb_meta['E']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numMelbEground}}{{{melb_meta['E_ground']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numMelbEgrade}}{{{melb_meta['E_grade']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numMelbF}}{{{melb_meta['F']:,}}}".replace(",", "{,}") + "\n",
        f"\\newcommand{{\\numMelbBetaOne}}{{{melb_meta['beta_1']}}}\n",
        f"\\newcommand{{\\numMelbBetaOneBar}}{{{melb_meta['beta1_bar']}}}\n",
        f"\\newcommand{{\\numMelbBetaOneGrade}}{{{melb_meta['beta1_grade']}}}\n",
        f"\\newcommand{{\\numMelbCground}}{{{barrier_meta['melbourne']['c_ground']}}}\n",
        f"\\newcommand{{\\numMelbCoverage}}{{{melb_meta['coverage_pct']}}}\n",
        f"\\newcommand{{\\numMelbShareG}}{{{melb_meta['gradient_share_pct']}}}\n",
        f"\\newcommand{{\\numMelbShareC}}{{{melb_meta['curl_share_pct']}}}\n",
        f"\\newcommand{{\\numMelbShareH}}{{{melb_meta['harmonic_share_pct']}}}\n",
    ])
    with open(num_path, "w", encoding="utf-8") as fp:
        fp.writelines(lines)

    # ------------------------------------------------------------------
    # 6. Print authoritative summaries for main.tex verification
    # ------------------------------------------------------------------
    print("\n=== PORTO FRONTIER 1 SUMMARY (MEANS) ===")
    print(df_f1.groupby(["Method", "Scale_m"])[["Contractibility_Rate", "Beta1_Kept", "Beta1_Retention", "EZ_over_Ex", "Leakage", "Delta"]].mean().to_string())

    print("\n=== PORTO FRONTIER 2 (24H) SUMMARY ===")
    h_norms = np.sqrt(df_f2["E_Harmonic"].values)
    f_peak_idx = int(df_f2["Total_Energy"].idxmax())
    h_peak_idx = int(df_f2["E_Harmonic"].idxmax())
    ratios = df_f2["Leakage"] / df_f2["Delta_Certificate"]
    print(f"Peak Total Energy: Hour {int(df_f2.loc[f_peak_idx, 'Hour'])} -> {df_f2.loc[f_peak_idx, 'Total_Energy']:.2e}")
    print(f"Peak Harmonic Energy: Hour {int(df_f2.loc[h_peak_idx, 'Hour'])} -> {df_f2.loc[h_peak_idx, 'E_Harmonic']:.2e}")
    print(f"All 24h Leakage <= Delta: {(df_f2['Leakage'] <= df_f2['Delta_Certificate']).all()}, median ratio = {ratios.median():.3f}, max ratio = {ratios.max():.3f}")

    print("\n=== MELBOURNE SUMMARY (MEANS) ===")
    print(df_melb.groupby(["Method", "Scale_m"])[["Contractibility_Rate", "Beta1_Kept", "Beta1_Retention", "EZ_over_Ex", "Leakage", "Delta"]].mean().to_string())
    print(f"All Melbourne bounds OK: {(df_melb['ok_up'] & df_melb['ok_lo'] & df_melb['ok_leak'] & df_melb['ok_hdiff']).all()} ({len(df_melb)}/{len(df_melb)})")


if __name__ == "__main__":
    make_figs_and_macros()
