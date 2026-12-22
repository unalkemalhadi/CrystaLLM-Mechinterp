"""
Generate four simple, slide-ready figures for the CrystaLLM-200M Layer-11 TopK SAE experiment.

Purpose:
    Reads `results_exp4_sae_200m.json` and produces four uncluttered presentation visuals:
      - fig5_sae_architecture_200m.png       (TopK SAE architecture schematic with real 200M metrics)
      - fig6_sae_200m_quality_and_sections.png (Live splice fidelity + 9-section feature allocation)
      - fig7_sae_200m_discovered_concepts.png  (Top unsupervised AUROC & continuous |Pearson r| features)
      - fig8_sae_200m_causal_steering.png      (3 live single-feature causal steering & ablation checks)

Usage:
    python plot_sae_200m_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

DIR_200M = Path(__file__).resolve().parent
IN_JSON = DIR_200M / "results_exp4_sae_200m.json"

C_BLUE = "#1F5AA6"
C_TEAL = "#2A8C5F"
C_ORANGE = "#D95F02"
C_RED = "#C93B3B"
C_PURPLE = "#6F42C1"
C_GRAY = "#8C8C8C"
C_LIGHT_BLUE = "#EBF3FC"
C_LIGHT_ORANGE = "#FFF3E6"
C_LIGHT_GREEN = "#EBF7F0"
C_LIGHT_PURPLE = "#F3EEFA"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.22,
})


def _box(ax, x, y, w, h, title, body, fc, ec, title_size=10.5, body_size=8.9):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=2.0, zorder=3,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.77, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=ec, zorder=4)
    ax.text(x + w / 2, y + h * 0.36, body, ha="center", va="center",
            fontsize=body_size, color="#222222", linespacing=1.35, zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", y_off=0.03):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.50", color="#333333", lw=2.0),
        zorder=5,
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + y_off, label, ha="center", va="bottom",
                fontsize=8.8, fontweight="bold", color="#222222",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85), zorder=6)


def plot_fig5_architecture(data: dict):
    """Figure 5: Clean slide diagram of TopK SAE spliced into Layer 11 of CrystaLLM-200M."""
    cfg = data["sae_config"]
    rec = data["reconstruction"]
    fid = data["live_fidelity"]
    st = data["analysis"]["steering_targets"]

    fig, ax = plt.subplots(figsize=(14.8, 5.6))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Main pipeline boxes (left -> right) with generous arrow gaps
    _box(ax, 0.00, 0.42, 0.155, 0.38,
         "CrystaLLM-200M",
         "Layers L0 - L11\n(75% depth)\n\nDense residual\nx in R^1024",
         C_LIGHT_BLUE, C_BLUE)

    _box(ax, 0.205, 0.42, 0.16, 0.38,
         "Encoder + TopK",
         "W_enc(x - b_dec)\n+ b_enc -> ReLU\n\nKeep ONLY top 32\n(99.2% zeros!)",
         C_LIGHT_ORANGE, C_ORANGE)

    _box(ax, 0.415, 0.38, 0.19, 0.46,
         "Sparse Concepts (f)",
         f"4,096 features (4x)\n32 active / token\n\nF{st['gamma_120']['feature_id']}: gamma = 120°\n"
         f"F{st['b_eq_a_symmetry']['feature_id']}: Symmetry b = a\nF{st['lattice_a']['feature_id']}: Lattice size a",
         C_LIGHT_PURPLE, C_PURPLE, title_size=10.5, body_size=8.8)

    _box(ax, 0.655, 0.42, 0.15, 0.38,
         "Decoder",
         "x_hat = W_dec f\n      + b_dec\n\nLinear sum of 32\nconcept vectors",
         C_LIGHT_GREEN, C_TEAL)

    _box(ax, 0.855, 0.42, 0.145, 0.38,
         "Rest of 200M",
         "Layers L12 - L15\n-> LayerNorm\n-> lm_head\n\nNext CIF token",
         C_LIGHT_BLUE, C_BLUE)

    _arrow(ax, 0.168, 0.61, 0.193, 0.61, "x")
    _arrow(ax, 0.378, 0.61, 0.403, 0.61, "f")
    _arrow(ax, 0.618, 0.61, 0.643, 0.61, "32")
    _arrow(ax, 0.818, 0.61, 0.843, 0.61, "x_hat")

    # Bottom banners with clean horizontal separation
    banner_left = patches.FancyBboxPatch(
        (0.00, 0.04), 0.45, 0.24,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=1.4, zorder=2,
    )
    ax.add_patch(banner_left)
    ax.text(0.225, 0.22, "Why SAE? (Superposition -> Clean Concepts)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#222222")
    ax.text(0.225, 0.115,
            "1,024 neurons mix thousands of crystal & chemical features.\n"
            "Rebuilding x from only 32 of 4,096 features separates them.",
            ha="center", va="center", fontsize=8.8, color="#333333", linespacing=1.4)

    banner_right = patches.FancyBboxPatch(
        (0.49, 0.04), 0.51, 0.24,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="#EEF6F2", edgecolor=C_TEAL, linewidth=1.6, zorder=2,
    )
    ax.add_patch(banner_right)
    ax.text(0.745, 0.22, "Measured Live 200M Fidelity (400 Unseen Crystals)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_TEAL)
    ax.text(
        0.745, 0.115,
        f"Test R^2 = {rec['r2_explained_var']*100:.1f}%   |   "
        f"Loss Recovered = {fid['loss_recovered_all']*100:.1f}%   |   "
        f"Top-1 Match = {fid['top1_agreement_all']*100:.1f}%\n"
        f"Alive = {rec['alive_features']:,} / {cfg['n_features']:,} ({rec['dead_features']} dead)   |   "
        f"Trained on {cfg['n_train_tokens']:,} tokens (no labels)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A1A1A", linespacing=1.45,
    )

    ax.text(0.50, 0.93, "TopK Sparse Autoencoder (SAE) Architecture on CrystaLLM-200M (Layer 11)",
            ha="center", va="center", fontsize=14.2, fontweight="bold", color="#111111")

    out = DIR_200M / "fig5_sae_architecture_200m.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig6_quality_and_sections(data: dict):
    """Figure 6: Live splice NLL fidelity + CIF section specialization across 4,096 features."""
    fid = data["live_fidelity"]
    rec = data["reconstruction"]
    sec = data["analysis"]["section_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), gridspec_kw={"width_ratios": [0.85, 1.25], "wspace": 0.34})

    # Panel (a): Live Model Fidelity (NLL comparison)
    labels = ["Clean 200M\n(Original)", "Live SAE\n(32 / 4096)", "Mean Ablation\n(No Layer 11)"]
    vals = [fid["clean_nll_all"], fid["sae_nll_all"], fid["mean_ablation_nll_all"]]
    colors = [C_BLUE, C_TEAL, C_RED]
    bars = ax1.bar(labels, vals, color=colors, width=0.52, zorder=3)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.025, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max(vals) * 1.24)
    ax1.set_ylabel("Next-Token Cross-Entropy Loss (NLL, lower = better)")
    ax1.set_title("(a) Live Layer-11 Splice Fidelity", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    kpi = (
        f"Loss Recovered:  {fid['loss_recovered_all']*100:.2f}%\n"
        f"Top-1 Token Match:  {fid['top1_agreement_all']*100:.1f}%\n"
        f"Test R^2:  {rec['r2_explained_var']*100:.1f}%\n"
        f"Alive Features:  {rec['alive_features']:,} / 4,096"
    )
    ax1.text(0.04, 0.88, kpi, transform=ax1.transAxes, va="top", ha="left",
             fontsize=9.4, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#EEF6F2", edgecolor=C_TEAL, lw=1.4))

    # Panel (b): CIF Section Allocation (Feature Share % vs Token Share %)
    sec_sorted = sorted(sec, key=lambda x: x["dominant_features"])
    names = [s["section"] for s in sec_sorted]
    f_share = [s["feature_share_pct"] for s in sec_sorted]
    t_share = [s["token_share_pct"] for s in sec_sorted]
    y = np.arange(len(names))
    h = 0.36

    ax2.barh(y + h / 2, f_share, height=h, color=C_BLUE, label="SAE Feature Share (% of 4,096)", zorder=3)
    ax2.barh(y - h / 2, t_share, height=h, color="#C8D6E5", label="CIF Token Share (% of text)", zorder=3)
    for yi, fs, s_obj in zip(y, f_share, sec_sorted):
        ax2.text(fs + 0.6, yi + h / 2, f"{fs:.1f}% ({s_obj['dominant_features']})",
                 va="center", ha="left", fontsize=8.8, fontweight="bold", color="#1A1A1A")

    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=9.8)
    ax2.set_xlabel("Share (%)")
    ax2.set_xlim(0, max(max(f_share), max(t_share)) * 1.28)
    ax2.set_title("(b) How 4,096 Features Divide CIF Sections", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9.2)

    fig.suptitle("CrystaLLM-200M Layer-11 TopK SAE: Fidelity & Section Specialization", fontsize=14.2, fontweight="bold", y=1.02)
    out = DIR_200M / "fig6_sae_200m_quality_and_sections.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig7_discovered_concepts(data: dict):
    """Figure 7: Top unsupervised binary AUROC & continuous physical |r| features in 200M."""
    bins = data["analysis"]["binary_concepts"]
    conts = data["analysis"]["continuous_concepts"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"wspace": 0.42})

    # Panel (a): Top 10 Binary Concepts (pick top crystal + chemical cleanly)
    # Remove duplicate Cubic entry so every bar is a distinct concept
    filtered_bins = [b for b in bins if b["concept"] != "Cubic (struct)"]
    top_bins = sorted(filtered_bins, key=lambda x: x["auroc"], reverse=True)[:11][::-1]
    y1 = np.arange(len(top_bins))
    vals1 = [b["auroc"] for b in top_bins]
    cols1 = [C_BLUE if b["group"] == "Crystallographic" else C_TEAL for b in top_bins]
    lbls1 = [f"{b['concept']}  (F{b['feature_id']})" for b in top_bins]

    ax1.barh(y1, vals1, color=cols1, height=0.62, zorder=3)
    for yi, v in zip(y1, vals1):
        ax1.text(v + 0.008, yi, f"{v:.3f}", va="center", ha="left", fontsize=9.2, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(lbls1, fontsize=9.4)
    ax1.set_xlim(0.5, 1.09)
    ax1.axvline(0.5, color="#AAAAAA", lw=1, linestyle=":")
    ax1.set_xlabel("Single-Feature AUROC (400 Unseen Crystals)")
    ax1.set_title("(a) Discovered Binary Concepts (Blue: Symmetry, Green: Chem)", pad=10, fontsize=11.3)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)

    # Panel (b): Continuous Physical Correlations |Pearson r|
    top_cont = sorted(conts, key=lambda x: x["abs_r"], reverse=True)[::-1]
    y2 = np.arange(len(top_cont))
    vals2 = [c["abs_r"] for c in top_cont]
    cols2 = [C_ORANGE if c["pearson_r"] >= 0 else C_PURPLE for c in top_cont]
    lbls2 = [f"{c['property']}  (F{c['feature_id']})" for c in top_cont]

    ax2.barh(y2, vals2, color=cols2, height=0.60, zorder=3)
    for yi, c in zip(y2, top_cont):
        ax2.text(c["abs_r"] + 0.015, yi, f"r = {c['pearson_r']:+.2f}", va="center", ha="left", fontsize=9.2, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbls2, fontsize=9.4)
    ax2.set_xlim(0, 1.12)
    ax2.set_xlabel("Single-Feature |Pearson r| (400 Unseen Crystals)")
    ax2.set_title("(b) Continuous Physical Properties (Orange: +r, Purple: -r)", pad=10, fontsize=11.3)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)

    fig.suptitle("Unsupervised Monosemantic Features Discovered in CrystaLLM-200M (Layer 11)", fontsize=14.2, fontweight="bold", y=1.02)
    out = DIR_200M / "fig7_sae_200m_discovered_concepts.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig8_causal_steering(data: dict):
    """Figure 8: Three live single-feature causal steering & ablation tests vs. random features."""
    c = data["causal_checks"]
    t1 = c["test1_gamma_120"]
    t2 = c["test2_lattice_a"]
    t3 = c["test3_b_eq_a_copying"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.9), gridspec_kw={"wspace": 0.30})

    # Panel (a): Gamma = 120 deg Steering (on 90 deg) + Ablation (on 120 deg)
    x = np.arange(2)
    w = 0.24
    base_vals = [t1["steer_on_90_clean_p120_pct"], t1["ablate_on_120_base_p120_pct"]]
    feat_vals = [t1["steer_on_90_feature_p120_pct"], t1["ablate_on_120_feature_p120_pct"]]
    rand_vals = [t1["steer_on_90_random_p120_pct"], t1["ablate_on_120_random_p120_pct"]]

    b1 = ax1.bar(x - w, base_vals, w, color="#B8C9DC", label="Baseline", zorder=3)
    b2 = ax1.bar(x, feat_vals, w, color=C_BLUE, label=f"Target Feature (F{t1['feature_id']})", zorder=3)
    b3 = ax1.bar(x + w, rand_vals, w, color=C_GRAY, label="Random Features (5x)", zorder=3)
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Steer +F on\n90° Crystals", "Ablate F on\n120° Crystals"], fontsize=9.8)
    ax1.set_ylabel("Live Model P(gamma = 120°)  (%)")
    ax1.set_ylim(0, 140)
    ax1.set_title(f"(a) Angle Control: F{t1['feature_id']}\n(gamma = 90° <-> 120°)", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.4)

    # Panel (b): Lattice Constant `a` Continuous Shift
    lbl2 = [f"+F{t2['feature_id']}\n(Increase)", f"-F{t2['feature_id']}\n(Decrease)", "Random\nFeatures"]
    v2 = [t2["mean_shift_plus_A"], t2["mean_shift_minus_A"], t2["mean_shift_random_A"]]
    c2 = [C_TEAL, C_ORANGE, C_GRAY]
    bars2 = ax2.bar(lbl2, v2, color=c2, width=0.52, zorder=3)
    ax2.axhline(0, color="#222222", lw=1.1)
    lim2 = max(0.35, max(abs(val) for val in v2) * 1.38)
    ax2.set_ylim(-lim2, lim2)
    for b, v in zip(bars2, v2):
        va = "bottom" if v >= 0 else "top"
        off = lim2 * 0.04 if v >= 0 else -lim2 * 0.04
        ax2.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f} Å", ha="center", va=va, fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Mean Generated Lattice Shift Δa (Å)")
    ax2.set_title(f"(b) Lattice Size Control: F{t2['feature_id']}\n(Continuous Δa on {t2['n_cifs']} Crystals)", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    # Panel (c): Symmetry b=a Steering on Orthorhombic/Monoclinic (b != a) Crystals
    lbl3 = ["Clean\n(b != a)", f"+F{t3['feature_id']}\n(b = a Feat.)", "Random\nFeatures"]
    v3 = [t3["clean_p_copy_a_pct"], t3["steer_feature_p_copy_a_pct"], t3["steer_random_p_copy_a_pct"]]
    c3 = ["#B8C9DC", C_PURPLE, C_GRAY]
    bars3 = ax3.bar(lbl3, v3, color=c3, width=0.52, zorder=3)
    for b, v in zip(bars3, v3):
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax3.set_ylabel("P(b copies a's 1st digit)  (%)")
    ax3.set_ylim(0, max(68, max(v3) * 1.28))
    ax3.set_title(f"(c) Symmetry Control: F{t3['feature_id']}\n(Force b = a on Ortho/Mono Crystals)", pad=10)
    ax3.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    fig.suptitle("Causal Verification in Live CrystaLLM-200M: Single SAE Feature vs. Random Features", fontsize=14.0, fontweight="bold", y=1.03)
    out = DIR_200M / "fig8_sae_200m_causal_steering.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    data = json.loads(IN_JSON.read_text())
    plot_fig5_architecture(data)
    plot_fig6_quality_and_sections(data)
    plot_fig7_discovered_concepts(data)
    plot_fig8_causal_steering(data)


if __name__ == "__main__":
    main()
