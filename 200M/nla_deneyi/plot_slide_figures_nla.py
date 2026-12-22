"""Generate 4 clean, uncluttered slide-ready figures for the CrystaLLM-200M NLA-AR experiment.

Matches the exact visual language, color palette, typography, and wide 16:9 slide proportions
of `200M/plot_sae_200m_figures.py` (continuing the deck sequence after fig8):
  - figures/slide_fig9_nla_architecture_200m.png
  - figures/slide_fig10_nla_fidelity_and_baselines.png
  - figures/slide_fig11_nla_vs_sae_causal_steering.png
  - figures/slide_fig12_nla_sae_convergence.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

NLA_DIR = Path(__file__).resolve().parent
RESULTS_DIR = NLA_DIR / "results"
FIGURES_DIR = NLA_DIR / "figures"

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
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.22,
})


def _box(ax, x, y, w, h, title, body, fc, ec, title_size=10.5, body_size=8.8):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=2.0, zorder=3,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.78, title, ha="center", va="center",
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
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=6)


def _pick(sweep: list[dict], alpha_val: float) -> dict:
    for row in sweep:
        if abs(row["alpha"] - alpha_val) < 1e-6:
            return row
    return sweep[-1]


def plot_slide_fig9_architecture(m2: dict):
    """Slide Fig 9: Clean schematic of Text-to-Steering NLA-AR on CrystaLLM-200M (mirrors fig5)."""
    rec = m2["reconstruction"]["ar_finetuned_in_template"]
    live = m2["live_splice_fidelity"]["ar_finetuned_in_template"]

    fig, ax = plt.subplots(figsize=(14.8, 5.6))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    _box(ax, 0.00, 0.40, 0.185, 0.40,
         "1. English Edit",
         "z_old: 'gamma = 90°'\nz_new: 'gamma = 120°'\n\n(or 'small a -> large a',\n'ortho -> tetragonal')",
         C_LIGHT_PURPLE, C_PURPLE)

    _box(ax, 0.225, 0.40, 0.175, 0.40,
         "2. MiniLM + MLP",
         "Activation Reconstructor\n(all-MiniLM-L6-v2\n+ Residual MLP)\n\nTrained via MSE (no RL)",
         C_LIGHT_ORANGE, C_ORANGE)

    _box(ax, 0.440, 0.40, 0.165, 0.40,
         "3. Steering Diff",
         "Δ = AR(z_new)\n  − AR(z_old)\n\nΔ in R^1024\nCancels slot offset!",
         C_LIGHT_GREEN, C_TEAL)

    _box(ax, 0.645, 0.40, 0.165, 0.40,
         "4. Live 200M L11",
         "CrystaLLM-200M\nLayer 11 (75% depth)\n\nh_11 <- h_11 + α · Δ\nat target token slot",
         C_LIGHT_BLUE, C_BLUE)

    _box(ax, 0.850, 0.40, 0.150, 0.40,
         "5. Steered CIF",
         "Layers L12 - L15\n-> LayerNorm\n-> lm_head\n\nSteered angle / length",
         C_LIGHT_BLUE, C_BLUE)

    _arrow(ax, 0.195, 0.60, 0.217, 0.60, "z")
    _arrow(ax, 0.410, 0.60, 0.432, 0.60, "ĥ₁₁")
    _arrow(ax, 0.615, 0.60, 0.637, 0.60, "+αΔ")
    _arrow(ax, 0.820, 0.60, 0.842, 0.60, "h'")

    banner_left = patches.FancyBboxPatch(
        (0.00, 0.04), 0.45, 0.25,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=1.4, zorder=2,
    )
    ax.add_patch(banner_left)
    ax.text(0.225, 0.23, "Why NLA-AR? (SAE Feature Hunting -> Plain English)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#222222")
    ax.text(0.225, 0.12,
            "Instead of searching 4,096 SAE features manually,\n"
            "edit a short English sentence to steer live 200M predictions.",
            ha="center", va="center", fontsize=8.8, color="#333333", linespacing=1.4)

    banner_right = patches.FancyBboxPatch(
        (0.49, 0.04), 0.51, 0.25,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="#EEF6F2", edgecolor=C_TEAL, linewidth=1.6, zorder=2,
    )
    ax.add_patch(banner_right)
    ax.text(0.745, 0.23, "Measured Live 200M Fidelity (400 SAE-Matched Test Crystals)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_TEAL)
    ax.text(
        0.745, 0.12,
        f"Within-Pos Loss Recovered = {live['within_pos_loss_recovered_all']*100:.1f}%   |   "
        f"Top-1 Match = {live['ar_top1_agree_all']*100:.1f}% (PosMean {live['pos_mean_top1_agree_all']*100:.1f}%)\n"
        f"Within-Pos R² = {rec['mean_within_pos_r2']*100:.1f}%   |   "
        f"2,400 Train / 400 Test CIFs (0 formula overlap)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A1A1A", linespacing=1.45,
    )

    ax.text(0.50, 0.92, "Natural Language Activation Reconstructor (NLA-AR) on CrystaLLM-200M (Layer 11)",
            ha="center", va="center", fontsize=14.0, fontweight="bold", color="#111111")

    out = FIGURES_DIR / "slide_fig9_nla_architecture_200m.png"
    fig.savefig(out)
    plt.close(fig)


def plot_slide_fig10_fidelity(m2: dict):
    """Slide Fig 10: Live 200M NLL Splice Fidelity + Per-Slot Accuracy vs Baselines (mirrors fig6)."""
    live = m2["live_splice_fidelity"]
    rec = m2["reconstruction"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [0.95, 1.15], "wspace": 0.30})

    # Panel (a): Live NLL comparison
    labels = ["Clean\n200M", "NLA-AR\n(Finetuned)", "NLA-AR\n(Frozen)", "TF-IDF\n(No LM)", "Shuffled\nControl", "Pos-Mean\nAblation"]
    vals = [
        live["ar_finetuned_in_template"]["clean_nll_all"],
        live["ar_finetuned_in_template"]["ar_nll_all"],
        live["ar_frozen_in_template"]["ar_nll_all"],
        live["tfidf_ridge_in_template"]["ar_nll_all"],
        live["shuffled_ar_in_template"]["ar_nll_all"],
        live["ar_finetuned_in_template"]["pos_mean_nll_all"],
    ]
    cols = [C_BLUE, C_TEAL, "#53A882", C_ORANGE, C_GRAY, C_RED]
    bars = ax1.bar(labels, vals, color=cols, width=0.56, zorder=3)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, max(vals) * 1.24)
    ax1.set_ylabel("Live Next-Token NLL (lower = better)")
    ax1.set_title("(a) Live Layer-11 Splice NLL (400 Unseen Crystals)", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    kpi = (
        f"Within-Pos Loss Rec.:  {live['ar_finetuned_in_template']['within_pos_loss_recovered_all']*100:.1f}%\n"
        f"Top-1 Agreement:       {live['ar_finetuned_in_template']['ar_top1_agree_all']*100:.1f}%\n"
        f"Within-Pos R²:         {rec['ar_finetuned_in_template']['mean_within_pos_r2']*100:.1f}% (TF-IDF {rec['tfidf_ridge_in_template']['mean_within_pos_r2']*100:.1f}%)\n"
        f"Shuffled Floor R²:     {rec['shuffled_ar_in_template']['mean_within_pos_r2']*100:+.1f}%"
    )
    ax1.text(0.03, 0.94, kpi, transform=ax1.transAxes, va="top", ha="left",
             fontsize=8.8, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#EEF6F2", edgecolor=C_TEAL, lw=1.4))

    # Panel (b): Top-1 Agreement across the 5 decision slots
    pos_keys = ["pos_sg", "pos_cell_a", "pos_cell_b", "pos_beta", "pos_gamma"]
    pos_lbls = ["Space Group", "Cell a (1st)", "Cell b (1st)", "Angle β", "Angle γ"]
    y = np.arange(len(pos_keys))
    h = 0.26

    ar_t1 = [live["ar_finetuned_in_template"]["per_position"][p]["ar_top1_agree"] * 100.0 for p in pos_keys]
    tf_t1 = [live["tfidf_ridge_in_template"]["per_position"][p]["ar_top1_agree"] * 100.0 for p in pos_keys]
    pm_t1 = [live["ar_finetuned_in_template"]["per_position"][p]["pos_mean_top1_agree"] * 100.0 for p in pos_keys]

    ax2.barh(y + h, ar_t1, height=h, color=C_TEAL, label="NLA-AR (MiniLM + MLP)", zorder=3)
    ax2.barh(y, tf_t1, height=h, color=C_ORANGE, label="TF-IDF Ridge (No LM)", zorder=3)
    ax2.barh(y - h, pm_t1, height=h, color="#C8D0D8", label="Position-Mean Baseline", zorder=3)

    for yi, a_v, t_v in zip(y, ar_t1, tf_t1):
        ax2.text(a_v + 1.2, yi + h, f"{a_v:.0f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_TEAL)
        ax2.text(t_v + 1.2, yi, f"{t_v:.0f}%", va="center", ha="left", fontsize=8.3, color="#A84A00")

    ax2.set_yticks(y)
    ax2.set_yticklabels(pos_lbls, fontsize=9.8)
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Live 200M Top-1 Agreement with Clean Model (%)")
    ax2.set_title("(b) Live Accuracy by Decision Slot (Zero CIF Input to AR)", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.6)

    fig.suptitle("CrystaLLM-200M NLA-AR: Live Reconstruction Fidelity vs. Baselines & Controls", fontsize=14.0, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "slide_fig10_nla_fidelity_and_baselines.png"
    fig.savefig(out)
    plt.close(fig)


def plot_slide_fig11_steering_vs_sae(m3: dict):
    """Slide Fig 11: Crisp 1x4 causal steering showdown vs 200M SAE (mirrors fig8)."""
    sae = m3["sae_200m_reference"]
    t1 = m3["test1_gamma_120"]
    t2 = m3["test2_lattice_a"]
    t3 = m3["test3_b_eq_a_copying"]
    t4 = m3["test4_beta_oblique"]

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(17.4, 5.0), gridspec_kw={"wspace": 0.32})

    # (a) Angle gamma 90 -> 120 (equal/smaller norm than SAE!)
    l1 = ["Clean\n(90°)", "NLA-AR\n(α=1)", "Unseen\nPara", "SAE\n(F1304)", "Rand."]
    v1 = [
        0.0,
        _pick(t1["ft_in_template_minimal"]["sweep"], 1.0)["on_90_mean_p120_pct"],
        _pick(t1["ft_unseen_paraphrase"]["sweep"], 3.0)["on_90_mean_p120_pct"],
        sae["test1_gamma_120"]["steer_on_90_feature_p120_pct"],
        t1["random_norm_matched_alpha3"]["on_90_mean_p120_pct"],
    ]
    c1 = ["#B8C9DC", C_BLUE, C_PURPLE, C_ORANGE, C_GRAY]
    b1 = ax1.bar(l1, v1, color=c1, width=0.58, zorder=3)
    for b, v in zip(b1, v1):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Live P(γ = 120°)  (%)")
    ax1.set_title("(a) Angle γ: 90° → 120°\n(n = 25; ‖Δ‖=85 vs SAE 125)", fontsize=10.8, pad=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.tick_params(axis="x", labelsize=8.6)

    # (b) Lattice a +/- continuous shift
    l2 = ["NLA-AR\n(α=1)", "Unseen\nPara", "SAE\n(F2592)", "Rand."]
    p2 = [
        _pick(t2["ft_in_template_minimal"]["sweep"], 1.0)["mean_shift_plus_A"],
        _pick(t2["ft_sameslot_paraphrase"]["sweep"], 1.5)["mean_shift_plus_A"],
        sae["test2_lattice_a"]["mean_shift_plus_A"],
        t2["random_norm_matched_alpha1.5"]["mean_shift_A"],
    ]
    m2_v = [
        _pick(t2["ft_in_template_minimal"]["sweep"], 1.0)["mean_shift_minus_A"],
        _pick(t2["ft_sameslot_paraphrase"]["sweep"], 1.5)["mean_shift_minus_A"],
        sae["test2_lattice_a"]["mean_shift_minus_A"],
        -t2["random_norm_matched_alpha1.5"]["mean_shift_A"],
    ]
    x2 = np.arange(len(l2))
    w2 = 0.35
    bp = ax2.bar(x2 - w2 / 2, p2, w2, color=C_TEAL, label="+Steer", zorder=3)
    bm = ax2.bar(x2 + w2 / 2, m2_v, w2, color=C_ORANGE, label="-Steer", zorder=3)
    ax2.axhline(0, color="#222222", lw=1.0)
    for b in bp:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:+.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEAL)
    for b in bm:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v - 0.08, f"{v:+.2f}", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#A84A00")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(l2, fontsize=8.6)
    ax2.set_ylim(-2.2, 3.6)
    ax2.set_ylabel("Mean Generated Shift Δa (Å)")
    ax2.set_title("(b) Lattice Length a\n(n = 30; 30/30 valid CIF floats)", fontsize=10.8, pad=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.2)

    # (c) Symmetry b = a copying
    l3 = ["Clean\n(b ≠ a)", "NLA-AR\n(α=2)", "Unseen\nPara", "SAE\n(F1234)", "Rand."]
    v3 = [
        0.9,
        _pick(t3["ft_in_template_full"]["sweep"], 2.0)["mean_p_copy_a_pct"],
        _pick(t3["ft_sameslot_paraphrase"]["sweep"], 2.0)["mean_p_copy_a_pct"],
        sae["test3_b_eq_a_copying"]["steer_feature_p_copy_a_pct"],
        t3["random_norm_matched_alpha2"]["mean_p_copy_a_pct"],
    ]
    c3 = ["#B8C9DC", C_BLUE, C_PURPLE, C_ORANGE, C_GRAY]
    b3 = ax3.bar(l3, v3, color=c3, width=0.58, zorder=3)
    for b, v in zip(b3, v3):
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("P(b copies a's 1st digit)  (%)")
    ax3.set_title("(c) Symmetry b = a\n(n = 30 Ortho/Mono crystals)", fontsize=10.8, pad=9)
    ax3.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax3.tick_params(axis="x", labelsize=8.6)

    # (d) Bonus: Monoclinic beta 90 -> oblique
    l4 = ["Clean\n(90°)", "NLA-AR\n(α=1)", "Para\n(α=1)", "Unseen\n(α=3)", "Rand."]
    v4 = [
        0.0,
        _pick(t4["ft_in_template_minimal"]["sweep"], 1.0)["on_90_mean_p_oblique_pct"],
        _pick(t4["ft_sameslot_paraphrase"]["sweep"], 1.0)["on_90_mean_p_oblique_pct"],
        _pick(t4["ft_unseen_paraphrase"]["sweep"], 3.0)["on_90_mean_p_oblique_pct"],
        t4["random_norm_matched_alpha3"]["on_90_mean_p_oblique_pct"],
    ]
    c4 = ["#B8C9DC", C_TEAL, C_PURPLE, "#9A77CF", C_GRAY]
    b4 = ax4.bar(l4, v4, color=c4, width=0.58, zorder=3)
    for b, v in zip(b4, v4):
        ax4.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax4.set_ylim(0, 118)
    ax4.set_ylabel("Live P(β oblique >100°)  (%)")
    ax4.set_title("(d) Bonus: Monoclinic β\n(n = 25; reverse 100% too)", fontsize=10.8, pad=9)
    ax4.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax4.tick_params(axis="x", labelsize=8.6)

    fig.suptitle("Live Causal Steering in CrystaLLM-200M (Layer 11): Plain-English NLA-AR vs. 200M TopK SAE", fontsize=14.0, fontweight="bold", y=1.04)
    out = FIGURES_DIR / "slide_fig11_nla_vs_sae_causal_steering.png"
    fig.savefig(out)
    plt.close(fig)


def plot_slide_fig12_convergence(m3: dict):
    """Slide Fig 12: Independent Convergence with 4,096 SAE Features + Bidirectional Dose-Response."""
    al = m3["sae_alignment"]
    t1 = m3["test1_gamma_120"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.4), gridspec_kw={"wspace": 0.36})

    # Panel (a): Horizontal bar chart of cosine similarity + exact rank out of 4,096!
    rows = [
        ("Angle γ = 120°  ↔  SAE F1304",
         abs(al["gamma_120"]["ft_in_template_minimal"]["expected_sae_cosine"]),
         al["gamma_120"]["ft_in_template_minimal"]["expected_sae_rank_of_4096"],
         abs(al["gamma_120"]["ft_sameslot_paraphrase"]["expected_sae_cosine"]),
         al["gamma_120"]["ft_sameslot_paraphrase"]["expected_sae_rank_of_4096"]),
        ("Monoclinic β > 90°  ↔  SAE F2143",
         abs(al["beta_oblique"]["ft_in_template_full"]["expected_sae_cosine"]),
         al["beta_oblique"]["ft_in_template_full"]["expected_sae_rank_of_4096"],
         abs(al["beta_oblique"]["ft_sameslot_paraphrase"]["expected_sae_cosine"]),
         al["beta_oblique"]["ft_sameslot_paraphrase"]["expected_sae_rank_of_4096"]),
        ("Symmetry b = a  ↔  SAE F1234",
         abs(al["b_eq_a_copying"]["ft_in_template_full"]["expected_sae_cosine"]),
         al["b_eq_a_copying"]["ft_in_template_full"]["expected_sae_rank_of_4096"],
         abs(al["b_eq_a_copying"]["ft_sameslot_paraphrase"]["expected_sae_cosine"]),
         al["b_eq_a_copying"]["ft_sameslot_paraphrase"]["expected_sae_rank_of_4096"]),
        ("Lattice Length a  ↔  SAE F2592",
         abs(al["lattice_a"]["ft_in_template_minimal"]["expected_sae_cosine"]),
         al["lattice_a"]["ft_in_template_minimal"]["expected_sae_rank_of_4096"],
         abs(al["lattice_a"]["ft_sameslot_paraphrase"]["expected_sae_cosine"]),
         al["lattice_a"]["ft_sameslot_paraphrase"]["expected_sae_rank_of_4096"]),
    ][::-1]

    y = np.arange(len(rows))
    h = 0.34
    v_in = [r[1] for r in rows]
    r_in = [r[2] for r in rows]
    v_pa = [r[3] for r in rows]
    r_pa = [r[4] for r in rows]

    ax1.barh(y + h / 2, v_in, height=h, color=C_BLUE, label="In-Template Text Diff Δ_AR", zorder=3)
    ax1.barh(y - h / 2, v_pa, height=h, color=C_PURPLE, label="Unseen-Vocabulary Paraphrase Δ_AR", zorder=3)

    for yi, vi, ri, vp, rp in zip(y, v_in, r_in, v_pa, r_pa):
        ax1.text(vi + 0.012, yi + h / 2, f"|cos| = {vi:.2f}   (Rank #{ri} / 4,096)", va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_BLUE)
        ax1.text(vp + 0.012, yi - h / 2, f"|cos| = {vp:.2f}   (Rank #{rp} / 4,096)", va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_PURPLE)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=9.6)
    ax1.set_xlim(0, 1.05)
    ax1.set_ylim(-0.6, 3.95)
    ax1.set_xlabel("Cosine Similarity in R¹⁰²⁴ Between Δ_AR and Unsupervised SAE Decoder")
    ax1.set_title("(a) Convergence: English NLA-AR ↔ Unsupervised SAE", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.4)

    # Panel (b): Bidirectional Dose-Response on Gamma (90->120 AND 120->90!)
    sw_min = t1["ft_in_template_minimal"]["sweep"]
    sw_pa = t1["ft_sameslot_paraphrase"]["sweep"]
    sw_sh = t1["shuffled_control"]["sweep"]
    xs = [r["alpha"] for r in sw_min]

    ax2.plot(xs, [r["on_90_mean_p120_pct"] for r in sw_min], color=C_BLUE, marker="o", lw=2.5, label="90° → 120°  (+αΔ, Text Edit)")
    ax2.plot(xs, [r["on_120_mean_p120_pct"] for r in sw_min], color=C_TEAL, marker="s", lw=2.5, linestyle="--", label="120° → 90°  (−αΔ, Text Edit)")
    ax2.plot(xs, [r["on_90_mean_p120_pct"] for r in sw_pa], color=C_PURPLE, marker="^", lw=2.1, linestyle=":", label="90° → 120°  (+αΔ, Unseen Para)")
    ax2.plot(xs, [r["on_120_mean_p120_pct"] for r in sw_pa], color=C_ORANGE, marker="D", lw=2.1, linestyle=":", label="120° → 90°  (−αΔ, Unseen Para)")
    ax2.plot(xs, [r["on_90_mean_p120_pct"] for r in sw_sh], color=C_RED, marker="x", lw=1.8, linestyle="-.", label="Shuffled Control (Null)")

    ax2.set_xlabel("Steering Multiplier α  (h₁₁ ← h₁₁ ± α · Δ_AR)")
    ax2.set_ylabel("Live 200M Probability P(γ = 120°)  (%)")
    ax2.set_ylim(-5, 110)
    ax2.set_title("(b) Bidirectional Dose-Response: Angle γ = 90° ↔ 120° (n = 25)", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.3)

    fig.suptitle("Two Independent Methods (Unsupervised SAE & English NLA-AR) Discover the Same 200M Concept Axes", fontsize=13.8, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "slide_fig12_nla_sae_convergence.png"
    fig.savefig(out)
    plt.close(fig)


def plot_slide_fig13_av_and_roundtrip(m5: dict):
    """Slide Fig 13: Mini-AV Factual Thought-Reading Accuracy + Full NLA Round-Trip Bottleneck."""
    real = m5["factual_audit_real"]
    pm = m5["factual_audit_posmean_control"]
    rnd = m5["factual_audit_random_control"]
    rt = m5["live_roundtrip_fidelity_real"]
    rt_rnd = m5["live_roundtrip_fidelity_random"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.3), gridspec_kw={"width_ratios": [1.22, 0.92], "wspace": 0.30})

    # Panel (a): Factual Accuracy from ONLY h_11 (zero CIF tokens!) vs PosMean & Random Controls
    metrics = [
        ("Slot Identity",         real["slot_acc"] * 100,                      pm["slot_acc"] * 100,                      rnd["slot_acc"] * 100),
        ("Crystal System (7-cls)",real["crystal_system_acc_post_sg"] * 100,    pm["crystal_system_acc_post_sg"] * 100,    rnd["crystal_system_acc_post_sg"] * 100),
        ("Exact Space Group",     real["exact_space_group_acc_post_sg"] * 100, pm["exact_space_group_acc_post_sg"] * 100, rnd["exact_space_group_acc_post_sg"] * 100),
        ("Symmetry b = a Rule",   real["b_eq_a_rule_acc_at_pos_b"] * 100,      pm["b_eq_a_rule_acc_at_pos_b"] * 100,      rnd["b_eq_a_rule_acc_at_pos_b"] * 100),
        ("Angle γ = 120° (F1)",   real["gamma_120_at_pos_gamma"]["f1"] * 100,  0.0,                                       0.0),
        ("Angle β Oblique (F1)",  real["beta_oblique_at_pos_beta"]["f1"] * 100,0.0,                                       0.0),
        ("Oxide / Halide (avg F1)", 0.5 * (real["oxide_chem_family"]["f1"] + real["halide_chem_family"]["f1"]) * 100, 0.0, 0.0),
    ][::-1]

    y = np.arange(len(metrics))
    h = 0.27
    v_r = [m[1] for m in metrics]
    v_p = [m[2] for m in metrics]
    v_n = [m[3] for m in metrics]

    ax1.barh(y + h, v_r, height=h, color=C_BLUE, label="Mini-AV Reading Real h₁₁ (Zero CIF)", zorder=3)
    ax1.barh(y, v_p, height=h, color="#B8C9DC", label="Position-Mean Baseline", zorder=3)
    ax1.barh(y - h, v_n, height=h, color=C_GRAY, label="Random Vector Control", zorder=3)
    for yi, vr in zip(y, v_r):
        ax1.text(vr + 1.3, yi + h, f"{vr:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_BLUE)

    ax1.set_yticks(y)
    ax1.set_yticklabels([m[0] for m in metrics], fontsize=9.4)
    ax1.set_xlim(0, 118)
    ax1.set_ylim(-0.6, 7.25)
    ax1.set_xlabel("Factual Accuracy / F1 on 400 Unseen Crystals (%)")
    ax1.set_title("(a) What Mini-AV Reads From Layer 11 Alone (400 Unseen CIFs)", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    # Panel (b): Full Anthropic NLA Round-Trip (h11 -> AV -> ~25 English words -> AR -> Live 200M)
    lbls = ["Clean\n200M", "Full NLA Loop\n(h₁₁→Text→ĥ₁₁)", "Pos-Mean\nAblation", "Random→AV\n→AR→200M"]
    nlls = [rt["clean_nll_all"], rt["ar_nll_all"], rt["pos_mean_nll_all"], rt_rnd["ar_nll_all"]]
    cols = [C_BLUE, C_TEAL, C_ORANGE, C_RED]
    bars = ax2.bar(lbls, nlls, color=cols, width=0.55, zorder=3)
    for b, v in zip(bars, nlls):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=9.4, fontweight="bold")
    ax2.set_ylim(0, max(nlls) * 1.24)
    ax2.set_ylabel("Live 200M Next-Token NLL (lower = better)")
    ax2.set_title("(b) Full Text-Bottleneck Loop (h₁₁ → English → ĥ₁₁)", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.tick_params(axis="x", labelsize=8.8)

    la = real["lattice_a_at_pos_cell_a"]
    kpi = (
        f"Full NLA Loss Rec.:  {rt['within_pos_loss_recovered_all']*100:.1f}%\n"
        f"Live Top-1 Match:    {rt['ar_top1_agree_all']*100:.1f}% (PosMean {rt['pos_mean_top1_agree_all']*100:.1f}%)\n"
        f"Round-Trip R²:       {m5['roundtrip_reconstruction_real']['mean_within_pos_r2']*100:.1f}% (cos {m5['roundtrip_reconstruction_real']['cosine_global']:.2f})\n"
        f"Parsed `a` from text: r = +{la['pearson_r']:.2f}, MAE = {la['mae_A']:.2f} Å"
    )
    ax2.text(0.03, 0.95, kpi, transform=ax2.transAxes, va="top", ha="left",
             fontsize=8.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#EEF6F2", edgecolor=C_TEAL, lw=1.4))

    fig.suptitle("Full Natural Language Autoencoder (AV + AR) on CrystaLLM-200M (Layer 11)", fontsize=14.0, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "slide_fig13_full_nla_av_and_roundtrip.png"
    fig.savefig(out)
    plt.close(fig)


def plot_slide_fig14_corrupted_and_steered(m6: dict):
    """Slide Fig 14: Corrupted-Run Thought Reading (Symbol vs Numbers + Fake SG) & Steered Thought-Flip."""
    d1 = m6["probe_d1_steered_thought_flip"]
    pb = {r["label"]: r for r in m6["probe_b_symbol_vs_numeric_swap"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.3), gridspec_kw={"wspace": 0.30})

    # Panel (a): Corrupted Chemistry Swap — Symbols Win 99% over Numeric Table (Live 200M & AV Thought!)
    swap_labels = [
        "SrTiO3\nClean",
        "SrTiO3 Sym\n+ CsPbI3 Num",
        "CsPbI3 Sym\n+ SrTiO3 Num",
        "CsPbI3\nClean",
    ]
    keys = ["SrTiO3 Clean", "SrTiO3 Symbols + CsPbI3 Numbers", "CsPbI3 Symbols + SrTiO3 Numbers", "CsPbI3 Clean"]
    v_200m = [float(pb[k]["model_200m_pred_a"]) for k in keys]
    v_av = [float(pb[k]["av_parsed"]["a_val"]) for k in keys]

    x = np.arange(len(keys))
    w = 0.34
    b1 = ax1.bar(x - w / 2, v_200m, w, color=C_BLUE, label="Live 200M Predicted `a` (Å)", zorder=3)
    b2 = ax1.bar(x + w / 2, v_av, w, color=C_PURPLE, label="Mini-AV Thought `a` (from h₁₁)", zorder=3)
    for b in b1:
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_BLUE)
    for b in b2:
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_PURPLE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(swap_labels, fontsize=9.0)
    ax1.set_ylim(0, 8.8)
    ax1.set_ylabel("Lattice Constant `a` (Å)")
    ax1.set_title("(a) Corrupted Run: Symbols vs. Numeric Table (200M Ignores Numbers!)", fontsize=11.0, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.5)

    note = "Fake SG Corrupted Run:\nNaCl + Fake Pm-3m → AV reads 'Fm-3m'\nKBr + Fake Pm-3m → AV reads 'Fm-3m'"
    ax1.text(0.03, 0.77, note, transform=ax1.transAxes, va="top", ha="left", fontsize=7.9, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF3E6", edgecolor=C_ORANGE, lw=1.2))

    # Panel (b): Live Intervention Self-Consistency — Does Mini-AV Notice Steering in h11?
    cats = ["Angle γ = 120°\n(on 90° CIFs)", "Monoclinic β\n(on 90° CIFs)", "Symmetry b = a\n(on b ≠ a CIFs)"]
    clean_p = [d1["gamma_120_n25"]["clean_pct"], d1["beta_oblique_n25"]["clean_pct"], d1["b_eq_a_n30"]["clean_pct"]]
    sae_p = [d1["gamma_120_n25"]["sae_f1304_pct"], d1["beta_oblique_n25"]["sae_f2143_pct"], d1["b_eq_a_n30"]["sae_f1234_pct"]]
    ar_p = [d1["gamma_120_n25"]["nla_delta_ar_pct"], d1["beta_oblique_n25"]["nla_delta_ar_pct"], d1["b_eq_a_n30"]["nla_delta_ar_pct"]]

    x2 = np.arange(len(cats))
    w2 = 0.25
    ax2.bar(x2 - w2, clean_p, w2, color="#B8C9DC", label="Clean h₁₁", zorder=3)
    b_s = ax2.bar(x2, sae_p, w2, color=C_ORANGE, label="After +SAE Feature", zorder=3)
    b_a = ax2.bar(x2 + w2, ar_p, w2, color=C_TEAL, label="After +NLA Δ_AR", zorder=3)

    for i in range(len(cats)):
        ax2.text(x2[i] - w2, clean_p[i] + 2.0, f"{clean_p[i]:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#555555")
        ax2.text(x2[i], sae_p[i] + 2.0, f"{sae_p[i]:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#A84A00")
        ax2.text(x2[i] + w2, ar_p[i] + 2.0, f"{ar_p[i]:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_TEAL)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=9.4)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Mini-AV Verbalizes Target Concept (%)")
    ax2.set_title("(b) Self-Consistency: Mini-AV Detects Live Steering in h₁₁", fontsize=11.0, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.5)

    fig.suptitle("Reading CrystaLLM-200M's Mind with Mini-AV: Corrupted Runs & Live Interventions", fontsize=14.0, fontweight="bold", y=1.02)
    out = FIGURES_DIR / "slide_fig14_av_corrupted_runs_and_steered.png"
    fig.savefig(out)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    m2 = json.loads((RESULTS_DIR / "step2_ar_metrics.json").read_text())
    m3 = json.loads((RESULTS_DIR / "step3_causal_steering.json").read_text())
    plot_slide_fig9_architecture(m2)
    plot_slide_fig10_fidelity(m2)
    plot_slide_fig11_steering_vs_sae(m3)
    plot_slide_fig12_convergence(m3)

    m5_path = RESULTS_DIR / "step5_av_metrics.json"
    m6_path = RESULTS_DIR / "step6_av_corrupted_and_sae.json"
    if m5_path.exists():
        plot_slide_fig13_av_and_roundtrip(json.loads(m5_path.read_text()))
    if m6_path.exists():
        plot_slide_fig14_corrupted_and_steered(json.loads(m6_path.read_text()))
    print("Saved slide-ready figures (slide_fig9..slide_fig14) in:", FIGURES_DIR)


if __name__ == "__main__":
    main()
