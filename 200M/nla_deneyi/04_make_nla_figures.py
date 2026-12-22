"""Step 4: Generate 3 slide-ready figures for the CrystaLLM-200M NLA-AR experiment.

Reads:
  - results/step2_ar_metrics.json
  - results/step3_causal_steering.json

Produces (matching the visual palette of `200M/plot_sae_200m_figures.py`):
  - figures/fig1_nla_ar_reconstruction_and_paraphrase.png
  - figures/fig2_nla_text_steering_vs_sae.png
  - figures/fig3_nla_dose_response_and_sae_alignment.png
"""

from __future__ import annotations

import json
from pathlib import Path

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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.22,
})


def plot_fig1(m2: dict):
    """Panel (a): Within-Position R^2 (In-Template vs Unseen Paraphrase); Panel (b): Live 200M Splice."""
    rec = m2["reconstruction"]
    live = m2["live_splice_fidelity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    # --- Panel (a): Strict Within-Position R^2 (%) ---
    models = [
        ("AR-Finetuned\n(MiniLM + MLP)", "ar_finetuned"),
        ("AR-Frozen\n(MiniLM + MLP)", "ar_frozen"),
        ("TF-IDF Ridge\n(No LM)", "tfidf_ridge"),
        ("Shuffled AR\n(Null Control)", "shuffled_ar"),
    ]
    x = np.arange(len(models))
    w = 0.34
    in_vals = [rec[f"{k}_in_template"]["mean_within_pos_r2"] * 100.0 for _, k in models]
    pa_vals = [rec[f"{k}_unseen_paraphrase"]["mean_within_pos_r2"] * 100.0 for _, k in models]

    b1 = ax1.bar(x - w / 2, in_vals, width=w, color=C_BLUE, label="In-Template Captions", zorder=3)
    b2 = ax1.bar(x + w / 2, pa_vals, width=w, color=C_ORANGE, label="Strictly Unseen Paraphrases", zorder=3)
    ax1.axhline(0.0, color="#333333", lw=1.0, zorder=2)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 1.8 if v >= 0 else -2.2
            ax1.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:.1f}%", ha="center", va=va, fontsize=9.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in models])
    ax1.set_ylabel("Strict Within-Position Test R² (%)")
    ax1.set_title("(a) Layer-11 Reconstruction Beyond Position Mean (n = 400)")
    lo = min(-15.0, min(in_vals + pa_vals) - 12.0)
    hi = max(85.0, max(in_vals + pa_vals) + 15.0)
    ax1.set_ylim(lo, hi)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(frameon=False, loc="upper right")

    # --- Panel (b): Live CrystaLLM-200M Layer-11 Splice (Top-1 Agreement per Position) ---
    pos_keys = ["pos_sg", "pos_cell_a", "pos_cell_b", "pos_beta", "pos_gamma"]
    pos_labels = ["Space\nGroup", "Cell a\n(1st digit)", "Cell b\n(1st digit)", "Angle β\n(1st digit)", "Angle γ\n(1st digit)"]
    x2 = np.arange(len(pos_keys))
    w2 = 0.25

    t1_ft_in = [live["ar_finetuned_in_template"]["per_position"][p]["ar_top1_agree"] * 100.0 for p in pos_keys]
    t1_ft_pa = [live["ar_finetuned_unseen_paraphrase"]["per_position"][p]["ar_top1_agree"] * 100.0 for p in pos_keys]
    t1_mean = [live["ar_finetuned_in_template"]["per_position"][p]["pos_mean_top1_agree"] * 100.0 for p in pos_keys]

    ax2.bar(x2 - w2, t1_ft_in, width=w2, color=C_TEAL, label="AR-Finetuned (In-Template)", zorder=3)
    ax2.bar(x2, t1_ft_pa, width=w2, color=C_PURPLE, label="AR-Finetuned (Unseen Paraphrase)", zorder=3)
    ax2.bar(x2 + w2, t1_mean, width=w2, color=C_GRAY, label="Position-Mean Ablation", zorder=3)

    for i in range(len(pos_keys)):
        ax2.text(x2[i] - w2, t1_ft_in[i] + 1.5, f"{t1_ft_in[i]:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEAL)
        ax2.text(x2[i], t1_ft_pa[i] + 1.5, f"{t1_ft_pa[i]:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_PURPLE)
        ax2.text(x2[i] + w2, t1_mean[i] + 1.5, f"{t1_mean[i]:.0f}%", ha="center", va="bottom", fontsize=8.0, color="#555555")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(pos_labels)
    ax2.set_ylabel("Live 200M Top-1 Agreement w/ Clean (%)")
    ax2.set_title("(b) Live Layer-11 Splice Fidelity Across 5 Decision Slots")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(frameon=False, loc="upper left", fontsize=9.0)

    fig.suptitle("CrystaLLM-200M (Layer 11) Natural Language Activation Reconstructor (NLA-AR)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_nla_ar_reconstruction_and_paraphrase.png")
    plt.close(fig)


def plot_fig2(m3: dict):
    """4-panel head-to-head causal steering: NLA-AR Text Edits vs 200M TopK SAE vs Controls."""
    sae = m3["sae_200m_reference"]
    t1 = m3["test1_gamma_120"]
    t2 = m3["test2_lattice_a"]
    t3 = m3["test3_b_eq_a_copying"]
    t4 = m3["test4_beta_oblique"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Helper to pick alpha=3.0 (index 3 in [0,1,2,3,4]) for t1, alpha=1.5 (index 2 in [0.5,1,1.5,2]) for t2, etc.
    def _pick(sweep, alpha_val):
        for row in sweep:
            if abs(row["alpha"] - alpha_val) < 1e-6:
                return row
        return sweep[-1]

    # --- Panel (a): Gamma 90 -> 120 deg (norm-fair: alpha=1 for in-template [||d||~85 < SAE 125], alpha=3 for para [||d||~76-97]) ---
    g_labels = ["Clean\n(90°)", "NLA-AR\nText (α=1)", "NLA-AR\nMin (α=1)", "Same-Slot\nPara (α=3)", "Full Unseen\nPara (α=3)", "200M SAE\n(F1304)", "Random\nControl", "Shuffled\nAR"]
    g_vals = [
        _pick(t1["ft_in_template_full"]["sweep"], 0.0)["on_90_mean_p120_pct"],
        _pick(t1["ft_in_template_full"]["sweep"], 1.0)["on_90_mean_p120_pct"],
        _pick(t1["ft_in_template_minimal"]["sweep"], 1.0)["on_90_mean_p120_pct"],
        _pick(t1["ft_sameslot_paraphrase"]["sweep"], 3.0)["on_90_mean_p120_pct"],
        _pick(t1["ft_unseen_paraphrase"]["sweep"], 3.0)["on_90_mean_p120_pct"],
        sae["test1_gamma_120"]["steer_on_90_feature_p120_pct"],
        t1["random_norm_matched_alpha3"]["on_90_mean_p120_pct"],
        _pick(t1["shuffled_control"]["sweep"], 3.0)["on_90_mean_p120_pct"],
    ]
    g_cols = [C_GRAY, C_BLUE, C_TEAL, C_PURPLE, "#9A77CF", C_ORANGE, "#B5B5B5", C_RED]
    bars = ax1.bar(range(len(g_labels)), g_vals, color=g_cols, width=0.62, zorder=3)
    for b, v in zip(bars, g_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(range(len(g_labels)))
    ax1.set_xticklabels(g_labels, fontsize=8.8)
    ax1.set_ylabel("Mean P(γ = 120°) (%)")
    ax1.set_ylim(0, 115)
    ax1.set_title("(a) Test 1: Angle γ = 90° → 120° via Text Edit (n = 25)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    # --- Panel (b): Lattice Constant `a` +/- shift (norm-fair: ||d|| ~ 64-79 vs SAE 77.5) ---
    a_labels = ["NLA-AR\nText (α=1)", "NLA-AR\nMin (α=1)", "Same-Slot\nPara (α=1.5)", "Full Unseen\n(α=1.5)", "200M SAE\n(F2592)", "Random\nControl", "Shuffled\nAR"]
    a_plus = [
        _pick(t2["ft_in_template_full"]["sweep"], 1.0)["mean_shift_plus_A"],
        _pick(t2["ft_in_template_minimal"]["sweep"], 1.0)["mean_shift_plus_A"],
        _pick(t2["ft_sameslot_paraphrase"]["sweep"], 1.5)["mean_shift_plus_A"],
        _pick(t2["ft_unseen_paraphrase"]["sweep"], 1.5)["mean_shift_plus_A"],
        sae["test2_lattice_a"]["mean_shift_plus_A"],
        t2["random_norm_matched_alpha1.5"]["mean_shift_A"],
        _pick(t2["shuffled_control"]["sweep"], 1.5)["mean_shift_plus_A"],
    ]
    a_minus = [
        _pick(t2["ft_in_template_full"]["sweep"], 1.0)["mean_shift_minus_A"],
        _pick(t2["ft_in_template_minimal"]["sweep"], 1.0)["mean_shift_minus_A"],
        _pick(t2["ft_sameslot_paraphrase"]["sweep"], 1.5)["mean_shift_minus_A"],
        _pick(t2["ft_unseen_paraphrase"]["sweep"], 1.5)["mean_shift_minus_A"],
        sae["test2_lattice_a"]["mean_shift_minus_A"],
        -t2["random_norm_matched_alpha1.5"]["mean_shift_A"],
        _pick(t2["shuffled_control"]["sweep"], 1.5)["mean_shift_minus_A"],
    ]
    xa = np.arange(len(a_labels))
    w = 0.34
    bp = ax2.bar(xa - w / 2, a_plus, width=w, color=C_BLUE, label="+Steer ('large a')", zorder=3)
    bm = ax2.bar(xa + w / 2, a_minus, width=w, color=C_ORANGE, label="-Steer ('small a')", zorder=3)
    ax2.axhline(0.0, color="#333333", lw=1.0, zorder=2)
    for b in bp:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.06 if v >= 0 else -0.14), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.3, fontweight="bold", color=C_BLUE)
    for b in bm:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.06 if v >= 0 else -0.08), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.3, fontweight="bold", color=C_ORANGE)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(a_labels, fontsize=8.8)
    ax2.set_ylabel("Mean Generated Shift Δa (Å)")
    ax2.set_ylim(min(-1.8, min(a_minus) - 0.5), max(1.8, max(a_plus) + 0.5))
    ax2.set_title("(b) Test 2: Continuous Lattice Length `a` Shift (n = 30)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(frameon=False, loc="upper right", fontsize=9.0)

    # --- Panel (c): Symmetry b = a Copying ---
    b_labels = ["Clean\n(b ≠ a)", "NLA-AR\nText (α=1)", "NLA-AR\nText (α=2)", "Same-Slot\nPara (α=2)", "Full Unseen\n(α=2)", "200M SAE\n(F1234)", "Random\nControl", "Shuffled\nAR"]
    b_vals = [
        _pick(t3["ft_in_template_full"]["sweep"], 0.0)["mean_p_copy_a_pct"],
        _pick(t3["ft_in_template_full"]["sweep"], 1.0)["mean_p_copy_a_pct"],
        _pick(t3["ft_in_template_full"]["sweep"], 2.0)["mean_p_copy_a_pct"],
        _pick(t3["ft_sameslot_paraphrase"]["sweep"], 2.0)["mean_p_copy_a_pct"],
        _pick(t3["ft_unseen_paraphrase"]["sweep"], 2.0)["mean_p_copy_a_pct"],
        sae["test3_b_eq_a_copying"]["steer_feature_p_copy_a_pct"],
        t3["random_norm_matched_alpha2"]["mean_p_copy_a_pct"],
        _pick(t3["shuffled_control"]["sweep"], 2.0)["mean_p_copy_a_pct"],
    ]
    b_cols = [C_GRAY, C_BLUE, "#153D73", C_TEAL, C_PURPLE, C_ORANGE, "#B5B5B5", C_RED]
    bars3 = ax3.bar(range(len(b_labels)), b_vals, color=b_cols, width=0.62, zorder=3)
    for b, v in zip(bars3, b_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax3.set_xticks(range(len(b_labels)))
    ax3.set_xticklabels(b_labels, fontsize=8.8)
    ax3.set_ylabel("Mean P(Copy `a` into `b`) (%)")
    ax3.set_ylim(0, max(75, max(b_vals) + 15))
    ax3.set_title("(c) Test 3: Inducing `b = a` Symmetry Copying (n = 30)")
    ax3.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    # --- Panel (d): Bonus Test 4 — Monoclinic Beta Oblique (Bidirectional) ---
    bt_labels = ["Clean\nBaseline", "NLA-AR\nText Edit", "Same-Slot\nPara", "Full\nUnseen", "Random\nControl", "Shuffled\nAR"]
    bt_90_to_ob = [
        _pick(t4["ft_in_template_full"]["sweep"], 0.0)["on_90_mean_p_oblique_pct"],
        _pick(t4["ft_in_template_full"]["sweep"], 3.0)["on_90_mean_p_oblique_pct"],
        _pick(t4["ft_sameslot_paraphrase"]["sweep"], 3.0)["on_90_mean_p_oblique_pct"],
        _pick(t4["ft_unseen_paraphrase"]["sweep"], 3.0)["on_90_mean_p_oblique_pct"],
        t4["random_norm_matched_alpha3"]["on_90_mean_p_oblique_pct"],
        _pick(t4["shuffled_control"]["sweep"], 3.0)["on_90_mean_p_oblique_pct"],
    ]
    bt_ob_to_90 = [
        _pick(t4["ft_in_template_full"]["sweep"], 0.0)["on_mono_mean_p90_pct"],
        _pick(t4["ft_in_template_full"]["sweep"], 3.0)["on_mono_mean_p90_pct"],
        _pick(t4["ft_sameslot_paraphrase"]["sweep"], 3.0)["on_mono_mean_p90_pct"],
        _pick(t4["ft_unseen_paraphrase"]["sweep"], 3.0)["on_mono_mean_p90_pct"],
        t4["random_norm_matched_alpha3"]["on_mono_mean_p90_pct"],
        _pick(t4["shuffled_control"]["sweep"], 3.0)["on_mono_mean_p90_pct"],
    ]
    xb = np.arange(len(bt_labels))
    b4a = ax4.bar(xb - w / 2, bt_90_to_ob, width=w, color=C_BLUE, label="90° → Oblique (>100°)", zorder=3)
    b4b = ax4.bar(xb + w / 2, bt_ob_to_90, width=w, color=C_TEAL, label="Monoclinic → 90°", zorder=3)
    for bars_g in (b4a, b4b):
        for b in bars_g:
            v = b.get_height()
            ax4.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax4.set_xticks(xb)
    ax4.set_xticklabels(bt_labels, fontsize=8.8)
    ax4.set_ylabel("Target Angle Probability (%)")
    ax4.set_ylim(0, 115)
    ax4.set_title("(d) Bonus Test 4: Bidirectional Monoclinic β Steering (n = 25)")
    ax4.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax4.legend(frameon=False, loc="upper right", fontsize=8.8)

    fig.suptitle("Live Text-Edit Causal Steering (Δ = AR(z_new) − AR(z_old)) vs. 200M TopK SAE on Identical Test Crystals", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_nla_text_steering_vs_sae.png")
    plt.close(fig)


def plot_fig3(m3: dict):
    """Panel (a): Gamma 90<->120 Dose-Response Curve; Panel (b): Geometric Alignment with 4,096 SAE Features."""
    t1 = m3["test1_gamma_120"]
    al = m3["sae_alignment"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.0))

    # --- Panel (a): Dose-Response for Gamma 90->120 ---
    for key, label, col, ls, mk in [
        ("ft_in_template_full", "AR-Finetuned (In-Template)", C_BLUE, "-", "o"),
        ("ft_in_template_minimal", "AR-Finetuned (Minimal Clause)", C_TEAL, "-", "s"),
        ("ft_sameslot_paraphrase", "AR-Finetuned (Same-Slot Para)", C_PURPLE, "--", "^"),
        ("frozen_sameslot_paraphrase", "AR-Frozen (Same-Slot Para)", C_ORANGE, ":", "D"),
        ("shuffled_control", "Shuffled AR (Null Control)", C_RED, "-.", "x"),
    ]:
        sw = t1[key]["sweep"]
        xs = [r["alpha"] for r in sw]
        ys = [r["on_90_mean_p120_pct"] for r in sw]
        ax1.plot(xs, ys, label=label, color=col, linestyle=ls, marker=mk, lw=2.2, markersize=6.5)

    ax1.set_xlabel("Steering Multiplier α  (h₁₁ ← h₁₁ + α · [AR(z_new) − AR(z_old)])")
    ax1.set_ylabel("Mean P(γ = 120°) on 90° Crystals (%)")
    ax1.set_ylim(-4, 108)
    ax1.set_title("(a) Dose-Response Curve: Angle γ = 90° → 120° (n = 25)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="center right", fontsize=8.8)

    # --- Panel (b): Cosine similarity of pure text-edit Delta_AR with target 200M SAE features ---
    tasks = [
        ("γ = 120°\n(SAE F1304)", "gamma_120"),
        ("Lattice a\n(SAE F2592)", "lattice_a"),
        ("Symmetry b=a\n(SAE F1234)", "b_eq_a_copying"),
        ("Monoclinic β\n(SAE F2143)", "beta_oblique"),
    ]
    x = np.arange(len(tasks))
    w = 0.28
    c_full = [abs(al[k]["ft_in_template_full"]["expected_sae_cosine"]) for _, k in tasks]
    c_para = [abs(al[k]["ft_sameslot_paraphrase"]["expected_sae_cosine"]) for _, k in tasks]
    c_top1 = [al[k]["ft_in_template_full"]["top10_sae_features"][0]["abs_cosine"] for _, k in tasks]
    ranks_full = [al[k]["ft_in_template_full"]["expected_sae_rank_of_4096"] for _, k in tasks]
    ranks_para = [al[k]["ft_sameslot_paraphrase"]["expected_sae_rank_of_4096"] for _, k in tasks]

    b1 = ax2.bar(x - w, c_full, width=w, color=C_BLUE, label="|cos| w/ Target SAE Feature (In-Template)", zorder=3)
    b2 = ax2.bar(x, c_para, width=w, color=C_PURPLE, label="|cos| w/ Target SAE Feature (Same-Slot Para)", zorder=3)
    b3 = ax2.bar(x + w, c_top1, width=w, color=C_ORANGE, alpha=0.85, label="Max |cos| Across All 4,096 SAE Features", zorder=3)

    for i in range(len(tasks)):
        ax2.text(x[i] - w, c_full[i] + 0.015, f"{c_full[i]:.2f}\n(#{ranks_full[i]})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
        ax2.text(x[i], c_para[i] + 0.015, f"{c_para[i]:.2f}\n(#{ranks_para[i]})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PURPLE)
        top_fid = al[tasks[i][1]]["ft_in_template_full"]["top10_sae_features"][0]["feature_id"]
        ax2.text(x[i] + w, c_top1[i] + 0.015, f"{c_top1[i]:.2f}\n(F{top_fid})", ha="center", va="bottom", fontsize=7.6, color="#9A4200")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _ in tasks])
    ax2.set_ylabel("Absolute Cosine Similarity in R¹⁰²⁴")
    ax2.set_ylim(0, max(0.86, max(c_top1 + c_para) + 0.25))
    ax2.set_title("(b) Alignment: English Text-Edit Δ_AR vs. 4,096 Unsupervised SAE Features")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_nla_dose_response_and_sae_alignment.png")
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    m2 = json.loads((RESULTS_DIR / "step2_ar_metrics.json").read_text())
    m3 = json.loads((RESULTS_DIR / "step3_causal_steering.json").read_text())
    plot_fig1(m2)
    plot_fig2(m3)
    plot_fig3(m3)
    print("Generated all 3 NLA-AR figures in:", FIGURES_DIR)


if __name__ == "__main__":
    main()
