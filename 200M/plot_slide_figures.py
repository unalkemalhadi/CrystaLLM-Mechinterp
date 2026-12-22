"""
Generate simple, slide-ready comparison charts for CrystaLLM-25M (8L) vs. CrystaLLM-200M (16L).

Purpose:
    Reads the saved JSON outputs from Experiments 1-3 (`results_exp1_ablation.json`,
    `results_exp2_patching.json`, `results_exp3_lens.json`) and produces four clean,
    uncluttered, high-DPI presentation figures comparing layer roles across model scale:
      - fig1_ablation_25m_vs_200m.png
      - fig2_layer_jobs_25m_vs_200m.png
      - fig3_decimals_and_alignment_25m_vs_200m.png
      - fig4_role_map_summary.png

Usage:
    python plot_slide_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

DIR_200M = Path(__file__).resolve().parent

EXP1_JSON = DIR_200M / "results_exp1_ablation.json"
EXP2_JSON = DIR_200M / "results_exp2_patching.json"
EXP3_JSON = DIR_200M / "results_exp3_lens.json"

# Clean, slide-friendly color palette
C_25M = "#D95F02"     # Warm orange for 25M (8L)
C_200M = "#1F5AA6"    # Deep blue for 200M (16L)
C_RED = "#C93B3B"     # Collapse / critical drop
C_GREEN = "#2A8C5F"   # Secondary curve
C_PURPLE = "#7A49A5"  # Tertiary curve
C_GRAY = "#666666"
BG_COLOR = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": BG_COLOR,
    "axes.facecolor": BG_COLOR,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.22,
})


def plot_fig1_ablation(exp1: dict):
    """Figure 1: Layer-bypass valid rate (25M vs 200M) and physical drift across depth."""
    fig = plt.figure(figsize=(13.8, 5.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1, 1], wspace=0.26, hspace=0.52)

    # Top-left: 25M Valid Rate
    ax_v25 = fig.add_subplot(gs[0, 0])
    l25 = exp1["small"]["layers"]
    x25 = [f"L{r['layer']}" for r in l25]
    v25 = [r["valid_rate_pct"] for r in l25]
    col25 = [C_RED if v < 50 else C_25M for v in v25]
    bars25 = ax_v25.bar(x25, v25, color=col25, width=0.56, zorder=3)
    for b, v in zip(bars25, v25):
        ax_v25.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.0f}%", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color=(C_RED if v < 50 else "#222222"))
    ax_v25.set_title("CrystaLLM-25M (8L): L0 (0%) & L7 (5%) Both Collapse", loc="left", pad=8, fontsize=12)
    ax_v25.set_ylabel("Valid CIF (%)")
    ax_v25.set_ylim(0, 126)
    ax_v25.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    # Bottom-left: 200M Valid Rate
    ax_v200 = fig.add_subplot(gs[1, 0])
    l200 = exp1["large"]["layers"]
    x200 = [f"L{r['layer']}" for r in l200]
    v200 = [r["valid_rate_pct"] for r in l200]
    col200 = [C_RED if v < 50 else C_200M for v in v200]
    bars200 = ax_v200.bar(x200, v200, color=col200, width=0.66, zorder=3)
    for idx_b, (b, v) in enumerate(zip(bars200, v200)):
        if idx_b in {0, 1, 14, 15}:
            ax_v200.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.0f}%", ha="center", va="bottom",
                         fontsize=9.2, fontweight="bold", color=(C_RED if v < 50 else "#222222"))
    ax_v200.set_title("200M (16L): Only L0 Collapses (0%), L15 Survives (95%)", loc="left", pad=8, fontsize=11.2)
    ax_v200.set_ylabel("Valid CIF (%)")
    ax_v200.set_xlabel("Bypassed Layer   (Note: skipping L14+L15 together drops valid rate to 40%)", fontsize=10)
    ax_v200.set_ylim(0, 126)
    ax_v200.tick_params(axis="x", labelsize=9)
    ax_v200.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    # Right: Physical drift across normalized depth (surviving layers)
    ax_d = fig.add_subplot(gs[:, 1])
    d25_x = [r["rel_depth"] * 100 for r in l25 if r["valid_rate_pct"] >= 50]
    d25_y = [r["mean_drift_A"] for r in l25 if r["valid_rate_pct"] >= 50]
    d200_x = [r["rel_depth"] * 100 for r in l200 if r["valid_rate_pct"] >= 50]
    d200_y = [r["mean_drift_A"] for r in l200 if r["valid_rate_pct"] >= 50]

    ax_d.plot(d25_x, d25_y, "-o", color=C_25M, lw=2.6, ms=7, label="25M (L1-L6, mean 0.19 Å)")
    ax_d.plot(d200_x, d200_y, "-s", color=C_200M, lw=2.6, ms=6.5, label="200M (L1-L15, mean 0.04 Å)")
    ax_d.fill_between(d25_x, d25_y, alpha=0.10, color=C_25M)
    ax_d.fill_between(d200_x, d200_y, alpha=0.10, color=C_200M)

    ax_d.annotate("L6 peak\n(0.25 Å)", xy=(d25_x[-1], d25_y[-1]), xytext=(d25_x[-1] - 20, d25_y[-1] + 0.025),
                  arrowprops=dict(arrowstyle="->", color=C_25M, lw=1.4), fontsize=9.5, fontweight="bold", color=C_25M)
    ax_d.annotate("L14 peak\n(0.12 Å)", xy=(14 / 15 * 100, l200[14]["mean_drift_A"]),
                  xytext=(78, 0.085),
                  arrowprops=dict(arrowstyle="->", color=C_200M, lw=1.4), fontsize=9.5, fontweight="bold", color=C_200M, ha="center")
    ax_d.text(44, 0.108, "~5x more redundant\nmiddle layers in 200M", fontsize=9.8, fontweight="bold",
              color=C_200M, ha="center", bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF4FB", edgecolor=C_200M, alpha=0.95))

    ax_d.set_title("Physical Drift |a_ablate - a_full| (Surviving Layers)", loc="left", pad=10, fontsize=12)
    ax_d.set_xlabel("Relative Layer Depth (%)   [0% = L0,  100% = Last Layer]")
    ax_d.set_ylabel("Mean Absolute Drift (Å)")
    ax_d.set_xlim(0, 106)
    ax_d.set_ylim(0, 0.31)
    ax_d.grid(True, linestyle="--", alpha=0.35)
    ax_d.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper left", fontsize=10)

    fig.suptitle("Layer-Bypass Ablation (20 Real Crystals): 25M vs. 200M", fontsize=15, fontweight="bold", y=1.01)
    out = DIR_200M / "fig1_ablation_25m_vs_200m.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2_causal_jobs(exp2: dict):
    """Figure 2: Causal activation patching — Symmetry (L0), Copying (L1->L13), Chemistry buildup."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), sharey=False)

    d25 = np.linspace(0, 100, exp2["small"]["n_layer"])
    d200 = np.linspace(0, 100, exp2["large"]["n_layer"])

    # Panel (a): Space-Group Symmetry (Task 4, Attention block)
    ax = axes[0]
    t4_25 = exp2["small"]["tasks"]["task4"]["attn"]
    t4_200 = exp2["large"]["tasks"]["task4"]["attn"]
    ax.axhline(0, color="#CCCCCC", lw=1)
    l_25, = ax.plot(d25, t4_25, "-o", color=C_25M, lw=2.5, ms=6.5, label="CrystaLLM-25M (8 Layers)")
    l_200, = ax.plot(d200, t4_200, "-s", color=C_200M, lw=2.5, ms=5.5, label="CrystaLLM-200M (16 Layers)")
    ax.annotate("BOTH peak at L0\n25M: +99.7%\n200M: +99.3%", xy=(0, 99.5), xytext=(24, 72),
                arrowprops=dict(arrowstyle="->", color="#222222", lw=1.4),
                fontsize=9.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F8F8", edgecolor="#CCCCCC"))
    ax.set_title("(a) Space-Group Symmetry\n(Task 4: Attention Block)", pad=10)
    ax.set_xlabel("Relative Depth (%)")
    ax.set_ylabel("Causal Recovery (%)")
    ax.set_ylim(-35, 114)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): In-Context Copying (Task 5, Attention block)
    ax = axes[1]
    t5_25 = exp2["small"]["tasks"]["task5"]["attn"]
    t5_200 = exp2["large"]["tasks"]["task5"]["attn"]
    ax.axhline(0, color="#CCCCCC", lw=1)
    ax.plot(d25, t5_25, "-o", color=C_25M, lw=2.5, ms=6.5)
    ax.plot(d200, t5_200, "-s", color=C_200M, lw=2.5, ms=5.5)
    ax.annotate("25M: L1 (+47.3%)\n(early, 14% depth)", xy=(d25[1], t5_25[1]), xytext=(26, 48),
                arrowprops=dict(arrowstyle="->", color=C_25M, lw=1.5),
                fontsize=9.6, fontweight="bold", color=C_25M)
    ax.annotate("200M: L13 (+43.8%)\n(late, 87% depth)", xy=(d200[13], t5_200[13]), xytext=(34, 24),
                arrowprops=dict(arrowstyle="->", color=C_200M, lw=1.5),
                fontsize=9.6, fontweight="bold", color=C_200M)
    ax.set_title("(b) In-Context Copying (a -> b)\n(Task 5: Attention Block)", pad=10)
    ax.set_xlabel("Relative Depth (%)")
    ax.set_ylim(-8, 62)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (c): Chemistry Computation (Mean Tasks 1-3: Residual Stream buildup + Pure MLP note)
    ax = axes[2]
    chem_25 = np.mean([exp2["small"]["tasks"][t]["resid"] for t in ["task1", "task2", "task3"]], axis=0)
    chem_200 = np.mean([exp2["large"]["tasks"][t]["resid"] for t in ["task1", "task2", "task3"]], axis=0)
    mlp_dir_25 = np.mean([exp2["small"]["tasks"][t]["pure_direct_mlp"] for t in ["task1", "task2", "task3"]])
    mlp_dir_200 = np.mean([exp2["large"]["tasks"][t]["pure_direct_mlp"] for t in ["task1", "task2", "task3"]])

    ax.axhline(0, color="#CCCCCC", lw=1)
    ax.plot(d25, chem_25, "-o", color=C_25M, lw=2.5, ms=6.5)
    ax.plot(d200, chem_200, "-s", color=C_200M, lw=2.5, ms=5.5)
    ax.text(2, 74,
            f"Final-Token Direct Path:\nPure MLP: {mlp_dir_25:.0f}% (25M) | {mlp_dir_200:.0f}% (200M)\nPure Attn: ~0% in both",
            fontsize=8.3, fontweight="bold", ha="left",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#EEF4FB", edgecolor=C_200M, alpha=0.95))
    ax.set_title("(c) Chemistry Computation\n(Tasks 1-3 Mean: Residual Stream)", pad=10)
    ax.set_xlabel("Relative Depth (%)")
    ax.set_ylim(-15, 112)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.legend(handles=[l_25, l_200], loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=10.5)
    fig.suptitle("Causal Circuit Comparison (Activation Patching at Final Token): 25M vs. 200M", fontsize=14.5, fontweight="bold", y=1.04)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = DIR_200M / "fig2_layer_jobs_25m_vs_200m.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3_decimals(exp3: dict):
    """Figure 3: Digit-by-digit emergence (d0, d1, d2 & Raw '.') in 25M vs. 200M."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), sharey=True)

    configs = [
        (ax1, "small", "CrystaLLM-25M (L0-L7)", "L6", "L7"),
        (ax2, "large", "CrystaLLM-200M (L0-L15)", "L14", "L15"),
    ]

    legend_handles = None
    for ax, size, title, penult_lbl, last_lbl in configs:
        d = exp3[size]["digits_all20"]
        n = exp3[size]["n_layer"]
        xs = np.arange(n)

        ax.axvspan(n - 1.45, n - 0.55, color="#FFF1DC", alpha=0.85, zorder=0)
        h0, = ax.plot(xs, d["tuned_top1_acc_pct"]["d0"], "-o", color=C_200M, lw=2.5, ms=6, label="Integer d0 (Tuned)")
        h1, = ax.plot(xs, d["tuned_top1_acc_pct"]["d1"], "-s", color=C_GREEN, lw=2.4, ms=5.5, label="1st Decimal d1 (Tuned)")
        h2, = ax.plot(xs, d["tuned_top1_acc_pct"]["d2"], "-^", color=C_RED, lw=2.4, ms=6, label="2nd Decimal d2 (Tuned)")
        hd, = ax.plot(xs, d["raw_top1_acc_pct"]["dot"], "--d", color=C_GRAY, lw=2.0, ms=5, label="Raw '.' Dot Alignment")
        legend_handles = [h0, h1, h2, hd]

        raw_dot_pen = d["raw_top1_acc_pct"]["dot"][-2]
        d1_pen = d["tuned_top1_acc_pct"]["d1"][-2]
        d2_pen = d["tuned_top1_acc_pct"]["d2"][-2]

        if size == "small":
            note = f"Before {last_lbl} (at {penult_lbl}):\nRaw '.' = {raw_dot_pen:.0f}% (unaligned)\nd1 = {d1_pen:.0f}%    d2 = {d2_pen:.0f}%"
            ax.text(0.25, 76, note, fontsize=9.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#D95F02", lw=1.4))
        else:
            note = f"Before {last_lbl} (at {penult_lbl}):\nRaw '.' = {raw_dot_pen:.0f}% (aligned early!)\nd1 = {d1_pen:.0f}%    d2 = {d2_pen:.0f}% (still in {last_lbl}!)"
            ax.text(0.35, 78, note, fontsize=9.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor=C_200M, lw=1.4))

        ax.text(n - 1.0, 4, last_lbl, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#9C5700")
        ax.set_title(title, pad=10)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"L{i}" for i in xs], fontsize=9 if n == 16 else 10)
        ax.set_xlabel("Layer")
        ax.set_ylim(0, 114)
        ax.grid(True, linestyle="--", alpha=0.35)

    ax1.set_ylabel("Match with Final Model Output (%)")
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.96),
               ncol=4, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9.8)
    fig.suptitle("When Are Integer, Decimal Dot & Decimal Digits Computed? (20 Real Crystals)", fontsize=14.2, fontweight="bold", y=1.035)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = DIR_200M / "fig3_decimals_and_alignment_25m_vs_200m.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_role_map(exp1: dict, exp2: dict, exp3: dict):
    """Figure 4: Simple master heatmap comparing the 4 functional layer roles in 25M vs. 200M."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.6, 6.2), gridspec_kw={"hspace": 0.58})

    role_labels = [
        "1. Space-Group Symmetry\n(Task 4 Attn Patching)",
        "2. In-Context Copying\n(Task 5 Attn Patching)",
        "3. Chemistry Writing\n(Tasks 1-3 MLP Patching)",
        "4. Fine Decimal Jump\n(d1+d2 Tuned Lens Gain)",
    ]

    def build_matrix(size: str) -> np.ndarray:
        n = exp2[size]["n_layer"]
        # Row 0: Space-group symmetry Attn recovery (clipped >=0, normalized to [0, 100])
        r0 = np.clip(exp2[size]["tasks"]["task4"]["attn"], 0, 100)
        # Row 1: In-context copying Attn recovery (normalized to peak=100 for clean visual contrast, showing real % in cells)
        r1 = np.clip(exp2[size]["tasks"]["task5"]["attn"], 0, 100)
        # Row 2: Mean chemistry MLP recovery (Tasks 1-3)
        r2 = np.clip(np.mean([exp2[size]["tasks"][t]["mlp"] for t in ["task1", "task2", "task3"]], axis=0), 0, 100)
        # Row 3: Incremental d1+d2 accuracy gain at each layer (shows where decimal digits appear!)
        d1 = np.array(exp3[size]["digits_all20"]["tuned_top1_acc_pct"]["d1"])
        d2 = np.array(exp3[size]["digits_all20"]["tuned_top1_acc_pct"]["d2"])
        avg_dec = 0.5 * (d1 + d2)
        gains = np.zeros(n)
        gains[0] = avg_dec[0]
        for i in range(1, n):
            gains[i] = max(0.0, avg_dec[i] - avg_dec[i - 1])
        r3 = gains
        return np.vstack([r0, r1, r2, r3])

    for ax, size, title in [
        (ax1, "small", "CrystaLLM-25M (8 Layers: L0-L7)"),
        (ax2, "large", "CrystaLLM-200M (16 Layers: L0-L15)"),
    ]:
        mat = build_matrix(size)
        n = mat.shape[1]
        # Row-normalize for color intensity so each role's peak layer lights up clearly
        norm_mat = np.zeros_like(mat)
        for row_i in range(mat.shape[0]):
            mx = max(float(mat[row_i].max()), 1.0)
            norm_mat[row_i] = mat[row_i] / mx

        ax.imshow(norm_mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(n))
        ax.set_xticklabels([f"L{i}" for i in range(n)], fontsize=10.5, fontweight="bold")
        ax.set_yticks(np.arange(len(role_labels)))
        ax.set_yticklabels(role_labels, fontsize=10, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=10)

        # Put clean readable numbers ONLY where signal is meaningful (>= 5%), bold on peaks
        for r in range(mat.shape[0]):
            row_max = mat[r].max()
            for c in range(n):
                val = mat[r, c]
                if val >= 5.0:
                    is_dark = norm_mat[r, c] > 0.55
                    txt_color = "white" if is_dark else "#1A1A1A"
                    weight = "bold" if val >= 0.45 * row_max else "normal"
                    ax.text(c, r, f"{val:.0f}%", ha="center", va="center",
                            color=txt_color, fontsize=9.2 if n == 16 else 10, fontweight=weight)

        # Clean cell borders
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(role_labels), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle("Layer-by-Layer Functional Map: What Stays Fixed vs. What Shifts at 200M?", fontsize=14.5, fontweight="bold", y=0.98)
    out = DIR_200M / "fig4_role_map_summary.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    exp1 = json.loads(EXP1_JSON.read_text())
    exp2 = json.loads(EXP2_JSON.read_text())
    exp3 = json.loads(EXP3_JSON.read_text())

    plot_fig1_ablation(exp1)
    plot_fig2_causal_jobs(exp2)
    plot_fig3_decimals(exp3)
    plot_fig4_role_map(exp1, exp2, exp3)


if __name__ == "__main__":
    main()
