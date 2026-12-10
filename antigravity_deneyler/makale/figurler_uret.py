"""Generate 5 publication-grade (300-DPI PDF + PNG) figures directly from
makale/veriler/makale_verileri.npz and makale_ozet.json.
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
VERI_DIR = os.path.join(HERE, "veriler")
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(VERI_DIR, "makale_ozet.json")) as f:
    OZET = json.load(f)
NPZ = np.load(os.path.join(VERI_DIR, "makale_verileri.npz"))

# Okabe-Ito colorblind-safe palette & clean publication styling
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GOLD = "#E69F00"
GRAY = "#7F7F7F"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


# ==============================================================================
# FIGURE 1: Overview, Scale-Induced Hybrid Inversion & Relative Depth Profile
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

# (a) 42-pair conflict behavior across 25M and 200M (+ decimal swap)
ax = axes[0]
cats = ["saf_a", "hib_ba", "hib_ab", "saf_b", "diger"]
cat_labels = ["Pure a\n(a.a)", "Hybrid b.a\n(int b, dec a)", "Hybrid a.b\n(int a, dec b)", "Pure b\n(b.b)", "Other"]
d25 = OZET["small"]["cross_ozet"]["BaTiO3"]["dav"]
d25s = OZET["small"]["cross_ozet"]["BaTiO3_swap"]["dav"]
d200 = OZET["large"]["cross_ozet"]["BaTiO3"]["dav"]
d200s = OZET["large"]["cross_ozet"]["BaTiO3_swap"]["dav"]
x = np.arange(len(cats))
w = 0.20
ax.bar(x - 1.5 * w, [d25[k] for k in cats], width=w, color=BLUE, label="25M (orig)")
ax.bar(x - 0.5 * w, [d25s[k] for k in cats], width=w, color=SKY, hatch="//", edgecolor=BLUE, label="25M (swap)")
ax.bar(x + 0.5 * w, [d200[k] for k in cats], width=w, color=ORANGE, label="200M (orig)")
ax.bar(x + 1.5 * w, [d200s[k] for k in cats], width=w, color=GOLD, hatch="//", edgecolor=ORANGE, label="200M (swap)")
ax.set_xticks(x, cat_labels, fontsize=8)
ax.set_ylim(0, 0.72)
ax.set_ylabel("Fraction of 42 Pairs")
ax.set_title("(a) Hybrid Direction Inversion with Scale")
ax.legend(fontsize=7.3, ncol=2, loc="upper right")
ax.grid(axis="y", alpha=0.25)

# (b) Relative-depth source competition profile
ax = axes[1]
p25 = NPZ["small_katman_profil"] / NPZ["small_katman_profil"].sum()
p200 = NPZ["large_katman_profil"] / NPZ["large_katman_profil"].sum()
ax.plot(np.linspace(0, 1, len(p25)), p25, "o-", color=BLUE, lw=2, ms=5, label="25M (8L, peak L5/7 = 0.71)")
ax.plot(np.linspace(0, 1, len(p200)), p200, "s-", color=ORANGE, lw=2, ms=4.5, label="200M (16L, peak L12/15 = 0.80)")
ax.set_xlabel("Relative Layer Depth $\\ell / (L - 1)$")
ax.set_ylabel("Share of Total Source Activity $S_{\\mathrm{total}}$")
ax.set_title("(b) Scale-Invariant Depth Localization")
ax.legend(fontsize=7.8)
ax.grid(alpha=0.25)

# (c) Final-Block Conditional Override (25M L7 vs 200M L15)
ax = axes[2]
xb = np.arange(3)
b25 = OZET["small"]["blok_override"]
b200 = OZET["large"]["blok_override"]
ax.plot(xb, b25["c_int==B"], "o-", color=BLUE, lw=2.2, ms=6, label="25M L7 (c_int=B, n=23): b -> a")
ax.plot(xb, b25["c_int==A"], "o--", color=BLUE, alpha=0.55, lw=1.6, ms=5, label="25M L7 (c_int=A, n=18)")
ax.plot(xb, b200["c_int==A"], "s-", color=ORANGE, lw=2.2, ms=6, label="200M L15 (c_int=A, n=42): a -> b")
ax.axhline(0, color="k", lw=0.9, ls=":")
ax.set_xticks(xb, ["Pre-Final Block", "Post-Final Attn", "Post-Final MLP"])
ax.set_ylabel("Mean $\\mathrm{logit}('1') - \\mathrm{logit}('2')$")
ax.set_title("(c) Final-MLP Override Inversion")
ax.legend(fontsize=7.5, loc="lower left")
ax.grid(alpha=0.25)

plt.tight_layout()
save_fig(fig, "fig1_overview_and_scaling")

# ==============================================================================
# FIGURE 2: SDCA Zero-Ablation Blind Spot (25M & 200M) + Asymmetric Ablation
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

for ax, key, title, ann_heads in [
    (axes[0], "small", "(a) 25M (64 Heads): Zero-Ablation Blind Spot", [(5, 0), (5, 1), (5, 7), (5, 6), (5, 4), (4, 3)]),
    (axes[1], "large", "(b) 200M (256 Heads): Zero-Ablation Blind Spot", [(12, 6), (11, 10), (10, 1), (12, 8), (13, 13), (12, 7), (9, 6)]),
]:
    d_all = NPZ[f"{key}_d_out_all"]
    d_za = NPZ[f"{key}_d_za_all"]
    S_tot = np.abs(d_all).sum(axis=-1)
    CI = 1.0 - np.abs(d_za) / (S_tot + 1e-6)
    xs = np.abs(d_za).flatten()
    ys = S_tot.flatten()
    lim = max(xs.max(), ys.max()) * 1.08
    ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.55, label="No cancellation")
    sc = ax.scatter(xs, ys, c=CI.flatten(), cmap="viridis", vmin=0, vmax=1, s=38, edgecolor="k", lw=0.5, alpha=0.9)
    plt.colorbar(sc, ax=ax, fraction=0.046, label="Cancellation Index (CI)")
    for l, h in ann_heads:
        xv, yv = abs(d_za[l, h]), S_tot[l, h]
        dx, dy = (4, 3)
        if key == "small" and (l, h) == (5, 1):
            dx, dy = (-16, 5)
        elif key == "small" and (l, h) == (5, 7):
            dx, dy = (-20, -10)
        elif key == "large" and (l, h) == (12, 7):
            dx, dy = (4, -9)
        ax.annotate(f"{l}.{h}", (xv, yv), fontsize=8, fontweight="bold", xytext=(dx, dy), textcoords="offset points")
    ax.set_xlabel("$|\\Delta_{\\mathrm{ZA}}|$ (Whole-Head Zero-Ablation)")
    ax.set_ylabel("$S_{\\mathrm{total}} = \\sum_g |\\Delta_g|$ (SDCA)")
    ax.set_title(title)
    ax.grid(alpha=0.25)

# (c) Asymmetric Source-Field Ablation with 95% Bootstrap CIs
ax = axes[2]
conds = ["Base", "ZA", "-cell_a", "-cell_b"]
clabs = ["Baseline", "Whole ZA", "$-\\mathrm{cell\\_a}$", "$-\\mathrm{cell\\_b}$"]
a25 = OZET["small"]["asim_bto"]
a200 = OZET["large"]["asim_bto"]
x = np.arange(len(conds))
w = 0.36

m25 = [a25[c]["mean"] for c in conds]
e25 = [[a25[c]["mean"] - a25[c]["ci_lo"] for c in conds], [a25[c]["ci_hi"] - a25[c]["mean"] for c in conds]]
m200 = [a200[c]["mean"] for c in conds]
e200 = [[a200[c]["mean"] - a200[c]["ci_lo"] for c in conds], [a200[c]["ci_hi"] - a200[c]["mean"] for c in conds]]

ax.bar(x - w / 2, m25, yerr=e25, width=w, color=BLUE, edgecolor="k", lw=0.6, capsize=3, label="25M {5.1, 5.7} (n=23)")
ax.bar(x + w / 2, m200, yerr=e200, width=w, color=ORANGE, edgecolor="k", lw=0.6, capsize=3, label="200M {12.6, 10.1} (n=42)")
ax.axhline(0, color="k", lw=0.9, ls="--")
ax.set_xticks(x, clabs)
ax.set_ylabel("Mean $\\mathrm{logit}('1') - \\mathrm{logit}('2')$ (95% CI)")
ax.set_title("(c) Asymmetric Source-Field Ablation")
ax.legend(fontsize=7.8, loc="upper left")
ax.grid(axis="y", alpha=0.25)
# Significance markers above -cell_a / -cell_b
ax.text(2, min(m25[2] - e25[0][2], m200[2] - e200[0][2]) - 1.1, "$p < 10^{-6}$", ha="center", fontsize=8, fontweight="bold", color="#900C3F")
ax.text(3, max(m25[3] + e25[1][3], m200[3] + e200[1][3]) + 0.6, "$p < 10^{-6}$", ha="center", fontsize=8, fontweight="bold", color="#005A32")
ax.set_ylim(-15.2, 13.5)

plt.tight_layout()
save_fig(fig, "fig2_sdca_blindspot_and_asymmetric")

# ==============================================================================
# FIGURE 3: SDCA-Path Heatmap, MLP15 Mediation, and Neuron Sparsity
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), gridspec_kw={"width_ratios": [1.35, 0.95, 0.9]})

# (a) 25M SDCA-Path heatmap
ax = axes[0]
pm = NPZ["small_path_mat"]
vmax = max(np.abs(pm).max(), 0.3)
im = ax.imshow(pm, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
ax.axvline(OZET["small"]["n_pos_n"] - 0.5, color="k", lw=1.6, ls="--")
k_labs = [s.replace("←", "$\\leftarrow$") for s in OZET["small"]["top_kaynak_labels"]]
n_labs = OZET["small"]["top_neuron_labels"]
ax.set_yticks(range(len(k_labs)), k_labs, fontsize=8)
ax.set_xticks(range(len(n_labs)), n_labs, rotation=45, ha="right", fontsize=7.8)
for ri in range(pm.shape[0]):
    for ci_n in range(pm.shape[1]):
        v = pm[ri, ci_n]
        if abs(v) > 0.25:
            ax.text(ci_n, ri, f"{v:+.2f}", ha="center", va="center", fontsize=6.8,
                    color="white" if abs(v) > vmax * 0.55 else "black")
plt.colorbar(im, ax=ax, fraction=0.04, label="Path Effect")
ax.set_title("(a) 25M SDCA-Path: (Head $\\leftarrow$ Field) $\\rightarrow$ MLP7")

# (b) 200M MLP15 Mediation Share
ax = axes[1]
yr = np.arange(len(OZET["large"]["top_kaynak_labels"]))
vo = NPZ["large_med_out"]
vm = NPZ["large_med_mlp"]
l_labs = [s.replace("←", "$\\leftarrow$") for s in OZET["large"]["top_kaynak_labels"]]
ax.barh(yr - 0.18, vo, height=0.35, color=ORANGE, label="$\\Delta_{\\mathrm{out}}$ (Total)")
ax.barh(yr + 0.18, vm, height=0.35, color=GOLD, edgecolor="k", lw=0.4, label="$\\Delta_{\\mathrm{MLP15}}$ (Mediated)")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yr, l_labs, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Causal Effect $[\\mathrm{logit}('1') - \\mathrm{logit}('2')]$")
ax.set_title("(b) 200M MLP15 Mediation Share (52–71%)")
ax.legend(fontsize=7.5)
ax.grid(axis="x", alpha=0.25)

# (c) Top-k Final-MLP Neuron Sparsity
ax = axes[2]
ks = OZET["small"]["ks"]
xk = np.arange(len(ks))
ax.plot(xk, OZET["small"]["k_flips"], "o-", color=BLUE, lw=2, ms=5, label="25M MLP7 (2048 neurons)")
ax.plot(xk, OZET["large"]["k_flips"], "s-", color=ORANGE, lw=2, ms=5, label="200M MLP15 (4096 neurons)")
ax.set_xticks(xk, [str(k) for k in ks])
ax.set_xlabel("Zeroed Top-$k$ '1'-Writer Neurons")
ax.set_ylabel("Pairs Predicting '2' (%)")
ax.set_ylim(20, 105)
ax.set_title("(c) Sparse Final-MLP Neuron Ablation")
ax.legend(fontsize=7.8, loc="lower right")
ax.grid(alpha=0.25)

plt.tight_layout()
save_fig(fig, "fig3_sdca_path_and_neurons")

# ==============================================================================
# FIGURE 4: Baseline Benchmark & Cross-Family Universality (25M & 200M)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.1, 1.0]})

# (a) 5-Baseline benchmark comparison (Spearman rho with ToW & Top-8 Sab Recall)
ax = axes[0]
b_keys = ["Raw Attention (a+b)", "Kobayashi Value-Norm (a+b)", "Head DLA (|DLA|)", "Zero-Ablation (|Δ_ZA|)", "Mean-Ablation (|Δ_MA|)"]
b_short = ["Raw Attn", "Kobayashi\nVal-Norm", "Head DLA", "Whole\nZero-Abl.", "Whole\nMean-Abl."]
xb = np.arange(len(b_keys))
w = 0.20
r25_tow = [OZET["small"]["bench"][k]["rho_ToW"] for k in b_keys]
r200_tow = [OZET["large"]["bench"][k]["rho_ToW"] for k in b_keys]
rec25 = [OZET["small"]["bench"][k]["top8_Sab"] for k in b_keys]
rec200 = [OZET["large"]["bench"][k]["top8_Sab"] for k in b_keys]

ax.bar(xb - 1.5 * w, r25_tow, width=w, color=BLUE, label="25M $\\rho(\\mathrm{ToW})$")
ax.bar(xb - 0.5 * w, r200_tow, width=w, color=ORANGE, label="200M $\\rho(\\mathrm{ToW})$")
ax.bar(xb + 0.5 * w, rec25, width=w, color=SKY, hatch="//", edgecolor=BLUE, label="25M Top-8 $S_{ab}$ Rec.")
ax.bar(xb + 1.5 * w, rec200, width=w, color=GOLD, hatch="//", edgecolor=ORANGE, label="200M Top-8 $S_{ab}$ Rec.")
ax.set_xticks(xb, b_short, fontsize=8.2)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score (vs. SDCA Ground Truth)")
ax.set_title("(a) Attribution Baselines Miss Tug-of-War Heads")
ax.legend(fontsize=7.3, ncol=2, loc="upper right")
ax.grid(axis="y", alpha=0.25)

# (b) Cross-family & Swap Asymmetric Swings (-cell_a vs -cell_b)
ax = axes[1]
fams = ["BaTiO3", "BaTiO3_swap", "NaCl", "Si"]
flabs = ["BaTiO$_3$\n(Pm-3m)", "BaTiO$_3$-swap\n(Pm-3m)", "NaCl\n(Fm-3m)", "Si\n(Fd-3m)"]
xf = np.arange(len(fams))
w2 = 0.19
s25_a = [OZET["small"]["cross_ozet"][f]["asim"]["-cell_a"]["mean"] for f in fams]
s25_b = [OZET["small"]["cross_ozet"][f]["asim"]["-cell_b"]["mean"] for f in fams]
s200_a = [OZET["large"]["cross_ozet"][f]["asim"]["-cell_a"]["mean"] for f in fams]
s200_b = [OZET["large"]["cross_ozet"][f]["asim"]["-cell_b"]["mean"] for f in fams]

ax.bar(xf - 1.5 * w2, s25_a, width=w2, color=BLUE, alpha=0.55, hatch="..", edgecolor=BLUE, label="25M $-\\mathrm{cell\\_a}$")
ax.bar(xf - 0.5 * w2, s25_b, width=w2, color=BLUE, label="25M $-\\mathrm{cell\\_b}$")
ax.bar(xf + 0.5 * w2, s200_a, width=w2, color=ORANGE, alpha=0.55, hatch="..", edgecolor=ORANGE, label="200M $-\\mathrm{cell\\_a}$")
ax.bar(xf + 1.5 * w2, s200_b, width=w2, color=ORANGE, label="200M $-\\mathrm{cell\\_b}$")
ax.axhline(0, color="k", lw=0.9, ls="--")
ax.set_xticks(xf, flabs, fontsize=8.3)
ax.set_ylabel("Mean $\\mathrm{logit}(a\\text{-dec}) - \\mathrm{logit}(b\\text{-dec})$")
ax.set_title("(b) Cross-Family & Swap Asymmetric Swings")
ax.legend(fontsize=7.3, ncol=2, loc="lower left")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
save_fig(fig, "fig4_universality_and_baselines")

# ==============================================================================
# FIGURE 5: Latent Phase Transition, Probing, and 8-Perovskite LOO Steering
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

# (a) Latent phase transition
ax = axes[0]
ax.plot(NPZ["small_lamler"], NPZ["small_p8_curve"], "o-", color=BLUE, lw=2, ms=3.5, label="25M ($\\lambda_c \\approx 0.50$, max $|dP/d\\lambda|=16.2$)")
ax.plot(NPZ["large_lamler"], NPZ["large_p8_curve"], "s-", color=ORANGE, lw=2, ms=3.5, label="200M ($\\lambda_c \\approx 0.58$, max $|dP/d\\lambda|=20.0$)")
ax.set_xlabel("Interpolation $\\lambda$ ($0=\\mathrm{Pm\\text{-}3m}$, $1=\\mathrm{P4mm}$)")
ax.set_ylabel("$P('8'\\text{ copying mode})$")
ax.set_title("(a) Binary Symmetry Phase Transition")
ax.legend(fontsize=7.6)
ax.grid(alpha=0.25)

# (b) 45-Perovskite Linear Probing R^2
ax = axes[1]
r25_a, r25_r = OZET["small"]["r2_a"], OZET["small"]["r2_r"]
r200_a, r200_r = OZET["large"]["r2_a"], OZET["large"]["r2_r"]
ax.plot(np.linspace(0, 1, len(r25_a)), r25_a, "o-", color=BLUE, lw=2, label="25M $a_{\\mathrm{pred}}$ (max $R^2=0.981$)")
ax.plot(np.linspace(0, 1, len(r200_a)), r200_a, "s-", color=ORANGE, lw=2, label="200M $a_{\\mathrm{pred}}$ (max $R^2=0.971$)")
ax.plot(np.linspace(0, 1, len(r25_r)), r25_r, "o--", color=BLUE, alpha=0.45, lw=1.4, label="25M cation radius $r_{\\mathrm{avg}}$")
ax.plot(np.linspace(0, 1, len(r200_r)), r200_r, "s--", color=ORANGE, alpha=0.45, lw=1.4, label="200M cation radius $r_{\\mathrm{avg}}$")
ax.set_xlabel("Relative Layer Depth $\\ell / (L - 1)$")
ax.set_ylabel("5-Fold CV $R^2$")
ax.set_ylim(0.75, 1.01)
ax.set_title("(b) 45-Perovskite Linear Probing")
ax.legend(fontsize=7.3, loc="lower right")
ax.grid(alpha=0.25)

# (c) 8-Perovskite LOO Causal Linear Steering (200M L12 trajectories for 4 representative + mean rho)
ax = axes[2]
sig = NPZ["large_sigmalar"]
reps = [("BaTiO3", BLUE, "o-"), ("SrTiO3", GREEN, "s-"), ("CaTiO3", ORANGE, "^-"), ("BaZrO3", PURPLE, "d-")]
for fn, col, fmt in reps:
    vals = NPZ[f"large_loo_vals_{fn}"]
    rvals = NPZ[f"large_loo_rvals_{fn}"]
    base_v = OZET["large"]["loo_sonuc"][fn]["base"]
    ax.plot(sig, vals - base_v, fmt, color=col, lw=1.8, ms=4, label=f"{fn} ($\\rho={OZET['large']['loo_sonuc'][fn]['rho']:.3f}$)")
    ax.plot(sig, rvals - base_v, ":", color=col, alpha=0.45, lw=1.2)
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xlabel("Steering Strength ($\\alpha / \\sigma$)")
ax.set_ylabel("$\\Delta a_{\\mathrm{steered}} = a(\\alpha) - a(0)$ (Å)")
ax.set_title("(c) LOO Causal Steering (200M L12, $\\bar{\\rho}=0.993$)")
ax.legend(fontsize=7.3, loc="upper left")
ax.grid(alpha=0.25)

plt.tight_layout()
save_fig(fig, "fig5_phase_transition_and_steering")
