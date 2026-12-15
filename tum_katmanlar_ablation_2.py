"""
All-Layer Bypass Ablation Across 20 Real Crystals (CrystaLLM-small).

Purpose:
    Tests single-layer bypass ablation (skipping L0..L7 one at a time) across
    20 naturally occurring crystals spanning 5 families (Rock-salt, Oxide
    Perovskite, Halide Perovskite, B2/Intermetallic, Other FCC) using official
    4-decimal CrystaLLM prompts and deterministic eval mode (dropout=0.0).
    Reports two artifact-free metrics instead of first-digit probability alone:
      1) Valid CIF Float Rate (%) — detects structural/syntax collapse (L0, L7)
      2) Continuous Shift |a_ablate - a_full| (Å) — measures true physical drift
    Saves a clean 2-panel slide figure to `tum_katmanlar_ablation_2.png`.

Usage:
    python tum_katmanlar_ablation_2.py
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pymatgen.core import Composition

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from crystallm import CIFTokenizer, GPT, GPTConfig, get_atomic_props_block_for_formula

SEED = 42
CKPT_PATH = ROOT_DIR / "crystallm_v1_small" / "ckpt.pt"
FIG_PATH = Path(__file__).resolve().parent / "tum_katmanlar_ablation_2.png"

# 20 naturally occurring crystals (5 families x 4 compounds each)
CRYSTALS = [
    # Family, Display Name, Formula, Space Group, Experimental a (Å)
    ("Rock-salt",        "LiF",      "Li4F4",      "Fm-3m", 4.03),
    ("Rock-salt",        "MgO",      "Mg4O4",      "Fm-3m", 4.21),
    ("Rock-salt",        "NaCl",     "Na4Cl4",     "Fm-3m", 5.64),
    ("Rock-salt",        "KBr",      "K4Br4",      "Fm-3m", 6.60),
    ("Oxide-Perov",      "MgSiO3",   "Mg1Si1O3",   "Pm-3m", 3.45),
    ("Oxide-Perov",      "SrTiO3",   "Sr1Ti1O3",   "Pm-3m", 3.91),
    ("Oxide-Perov",      "BaTiO3",   "Ba1Ti1O3",   "Pm-3m", 4.00),
    ("Oxide-Perov",      "BaZrO3",   "Ba1Zr1O3",   "Pm-3m", 4.20),
    ("Halide-Perov",     "CsPbCl3",  "Cs1Pb1Cl3",  "Pm-3m", 5.60),
    ("Halide-Perov",     "CsPbBr3",  "Cs1Pb1Br3",  "Pm-3m", 5.87),
    ("Halide-Perov",     "CsSnI3",   "Cs1Sn1I3",   "Pm-3m", 6.22),
    ("Halide-Perov",     "CsPbI3",   "Cs1Pb1I3",   "Pm-3m", 6.29),
    ("B2 / Intermet.",   "CuZn",     "Cu1Zn1",     "Pm-3m", 2.95),
    ("B2 / Intermet.",   "Ni3Al",    "Ni3Al1",     "Pm-3m", 3.57),
    ("B2 / Intermet.",   "Cu3Au",    "Cu3Au1",     "Pm-3m", 3.75),
    ("B2 / Intermet.",   "CsCl",     "Cs1Cl1",     "Pm-3m", 4.12),
    ("Other FCC",        "Cu",       "Cu4",        "Fm-3m", 3.61),
    ("Other FCC",        "Al",       "Al4",        "Fm-3m", 4.05),
    ("Other FCC",        "CaF2",     "Ca4F8",      "Fm-3m", 5.46),
    ("Other FCC",        "Cu2MnAl",  "Cu8Mn4Al4",  "Fm-3m", 5.95),
]

VALID_FLOAT_RE = re.compile(r"^\d{1,2}\.\d{3,4}$")


def load_model(device: str):
    """Loads CrystaLLM-small in deterministic eval mode with dropout disabled."""
    checkpoint = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model_args = dict(checkpoint["model_args"])
    model_args["dropout"] = 0.0
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)

    state_dict = {
        k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v
        for k, v in checkpoint["model"].items()
    }
    model.load_state_dict(state_dict)
    model.to(device).float().eval()
    for block in model.transformer.h:
        block.attn.dropout = 0.0
    return model, gptconf


def build_official_prompt(formula: str, space_group: str) -> str:
    """Builds an in-distribution 4-decimal CrystaLLM prompt ending after `_cell_length_a `."""
    comp_str = Composition(formula).formula.replace(" ", "")
    atom_block = get_atomic_props_block_for_formula(comp_str)
    text = f"data_{comp_str}\n{atom_block}\n_symmetry_space_group_name_H-M {space_group}\n"
    text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
    return text + "_cell_length_a "


@torch.no_grad()
def forward_bypass(model: GPT, idx: torch.Tensor, ablate_layer: int | None = None) -> torch.Tensor:
    """Runs forward pass while completely skipping `ablate_layer` (if not None)."""
    idx_cond = idx[:, -model.config.block_size:]
    _, t = idx_cond.size()
    pos = torch.arange(0, t, dtype=torch.long, device=idx_cond.device).unsqueeze(0)
    x = model.transformer.wte(idx_cond) + model.transformer.wpe(pos)
    for i, block in enumerate(model.transformer.h):
        if i == ablate_layer:
            continue
        x = block(x)
    x = model.transformer.ln_f(x)
    return model.lm_head(x[:, [-1], :])[:, -1, :]


@torch.no_grad()
def generate_lattice_a(model: GPT, tokenizer: CIFTokenizer, idx: torch.Tensor, ablate_layer: int | None = None, steps: int = 7):
    """Generates `_cell_length_a` greedily and returns (raw_str, parsed_float_or_None, first_tok)."""
    first_logits = forward_bypass(model, idx, ablate_layer=ablate_layer)[0]
    first_tok = tokenizer.decode([torch.argmax(first_logits).item()])

    curr = idx.clone()
    for _ in range(steps):
        lg = forward_bypass(model, curr, ablate_layer=ablate_layer)
        nxt = torch.argmax(lg, dim=-1, keepdim=True)
        curr = torch.cat([curr, nxt], dim=1)

    gen_text = tokenizer.decode(curr[0, idx.shape[1]:].tolist())
    first_line = gen_text.split("\n")[0].strip()

    parsed = None
    if VALID_FLOAT_RE.match(first_line):
        val = float(first_line)
        if 1.5 <= val <= 20.0:
            parsed = val
    return first_line, parsed, first_tok


def save_figure(records: list[dict], n_layers: int):
    """Creates a clean 2-panel slide-ready figure: Valid Float Rate + Continuous Shift by Family."""
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), facecolor="white")

    # --- Panel (a): Valid CIF Number Rate (%) across Full + L0..L7 off ---
    layer_keys = [None] + list(range(n_layers))
    x_labels = ["Full"] + [f"L{l} off" for l in range(n_layers)]
    valid_rates = []
    for lk in layer_keys:
        ok = sum(1 for r in records if r["runs"][lk]["val"] is not None)
        valid_rates.append(ok / len(records) * 100.0)

    bar_colors = ["#2b5c8f" if v >= 80 else "#c94040" for v in valid_rates]
    bars = ax1.bar(x_labels, valid_rates, color=bar_colors, width=0.62, edgecolor="none", zorder=3)
    for bar, rate in zip(bars, valid_rates):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            rate + 2.5,
            f"{rate:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
        )
    ax1.set_title("(a) Valid Lattice-Constant Generation Rate (n = 20)", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("Valid CIF Number (%)")
    ax1.set_ylim(0, 116)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax1.tick_params(axis="x", rotation=22)

    # --- Panel (b): Continuous |a_ablate - a_full| (Å) across redundant middle layers L1..L6 ---
    mid_layers = list(range(1, n_layers - 1))
    mid_labels = [f"L{l} off" for l in mid_layers]
    families = list(dict.fromkeys(r["family"] for r in records))
    palette = {
        "Rock-salt":      "#1f77b4",
        "Oxide-Perov":    "#d62728",
        "Halide-Perov":   "#ff7f0e",
        "B2 / Intermet.": "#2ca02c",
        "Other FCC":      "#9467bd",
    }

    all_y = []
    for fam in families:
        fam_recs = [r for r in records if r["family"] == fam]
        means = []
        for l in mid_layers:
            deltas = [abs(r["runs"][l]["val"] - r["full_val"]) for r in fam_recs if r["runs"][l]["val"] is not None]
            means.append(float(np.mean(deltas)) if deltas else np.nan)
        all_y.extend(means)
        ax2.plot(
            mid_labels, means, marker="o", linewidth=2.0, markersize=5.5,
            color=palette[fam], label=fam, alpha=0.9,
        )

    # Overall mean across all 20 crystals
    overall_means = []
    for l in mid_layers:
        deltas = [abs(r["runs"][l]["val"] - r["full_val"]) for r in records if r["runs"][l]["val"] is not None]
        overall_means.append(float(np.mean(deltas)))
    ax2.plot(
        mid_labels, overall_means, marker="s", linewidth=2.8, markersize=6.5,
        linestyle="--", color="#111111", label="All 20 Mean", zorder=5,
    )

    ax2.set_title("(b) Physical Drift |a_ablate - a_full| on Middle Layers", fontsize=12, fontweight="bold", pad=12)
    ax2.set_ylabel("Mean Absolute Drift (Å)")
    ax2.set_ylim(0, max(all_y) * 1.18)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(frameon=False, fontsize=8.8, ncol=2, loc="upper right")

    fig.suptitle(
        "CrystaLLM-25M Layer-Bypass Ablation (20 Real Crystals, 5 Families)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_PATH, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    model, gptconf = load_model(device)
    tokenizer = CIFTokenizer()
    n_layers = gptconf.n_layer

    records = []
    for family, name, formula, sg, exp_a in CRYSTALS:
        prompt = build_official_prompt(formula, sg)
        tokens = tokenizer.tokenize_cif(prompt)
        assert "<unk>" not in tokens, f"Unexpected <unk> in {name}: {tokens}"
        idx = torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)

        runs = {}
        for layer in [None] + list(range(n_layers)):
            raw_s, val, first_tok = generate_lattice_a(model, tokenizer, idx, ablate_layer=layer)
            runs[layer] = {"raw": raw_s, "val": val, "first": first_tok}

        full_val = runs[None]["val"]
        assert full_val is not None, f"Full model failed to produce valid float for {name}: {runs[None]['raw']}"
        records.append({
            "family": family,
            "name": name,
            "sg": sg,
            "exp_a": exp_a,
            "full_val": full_val,
            "full_first": runs[None]["first"],
            "runs": runs,
        })

    # --- Section 1: Global Per-Layer Summary (All 20 Real Crystals) ---
    print("\n" + "=" * 100)
    print("SECTION 1   ALL-LAYER BYPASS SUMMARY (20 REAL CRYSTALS, 5 FAMILIES)")
    print("=" * 100)
    print(
        f"  {'Condition':<12}{'Valid Rate':<14}{'Mean |Δa| (Å)':<16}{'Max |Δa| (Å)':<15}"
        f"{'1st-Digit Acc':<16}{'Fm-3m 1st':<12}{'Pm-3m 1st'}"
    )
    print("-" * 100)
    for layer in [None] + list(range(n_layers)):
        label = "Full" if layer is None else f"L{layer} off"
        valid_deltas = [abs(r["runs"][layer]["val"] - r["full_val"]) for r in records if r["runs"][layer]["val"] is not None]
        v_rate = len(valid_deltas) / len(records) * 100.0
        mean_da = f"{np.mean(valid_deltas):.3f}" if valid_deltas else "collapse"
        max_da = f"{np.max(valid_deltas):.3f}" if valid_deltas else "collapse"

        all_1st = sum(r["runs"][layer]["first"] == r["full_first"] for r in records) / len(records) * 100.0
        fm_recs = [r for r in records if r["sg"] == "Fm-3m"]
        pm_recs = [r for r in records if r["sg"] == "Pm-3m"]
        fm_1st = sum(r["runs"][layer]["first"] == r["full_first"] for r in fm_recs) / len(fm_recs) * 100.0
        pm_1st = sum(r["runs"][layer]["first"] == r["full_first"] for r in pm_recs) / len(pm_recs) * 100.0

        print(
            f"  {label:<12}{v_rate:5.1f}% ({len(valid_deltas):2d}/20)  {mean_da:<16}{max_da:<15}"
            f"{all_1st:5.1f}%          {fm_1st:5.1f}%      {pm_1st:5.1f}%"
        )

    # --- Section 2: Family-Wise Mean |Δa| (Å) on L1..L6 + L0/L7 Collapse ---
    print("\n" + "=" * 100)
    print("SECTION 2   FAMILY-WISE MEAN DRIFT |a_ablate - a_full| (Å) ON L1..L6 + L7 FIRST-DIGIT SURVIVAL")
    print("=" * 100)
    print(f"  {'Family':<16}{'L0 Valid':<11}{'L1 off':<10}{'L2 off':<10}{'L3 off':<10}{'L4 off':<10}{'L5 off':<10}{'L6 off':<10}{'L7 Valid':<10}{'L7 1stAcc'}")
    print("-" * 100)
    for fam in list(dict.fromkeys(r["family"] for r in records)):
        fam_recs = [r for r in records if r["family"] == fam]
        l0_v = sum(r["runs"][0]["val"] is not None for r in fam_recs) / len(fam_recs) * 100.0
        l7_v = sum(r["runs"][7]["val"] is not None for r in fam_recs) / len(fam_recs) * 100.0
        l7_1 = sum(r["runs"][7]["first"] == r["full_first"] for r in fam_recs) / len(fam_recs) * 100.0
        mid_strs = []
        for l in range(1, n_layers - 1):
            ds = [abs(r["runs"][l]["val"] - r["full_val"]) for r in fam_recs if r["runs"][l]["val"] is not None]
            mid_strs.append(f"{np.mean(ds):.3f}" if ds else "fail")
        print(
            f"  {fam:<16}{l0_v:5.0f}%     "
            + "".join(f"{s:<10}" for s in mid_strs)
            + f"{l7_v:5.0f}%     {l7_1:5.0f}%"
        )

    # --- Section 3: Compact Per-Crystal Overview ---
    print("\n" + "=" * 100)
    print("SECTION 3   PER-CRYSTAL CONTINUOUS SHIFT |Δa| (Å) ON L1..L6 + L0 / L7 RAW OUTPUT")
    print("=" * 100)
    print(f"  {'Crystal':<10}{'SG':<7}{'Full a':<9}{'L1':<8}{'L2':<8}{'L3':<8}{'L4':<8}{'L5':<8}{'L6':<8}{'L0 raw':<12}{'L7 raw'}")
    print("-" * 100)
    for r in records:
        mid = []
        for l in range(1, n_layers - 1):
            v = r["runs"][l]["val"]
            mid.append(f"{abs(v - r['full_val']):.3f}" if v is not None else "FAIL")
        l0_raw = r["runs"][0]["raw"][:9]
        l7_raw = r["runs"][7]["raw"][:10]
        print(
            f"  {r['name']:<10}{r['sg']:<7}{r['full_val']:<9.4f}"
            + "".join(f"{s:<8}" for s in mid)
            + f"{l0_raw:<12}{l7_raw}"
        )

    save_figure(records, n_layers)
    print(f"\nSaved slide figure: {FIG_PATH.name}")


if __name__ == "__main__":
    main()
