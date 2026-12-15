"""
Space-Group vs. Atomic Information Attribution via Tuned Lens (CrystaLLM-small).

Purpose:
    Tests whether early- and mid-layer Tuned Lens predictions rely on
    space-group symmetry (`_symmetry_space_group_name_H-M`) or atomic
    information (`data_` unit-cell formula and `_atom_type_*` properties block).
    Combines 2x2 cross-swaps (Sections 1-2), equal-length T=68 atomic-source
    controls under both Fm-3m and Pm-3m (Section 3), and an unaveraged
    layer-wise TVD summary with continuous lattice shifts Δa (Section 4).
    Loads cached weights from `tuned_lens_small.pt` without retraining.

Usage:
    python logit_lens_2-5.py
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from pymatgen.core import Composition

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from crystallm import CIFTokenizer, GPT, GPTConfig, get_atomic_props_block_for_formula

SEED = 42
CKPT_PATH = ROOT_DIR / "crystallm_v1_small" / "ckpt.pt"
CACHE_PATH = Path(__file__).resolve().parent / "tuned_lens_small.pt"


class TunedTranslator(nn.Module):
    """Residual affine translator T_l(h) = h + A_l h + b_l."""

    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.linear(h)


def load_model_and_lens(device: str):
    """Loads frozen CrystaLLM-small and cached Tuned Lens translators."""
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Cached Tuned Lens not found at {CACHE_PATH}. Run logit_lens_2-2.py first."
        )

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
    for param in model.parameters():
        param.requires_grad = False

    saved = torch.load(CACHE_PATH, map_location=device, weights_only=False)
    translators = {}
    for l, sd in saved["state_dicts"].items():
        tr = TunedTranslator(gptconf.n_embd).to(device)
        tr.load_state_dict(sd)
        tr.eval()
        translators[int(l)] = tr

    return model, gptconf, translators, saved["meta"]


def build_prompt(formula: str, space_group: str, header_override: str | None = None) -> str:
    """Builds an official CrystaLLM prompt ending right after `_cell_length_a `."""
    comp_str = Composition(formula).formula.replace(" ", "")
    header_str = header_override if header_override is not None else comp_str
    atom_block = get_atomic_props_block_for_formula(comp_str)
    text = f"data_{header_str}\n{atom_block}\n_symmetry_space_group_name_H-M {space_group}\n"
    text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
    return text + "_cell_length_a "


@torch.no_grad()
def analyze_prompt(
    model: GPT,
    gptconf: GPTConfig,
    tokenizer: CIFTokenizer,
    translators: dict[int, nn.Module],
    prompt: str,
    device: str,
) -> dict:
    """Computes per-layer TUNED probability distributions and greedy `_cell_length_a`."""
    tokens = tokenizer.tokenize_cif(prompt)
    assert "<unk>" not in tokens, f"Unexpected <unk> token: {tokens}"
    idx = torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)

    n_layers = len(model.transformer.h)
    cache = {}
    handles = []
    for l, block in enumerate(model.transformer.h):
        def make_hook(layer_idx):
            def fn(mod, inp, out):
                cache[layer_idx] = out[:, -1, :].detach().clone().float()
            return fn
        handles.append(block.register_forward_hook(make_hook(l)))

    try:
        _ = model(idx)
    finally:
        for h in handles:
            h.remove()

    probs = {}
    for l in range(n_layers):
        h_l = translators[l](cache[l]) if l < n_layers - 1 else cache[l]
        logits = model.lm_head(model.transformer.ln_f(h_l))[0]
        probs[l] = F.softmax(logits, dim=-1)

    curr = idx.clone()
    for _ in range(8):
        lg, _ = model(curr[:, -gptconf.block_size:])
        curr = torch.cat([curr, torch.argmax(lg[0, -1, :]).view(1, 1)], dim=1)
    pred_a = tokenizer.decode(curr[0].tolist()).split("_cell_length_a ")[-1].split("\n")[0].strip()

    return {"probs": probs, "pred_a": pred_a, "pred_a_float": float(pred_a), "n_tokens": len(tokens)}


def tvd(p: torch.Tensor, q: torch.Tensor) -> float:
    """Total Variation Distance between two probability distributions in [0, 1]."""
    return 0.5 * (p - q).abs().sum().item()


def format_top2(probs: torch.Tensor, tokenizer: CIFTokenizer) -> str:
    """Formats top-2 predicted tokens and probabilities without vertical bars."""
    top_p, top_i = torch.topk(probs, 2)
    t1 = repr(tokenizer.decode([top_i[0].item()]))
    t2 = repr(tokenizer.decode([top_i[1].item()]))
    return f"{t1:<6} {top_p[0].item() * 100:5.1f}%    {t2:<6} {top_p[1].item() * 100:5.1f}%"


def print_pair_table(
    title: str,
    left_label: str,
    left_res: dict,
    right_label: str,
    right_res: dict,
    tokenizer: CIFTokenizer,
    n_layers: int,
):
    """Prints a clean side-by-side comparison of two conditions across all layers."""
    delta_a = abs(left_res["pred_a_float"] - right_res["pred_a_float"])
    print(f"\n{title}")
    print(
        f"  {left_label}: pred a = {left_res['pred_a']} (T={left_res['n_tokens']})      "
        f"{right_label}: pred a = {right_res['pred_a']} (T={right_res['n_tokens']})      "
        f"Δa = {delta_a:.4f} Å"
    )
    print("-" * 96)
    print(f"  {'Layer':<8}{left_label:<38}{right_label:<38}{'TVD'}")
    for l in range(n_layers):
        l_str = format_top2(left_res["probs"][l], tokenizer)
        r_str = format_top2(right_res["probs"][l], tokenizer)
        dist = tvd(left_res["probs"][l], right_res["probs"][l])
        print(f"  L{l:<7}{l_str:<38}{r_str:<38}{dist:.2f}")


def main():
    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    model, gptconf, translators, meta = load_model_and_lens(device)
    tokenizer = CIFTokenizer()
    n_layers = len(model.transformer.h)

    print(
        f"Loaded cached Tuned Lens ({CACHE_PATH.name}): "
        f"{meta['n_train_cifs']} mp_20 CIFs, {meta['n_train_tokens']:,} train tokens"
    )

    # --- Run all conditions ---
    conditions = {
        # Section 1 — Main 2x2 pair: Na4Cl4 vs Ba1Ti1O3
        "na_fm": build_prompt("Na4Cl4", "Fm-3m"),
        "na_pm": build_prompt("Na4Cl4", "Pm-3m"),
        "ba_pm": build_prompt("BaTiO3", "Pm-3m"),
        "ba_fm": build_prompt("BaTiO3", "Fm-3m"),
        # Section 2 — Control 2x2 pair: K4Br4 vs Sr1Ti1O3
        "kb_fm": build_prompt("K4Br4",  "Fm-3m"),
        "kb_pm": build_prompt("K4Br4",  "Pm-3m"),
        "sr_pm": build_prompt("SrTiO3", "Pm-3m"),
        "sr_fm": build_prompt("SrTiO3", "Fm-3m"),
        # Section 3 — Equal-length (T=68) atomic information controls
        "na_z1_fm":  build_prompt("Na4Cl4", "Fm-3m", header_override="Na1Cl1"),
        "na_z1_pm":  build_prompt("Na4Cl4", "Pm-3m", header_override="Na1Cl1"),
        "na_blk_kb": build_prompt("K4Br4",  "Fm-3m", header_override="Na4Cl4"),  # Atom block Na/Cl -> K/Br
        "na_hdr_kb": build_prompt("Na4Cl4", "Fm-3m", header_override="K4Br4"),   # Header only Na4Cl4 -> K4Br4
    }
    res = {k: analyze_prompt(model, gptconf, tokenizer, translators, p, device) for k, p in conditions.items()}

    # Verify exact T=68 match across all Section 3 controls (zero length shift)
    for k in ["na_fm", "na_pm", "na_z1_fm", "na_z1_pm", "na_blk_kb", "na_hdr_kb"]:
        assert res[k]["n_tokens"] == 68, f"Expected T=68 for {k}, got {res[k]['n_tokens']}"

    # --- Section 1: Main 2x2 Cross-Swap ---
    print("\n" + "=" * 96)
    print("SECTION 1   MAIN 2x2 CROSS-SWAP (Na4Cl4 vs. Ba1Ti1O3)")
    print("=" * 96)
    print_pair_table(
        "Na4Cl4 Formula   (Real Fm-3m vs. Swapped Pm-3m)",
        "Real Fm-3m (TUNED)", res["na_fm"],
        "Swapped Pm-3m (TUNED)", res["na_pm"],
        tokenizer, n_layers,
    )
    print_pair_table(
        "Ba1Ti1O3 Formula   (Real Pm-3m vs. Swapped Fm-3m)",
        "Real Pm-3m (TUNED)", res["ba_pm"],
        "Swapped Fm-3m (TUNED)", res["ba_fm"],
        tokenizer, n_layers,
    )

    # --- Section 2: Control 2x2 Cross-Swap ---
    print("\n" + "=" * 96)
    print("SECTION 2   CONTROL 2x2 CROSS-SWAP (K4Br4 vs. Sr1Ti1O3)")
    print("=" * 96)
    print_pair_table(
        "K4Br4 Formula   (Real Fm-3m vs. Swapped Pm-3m)",
        "Real Fm-3m (TUNED)", res["kb_fm"],
        "Swapped Pm-3m (TUNED)", res["kb_pm"],
        tokenizer, n_layers,
    )
    print_pair_table(
        "Sr1Ti1O3 Formula   (Real Pm-3m vs. Swapped Fm-3m)",
        "Real Pm-3m (TUNED)", res["sr_pm"],
        "Swapped Fm-3m (TUNED)", res["sr_fm"],
        tokenizer, n_layers,
    )

    # --- Section 3: Equal-Length (T=68) Atomic Information Isolation ---
    print("\n" + "=" * 96)
    print("SECTION 3   EQUAL-LENGTH (T=68) ATOMIC INFORMATION ISOLATION (ZERO LENGTH SHIFT)")
    print("=" * 96)
    print_pair_table(
        "3A. Header Z Only under Fm-3m   (data_Na4Cl4 vs. data_Na1Cl1, Na/Cl block fixed)",
        "data_Na4Cl4 (TUNED)", res["na_fm"],
        "data_Na1Cl1 (TUNED)", res["na_z1_fm"],
        tokenizer, n_layers,
    )
    print_pair_table(
        "3B. Header Z Only under Pm-3m   (data_Na4Cl4 vs. data_Na1Cl1, Na/Cl block fixed)",
        "data_Na4Cl4 (TUNED)", res["na_pm"],
        "data_Na1Cl1 (TUNED)", res["na_z1_pm"],
        tokenizer, n_layers,
    )
    print_pair_table(
        "3C-1. Atom Block Only under Fm-3m   (Na/Cl block vs. K/Br block, data_Na4Cl4 fixed)",
        "Na/Cl block (TUNED)", res["na_fm"],
        "K/Br block (TUNED)", res["na_blk_kb"],
        tokenizer, n_layers,
    )
    print_pair_table(
        "3C-2. Header Symbol Only under Fm-3m   (data_Na4Cl4 vs. data_K4Br4, Na/Cl block fixed)",
        "data_Na4Cl4 (TUNED)", res["na_fm"],
        "data_K4Br4 (TUNED)", res["na_hdr_kb"],
        tokenizer, n_layers,
    )

    # --- Section 4: Unaveraged Layer-Wise Summary + Continuous Δa (Å) ---
    summary_pairs = [
        ("SG NaCl",  "na_fm", "na_pm"),
        ("SG BTO",   "ba_pm", "ba_fm"),
        ("SG KBr",   "kb_fm", "kb_pm"),
        ("SG STO",   "sr_pm", "sr_fm"),
        ("Z(Fm-3m)", "na_fm", "na_z1_fm"),
        ("Z(Pm-3m)", "na_pm", "na_z1_pm"),
        ("AtomBlk",  "na_fm", "na_blk_kb"),
        ("HdrSym",   "na_fm", "na_hdr_kb"),
    ]

    print("\n" + "=" * 96)
    print("SECTION 4   UNAVERAGED LAYER-WISE SUMMARY   (TVD in [0, 1] + Final Continuous Δa in Å)")
    print("=" * 96)
    header_cols = "".join(f"{name:<11}" for name, _, _ in summary_pairs)
    print(f"  {'Layer':<8}{header_cols}")
    print("-" * 96)
    for l in range(n_layers):
        vals = "".join(f"{tvd(res[a]['probs'][l], res[b]['probs'][l]):<11.2f}" for _, a, b in summary_pairs)
        print(f"  L{l:<7}{vals}")
    print("-" * 96)
    da_vals = "".join(
        f"{abs(res[a]['pred_a_float'] - res[b]['pred_a_float']):<11.2f}"
        for _, a, b in summary_pairs
    )
    print(f"  {'Δa (Å)':<8}{da_vals}")


if __name__ == "__main__":
    main()
