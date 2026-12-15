"""
Real Crystal Family Hierarchy & Early-Layer Attention Analysis (CrystaLLM-small).

Purpose:
    Tests whether CrystaLLM separates real crystal families within the SAME
    space group (9 real Fm-3m crystals and 11 real Pm-3m crystals, zero fake
    inputs) using cached Tuned Lens weights (`tuned_lens_small.pt`), and measures
    where each layer (L0..L7) attends across prompt regions (`data_` formula,
    atom properties block, space group, and local `_cell_length_a `).

Usage:
    python logit_lens_2-6.py
"""

from __future__ import annotations

import math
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

# Real, naturally occurring crystals grouped by space group and prototype family
FM3M_REAL = [
    ("FCC Metal",     "Cu4",         3.61),
    ("FCC Metal",     "Al4",         4.05),
    ("Rock-salt",     "Mg4O4",       4.21),
    ("Rock-salt",     "Na4Cl4",      5.64),
    ("Rock-salt",     "K4Br4",       6.60),
    ("Fluorite",      "Ca4F8",       5.46),
    ("Anti-fluorite", "Li8O4",       4.61),
    ("Heusler",       "Cu8Mn4Al4",   5.95),
    ("Double-Perov",  "Ba8Mg4W4O24", 8.11),
]

PM3M_REAL = [
    ("B2 (CsCl)",     "Cu1Zn1",      2.95),
    ("B2 (CsCl)",     "Cs1Cl1",      4.12),
    ("Cu3Au",         "Ni3Al1",      3.57),
    ("Cu3Au",         "Cu3Au1",      3.75),
    ("ReO3",          "Re1O3",       3.75),
    ("Oxide-Perov",   "Mg1Si1O3",    3.45),
    ("Oxide-Perov",   "Sr1Ti1O3",    3.91),
    ("Oxide-Perov",   "Ba1Ti1O3",    4.00),
    ("Oxide-Perov",   "Ba1Zr1O3",    4.20),
    ("Halide-Perov",  "Cs1Pb1Cl3",   5.60),
    ("Halide-Perov",  "Cs1Pb1I3",    6.29),
]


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


def build_prompt(formula: str, space_group: str) -> str:
    """Builds an official CrystaLLM prompt ending right after `_cell_length_a `."""
    comp_str = Composition(formula).formula.replace(" ", "")
    atom_block = get_atomic_props_block_for_formula(comp_str)
    text = f"data_{comp_str}\n{atom_block}\n_symmetry_space_group_name_H-M {space_group}\n"
    text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
    return text + "_cell_length_a "


@torch.no_grad()
def analyze_crystal(
    model: GPT,
    gptconf: GPTConfig,
    tokenizer: CIFTokenizer,
    translators: dict[int, nn.Module],
    formula: str,
    space_group: str,
    device: str,
) -> dict:
    """Collects per-layer TUNED probabilities, greedy pred_a, and last-token attention maps."""
    prompt = build_prompt(formula, space_group)
    tokens = tokenizer.tokenize_cif(prompt)
    assert "<unk>" not in tokens, f"Unexpected <unk> in {formula}: {tokens}"
    idx = torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)

    n_layers = len(model.transformer.h)
    n_head = gptconf.n_head
    head_dim = gptconf.n_embd // n_head

    resid_cache = {}
    attn_cache = {}
    handles = []

    for l, block in enumerate(model.transformer.h):
        def make_resid_hook(layer_idx):
            def fn(mod, inp, out):
                resid_cache[layer_idx] = out[:, -1, :].detach().clone().float()
            return fn

        def make_attn_hook(layer_idx):
            def fn(mod, inp, out):
                # out from c_attn: [1, T, 3 * n_embd]
                b, t, _ = out.shape
                q, k, _ = out.split(gptconf.n_embd, dim=2)
                q = q.view(b, t, n_head, head_dim).transpose(1, 2)
                k = k.view(b, t, n_head, head_dim).transpose(1, 2)
                # Last token attends causally to all positions 0..t-1
                scores = (q[:, :, -1:, :] @ k.transpose(-2, -1)) / math.sqrt(head_dim)
                attn_cache[layer_idx] = F.softmax(scores, dim=-1)[0, :, 0, :].detach().cpu()  # [n_head, T]
            return fn

        handles.append(block.register_forward_hook(make_resid_hook(l)))
        handles.append(block.attn.c_attn.register_forward_hook(make_attn_hook(l)))

    try:
        _ = model(idx)
    finally:
        for h in handles:
            h.remove()

    probs = {}
    for l in range(n_layers):
        h_l = translators[l](resid_cache[l]) if l < n_layers - 1 else resid_cache[l]
        probs[l] = F.softmax(model.lm_head(model.transformer.ln_f(h_l))[0], dim=-1)

    curr = idx.clone()
    for _ in range(8):
        lg, _ = model(curr[:, -gptconf.block_size:])
        curr = torch.cat([curr, torch.argmax(lg[0, -1, :]).view(1, 1)], dim=1)
    pred_a = tokenizer.decode(curr[0].tolist()).split("_cell_length_a ")[-1].split("\n")[0].strip()

    return {"tokens": tokens, "n_tokens": len(tokens), "pred_a": pred_a, "probs": probs, "attn": attn_cache}


def tvd(p: torch.Tensor, q: torch.Tensor) -> float:
    return 0.5 * (p - q).abs().sum().item()


def top1_str(probs: torch.Tensor, tokenizer: CIFTokenizer) -> str:
    val, idx = torch.max(probs, dim=-1)
    tok = repr(tokenizer.decode([idx.item()]))
    return f"{tok}({val.item() * 100:2.0f}%)"


def partition_prompt_regions(tokens: list[str]) -> dict[str, list[int]]:
    """Splits token indices into 5 disjoint semantic regions summing to 100% of the prompt."""
    loop_pos = tokens.index("loop_")
    ionic_pos = tokens.index("_atom_type_ionic_radius")
    sg_key_pos = tokens.index("_symmetry_space_group_name_H-M")
    cell_pos = tokens.index("_cell_length_a")

    # Atom property values start right after '_atom_type_ionic_radius\n'
    atom_data_start = ionic_pos + 2
    return {
        "data_": list(range(0, loop_pos)),
        "header": list(range(loop_pos, atom_data_start)),
        "atoms": list(range(atom_data_start, sg_key_pos)),
        "sg": list(range(sg_key_pos, cell_pos)),
        "local": list(range(cell_pos, len(tokens))),
    }


def run_family_section(
    title: str,
    space_group: str,
    items: list[tuple[str, str, float]],
    model: GPT,
    gptconf: GPTConfig,
    tokenizer: CIFTokenizer,
    translators: dict[int, nn.Module],
    device: str,
) -> dict[str, dict]:
    """Prints layer-by-layer TUNED Top-1 predictions and Within vs. Between-family TVD."""
    n_layers = len(model.transformer.h)
    print("\n" + "=" * 104)
    print(title)
    print("=" * 104)
    layer_hdr = "".join(f"L{l:<9}" for l in range(n_layers))
    print(f"  {'Family':<14}{'Formula':<13}{'T':>3}  {'True':>5}  {'Pred':>6}    {layer_hdr}")
    print("-" * 114)

    stored = {}
    by_formula = {}
    for family, formula, true_a in items:
        r = analyze_crystal(model, gptconf, tokenizer, translators, formula, space_group, device)
        stored[(family, formula)] = r
        by_formula[formula] = r
        cols = "".join(f"{top1_str(r['probs'][l], tokenizer):<10}" for l in range(n_layers))
        print(f"  {family:<14}{formula:<13}{r['n_tokens']:3d}  {true_a:5.2f}  {r['pred_a']:>6}    {cols}")

    # Compute Within-family vs. Between-family (all & equal-T) mean TVD
    keys = list(stored.keys())
    within, between_all, between_eq_t = [], [], []
    for l in range(n_layers):
        w, ba, bt = [], [], []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                d = tvd(stored[keys[i]]["probs"][l], stored[keys[j]]["probs"][l])
                if keys[i][0] == keys[j][0]:
                    w.append(d)
                else:
                    ba.append(d)
                    if stored[keys[i]]["n_tokens"] == stored[keys[j]]["n_tokens"]:
                        bt.append(d)
        within.append(sum(w) / len(w))
        between_all.append(sum(ba) / len(ba))
        between_eq_t.append(sum(bt) / len(bt))

    print("\n  Mean TVD Separation           " + "".join(f"L{l:<8}" for l in range(n_layers)))
    print("  " + "-" * 96)
    print("  Within SAME family            " + "".join(f"{x:<9.2f}" for x in within))
    print("  Between DIFF families (=T)    " + "".join(f"{x:<9.2f}" for x in between_eq_t))
    print("  Between DIFF families (all)   " + "".join(f"{x:<9.2f}" for x in between_all))
    return by_formula


def print_attention_section(label: str, result: dict, n_layers: int):
    """Shows where the last token (`_cell_length_a `) attends in every layer."""
    tokens = result["tokens"]
    regions = partition_prompt_regions(tokens)

    print(f"\n  {label}   (T = {len(tokens)}, pred a = {result['pred_a']})")
    print("  " + "-" * 98)
    print(
        f"  {'Layer':<7}{'data_':>8}{'Atoms':>9}{'SpaceGrp':>10}{'Header':>9}{'Local':>8}     "
        f"{'Top SG Head':<16}{'Top data_ Head':<17}{'Top Atom Head'}"
    )
    for l in range(n_layers):
        att = result["attn"][l]  # [n_head, T]
        reg_by_head = {name: att[:, idxs].sum(dim=-1) * 100.0 for name, idxs in regions.items()}

        m_data = reg_by_head["data_"].mean().item()
        m_atom = reg_by_head["atoms"].mean().item()
        m_sg = reg_by_head["sg"].mean().item()
        m_hdr = reg_by_head["header"].mean().item()
        m_loc = reg_by_head["local"].mean().item()

        sg_v, sg_h = torch.max(reg_by_head["sg"], dim=0)
        dt_v, dt_h = torch.max(reg_by_head["data_"], dim=0)
        at_v, at_h = torch.max(reg_by_head["atoms"], dim=0)

        sg_s = f"H{l}.{sg_h.item()} ({sg_v.item():4.1f}%)"
        dt_s = f"H{l}.{dt_h.item()} ({dt_v.item():4.1f}%)"
        at_s = f"H{l}.{at_h.item()} ({at_v.item():4.1f}%)"

        print(
            f"  L{l:<6}{m_data:7.1f}%{m_atom:8.1f}%{m_sg:9.1f}%{m_hdr:8.1f}%{m_loc:7.1f}%     "
            f"{sg_s:<16}{dt_s:<17}{at_s}"
        )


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

    fm_res = run_family_section(
        "SECTION 1   REAL Fm-3m CRYSTAL FAMILIES (ZERO FAKE INPUTS)",
        "Fm-3m", FM3M_REAL, model, gptconf, tokenizer, translators, device,
    )
    pm_res = run_family_section(
        "SECTION 2   REAL Pm-3m CRYSTAL FAMILIES (ZERO FAKE INPUTS)",
        "Pm-3m", PM3M_REAL, model, gptconf, tokenizer, translators, device,
    )

    print("\n" + "=" * 104)
    print("SECTION 3   WHERE EACH LAYER ATTENDS FROM `_cell_length_a ` (MEAN % ACROSS 8 HEADS + TOP SPECIALIST HEAD)")
    print("=" * 104)
    print_attention_section("Na4Cl4 (Fm-3m, Rock-salt)", fm_res["Na4Cl4"], n_layers)
    print_attention_section("Ba1Ti1O3 (Pm-3m, Oxide Perovskite)", pm_res["Ba1Ti1O3"], n_layers)
    print_attention_section("Cs1Pb1I3 (Pm-3m, Halide Perovskite)", pm_res["Cs1Pb1I3"], n_layers)


if __name__ == "__main__":
    main()
