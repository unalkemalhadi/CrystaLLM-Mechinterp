"""
Layer-wise Attention vs. MLP Activation Patching across all 8 layers (L0-L7) of CrystaLLM-small.

Purpose:
    Separates the causal contribution of each layer's whole Attention block,
    whole MLP block, combined layer delta (Attn + MLP), and cumulative residual
    stream on the same 5 length-matched tasks as `activation_patching_all_heads.py`.
    Also computes path-isolated Pure Direct Attn (all L0-L7 Attn patched with
    MLPs frozen) vs. Pure Direct MLP (all L0-L7 MLP patched with Attns frozen)
    to avoid tautological downstream recomputation.

Usage:
    python activation_patching_attn_vs_mlp.py                 # Denoising, final token (default)
    python activation_patching_attn_vs_mlp.py --mode noising  # Noising (corrupted -> clean)
    python activation_patching_attn_vs_mlp.py --mode both     # Both directions
    python activation_patching_attn_vs_mlp.py --all-positions # Patch all token positions
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import torch
from pymatgen.core import Composition

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from crystallm import CIFTokenizer, GPT, GPTConfig, get_atomic_props_block_for_formula

SEED = 42
CKPT_PATH = ROOT_DIR / "crystallm_v1_small" / "ckpt.pt"


def load_crystallm(device: str):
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
    for param in model.parameters():
        param.requires_grad = False

    return model, gptconf


def build_prompt(formula: str, space_group: str, suffix: str = "_cell_length_a ") -> str:
    """Builds an official in-distribution CrystaLLM prompt."""
    comp_str = Composition(formula).formula.replace(" ", "")
    atom_block = get_atomic_props_block_for_formula(comp_str)
    header = f"data_{comp_str}\n{atom_block}\n_symmetry_space_group_name_H-M {space_group}\n"
    header = re.sub(r"^[ \t]+|[ \t]+$", "", header, flags=re.MULTILINE)
    return header + suffix


def build_tasks() -> list[dict]:
    """Defines the same 5 diverse, length-matched tasks used in activation_patching_all_heads.py."""
    return [
        {
            "name": "Task 1: Rock-Salt Chemistry (Fm-3m)",
            "desc": "K4Br4 ('6')  vs  Mg4O4 ('4')",
            "clean_prompt": build_prompt("K4Br4", "Fm-3m"),
            "corr_prompt": build_prompt("Mg4O4", "Fm-3m"),
            "clean_tok": "6",
            "corr_tok": "4",
        },
        {
            "name": "Task 2: Oxide Perovskite Chemistry (Pm-3m)",
            "desc": "BaZrO3 ('4')  vs  SrTiO3 ('3')",
            "clean_prompt": build_prompt("BaZrO3", "Pm-3m"),
            "corr_prompt": build_prompt("SrTiO3", "Pm-3m"),
            "clean_tok": "4",
            "corr_tok": "3",
        },
        {
            "name": "Task 3: Halide vs Silicate Perovskite (Pm-3m)",
            "desc": "CsPbI3 ('6')  vs  MgSiO3 ('3')",
            "clean_prompt": build_prompt("CsPbI3", "Pm-3m"),
            "corr_prompt": build_prompt("MgSiO3", "Pm-3m"),
            "clean_tok": "6",
            "corr_tok": "3",
        },
        {
            "name": "Task 4: Space-Group Switch (Same Formula BaTiO3)",
            "desc": "Fm-3m ('5')  vs  Pm-3m ('3')",
            "clean_prompt": build_prompt("BaTiO3", "Fm-3m"),
            "corr_prompt": build_prompt("BaTiO3", "Pm-3m"),
            "clean_tok": "5",
            "corr_tok": "3",
        },
        {
            "name": "Task 5: In-Context Lattice Copying (a -> b, BaTiO3 Pm-3m)",
            "desc": "a=5.1234 ('5')  vs  a=3.1234 ('3')",
            "clean_prompt": build_prompt("BaTiO3", "Pm-3m", "_cell_length_a 5.1234\n_cell_length_b "),
            "corr_prompt": build_prompt("BaTiO3", "Pm-3m", "_cell_length_a 3.1234\n_cell_length_b "),
            "clean_tok": "5",
            "corr_tok": "3",
        },
    ]


def encode_prompt(tokenizer: CIFTokenizer, prompt: str, device: str) -> torch.Tensor:
    """Tokenizes and encodes a prompt, asserting zero <unk> tokens."""
    tokens = tokenizer.tokenize_cif(prompt)
    assert "<unk>" not in tokens, f"Unexpected <unk> token found: {tokens}"
    return torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)


@torch.no_grad()
def capture_sublayer_outputs(model: GPT, idx: torch.Tensor):
    """Records attn, mlp, and block (residual stream) outputs for every layer: [1, T, d_model]."""
    cache = {"attn": {}, "mlp": {}, "resid": {}}
    handles = []

    for l, block in enumerate(model.transformer.h):
        def make_hook(kind: str, layer_idx: int):
            def hook_fn(mod, inp, out):
                cache[kind][layer_idx] = out.detach().clone()
            return hook_fn

        handles.append(block.attn.register_forward_hook(make_hook("attn", l)))
        handles.append(block.mlp.register_forward_hook(make_hook("mlp", l)))
        handles.append(block.register_forward_hook(make_hook("resid", l)))

    try:
        logits, _ = model(idx)
    finally:
        for h in handles:
            h.remove()

    return logits[0, -1, :], cache


@torch.no_grad()
def patch_modules(
    model: GPT,
    base_idx: torch.Tensor,
    patches: list[tuple[str, int, torch.Tensor]],
    all_positions: bool,
) -> torch.Tensor:
    """Applies a list of (kind, layer_idx, replacement_tensor) patches during one forward pass."""
    handles = []

    for kind, layer_idx, replacement in patches:
        block = model.transformer.h[layer_idx]
        module = block.attn if kind == "attn" else (block.mlp if kind == "mlp" else block)

        def make_patch_hook(donor: torch.Tensor):
            def hook_fn(mod, inp, out):
                if all_positions:
                    return donor.clone()
                patched = out.clone()
                patched[:, -1, :] = donor[:, -1, :]
                return patched
            return hook_fn

        handles.append(module.register_forward_hook(make_patch_hook(replacement)))

    try:
        logits, _ = model(base_idx)
    finally:
        for h in handles:
            h.remove()

    return logits[0, -1, :]


def score_effect(patched_logits: torch.Tensor, id_clean: int, id_corr: int, ld_clean: float, ld_corr: float, mode: str) -> float:
    """Computes normalized Recovery % (denoising) or Drop % (noising)."""
    ld_patched = (patched_logits[id_clean] - patched_logits[id_corr]).item()
    total_gap = ld_clean - ld_corr
    if mode == "denoising":
        return ((ld_patched - ld_corr) / total_gap) * 100.0
    return ((ld_clean - ld_patched) / total_gap) * 100.0


def fmt_pct(val: float, signed: bool = True) -> str:
    """Formats percentage cleanly without '-0.0' artifacts."""
    if abs(val) < 0.05:
        val = 0.0
    return f"{val:+6.1f}%" if signed else f"{val:6.1f}%"


def evaluate_task(
    model: GPT,
    gptconf: GPTConfig,
    tokenizer: CIFTokenizer,
    task: dict,
    mode: str,
    all_positions: bool,
    device: str,
):
    """Runs Attn, MLP, Attn+MLP, Resid Stream, and path-isolated Direct Attn vs Direct MLP."""
    clean_ids = encode_prompt(tokenizer, task["clean_prompt"], device)
    corr_ids = encode_prompt(tokenizer, task["corr_prompt"], device)
    assert clean_ids.shape == corr_ids.shape, (
        f"Length mismatch in {task['name']}: clean={clean_ids.shape[1]}, corr={corr_ids.shape[1]}"
    )

    id_clean = tokenizer.encode([task["clean_tok"]])[0]
    id_corr = tokenizer.encode([task["corr_tok"]])[0]

    clean_logits, clean_cache = capture_sublayer_outputs(model, clean_ids)
    corr_logits, corr_cache = capture_sublayer_outputs(model, corr_ids)

    ld_clean = (clean_logits[id_clean] - clean_logits[id_corr]).item()
    ld_corr = (corr_logits[id_clean] - corr_logits[id_corr]).item()
    assert abs(ld_clean - ld_corr) > 1e-4, f"Zero baseline gap in {task['name']}"

    base_idx = corr_ids if mode == "denoising" else clean_ids
    base_cache = corr_cache if mode == "denoising" else clean_cache
    donor_cache = clean_cache if mode == "denoising" else corr_cache

    n_layer = gptconf.n_layer
    rows = []
    for l in range(n_layer):
        s_attn = score_effect(
            patch_modules(model, base_idx, [("attn", l, donor_cache["attn"][l])], all_positions),
            id_clean, id_corr, ld_clean, ld_corr, mode,
        )
        s_mlp = score_effect(
            patch_modules(model, base_idx, [("mlp", l, donor_cache["mlp"][l])], all_positions),
            id_clean, id_corr, ld_clean, ld_corr, mode,
        )
        s_both = score_effect(
            patch_modules(
                model,
                base_idx,
                [("attn", l, donor_cache["attn"][l]), ("mlp", l, donor_cache["mlp"][l])],
                all_positions,
            ),
            id_clean, id_corr, ld_clean, ld_corr, mode,
        )
        s_resid = score_effect(
            patch_modules(model, base_idx, [("resid", l, donor_cache["resid"][l])], all_positions),
            id_clean, id_corr, ld_clean, ld_corr, mode,
        )
        rows.append((s_attn, s_mlp, s_both, s_resid))

    # Path-isolated direct contributions (freeze the complementary sub-layers at base_cache!)
    pure_attn_patches = (
        [("attn", l, donor_cache["attn"][l]) for l in range(n_layer)]
        + [("mlp", l, base_cache["mlp"][l]) for l in range(n_layer)]
    )
    pure_mlp_patches = (
        [("mlp", l, donor_cache["mlp"][l]) for l in range(n_layer)]
        + [("attn", l, base_cache["attn"][l]) for l in range(n_layer)]
    )
    direct_attn = score_effect(
        patch_modules(model, base_idx, pure_attn_patches, all_positions=False),
        id_clean, id_corr, ld_clean, ld_corr, mode,
    )
    direct_mlp = score_effect(
        patch_modules(model, base_idx, pure_mlp_patches, all_positions=False),
        id_clean, id_corr, ld_clean, ld_corr, mode,
    )

    print(f"\n{task['name']}     {task['desc']}     T = {clean_ids.shape[1]}")
    print(f"  Baseline logit diff ('{task['clean_tok']}' - '{task['corr_tok']}'):   clean = {ld_clean:+.2f}     corrupted = {ld_corr:+.2f}")
    print("-" * 82)
    print(f"  {'Layer':<10}{'Attn':>10}{'MLP':>14}{'Attn+MLP':>16}{'Resid Stream':>20}")
    for l, (sa, sm, sb, sr) in enumerate(rows):
        print(f"  L{l:<9}{fmt_pct(sa):>10}{fmt_pct(sm):>14}{fmt_pct(sb):>16}{fmt_pct(sr):>20}")

    print(f"\n  Direct residual path (t=-1):   Pure Attn (MLPs frozen) = {fmt_pct(direct_attn)}     Pure MLP (Attns frozen) = {fmt_pct(direct_mlp)}")
    return rows, direct_attn, direct_mlp


def run_mode(model: GPT, gptconf: GPTConfig, tokenizer: CIFTokenizer, tasks: list[dict], mode: str, all_positions: bool, device: str):
    """Runs all 5 tasks for one patching direction and prints a global summary."""
    scope = "all token positions" if all_positions else "final token (t=-1)"
    direction = "clean -> corrupted (Recovery %)" if mode == "denoising" else "corrupted -> clean (Drop %)"

    print("\n" + "=" * 82)
    print(f"ATTN vs. MLP PATCHING   mode = {mode.upper()}   {direction}   scope = {scope}")
    print("=" * 82)

    all_rows = []
    direct_summary = []
    for task in tasks:
        rows, direct_attn, direct_mlp = evaluate_task(model, gptconf, tokenizer, task, mode, all_positions, device)
        all_rows.append(rows)
        direct_summary.append((task["name"].split(":")[0], direct_attn, direct_mlp))

    n_layer = gptconf.n_layer
    print("\n" + "=" * 82)
    print(f"GLOBAL SUMMARY ACROSS ALL {len(tasks)} TASKS ({mode.upper()}, {scope})")
    print("=" * 82)
    print(f"  {'Layer':<10}{'Mean |Attn|':>12}{'Mean |MLP|':>14}{'Mean |A+M|':>16}{'Mean Resid':>18}")
    for l in range(n_layer):
        ma = sum(abs(r[l][0]) for r in all_rows) / len(all_rows)
        mm = sum(abs(r[l][1]) for r in all_rows) / len(all_rows)
        mb = sum(abs(r[l][2]) for r in all_rows) / len(all_rows)
        mr = sum(r[l][3] for r in all_rows) / len(all_rows)
        print(f"  L{l:<9}{fmt_pct(ma, False):>12}{fmt_pct(mm, False):>14}{fmt_pct(mb, False):>16}{fmt_pct(mr, True):>18}")

    print("\n  Direct Path Decomposition at Final Token (MLPs frozen vs. Attns frozen):")
    print(f"  {'Task':<14}{'Pure Direct Attn':>20}{'Pure Direct MLP':>22}")
    for tname, da, dm in direct_summary:
        print(f"  {tname:<14}{fmt_pct(da):>20}{fmt_pct(dm):>22}")


def main():
    parser = argparse.ArgumentParser(description="Layer-wise Attention vs. MLP activation patching on CrystaLLM-small.")
    parser.add_argument("--mode", choices=["denoising", "noising", "both"], default="denoising")
    parser.add_argument("--all-positions", action="store_true", help="Patch all token positions instead of final token only.")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    model, gptconf = load_crystallm(device)
    tokenizer = CIFTokenizer()
    tasks = build_tasks()

    modes = ["denoising", "noising"] if args.mode == "both" else [args.mode]
    for mode in modes:
        run_mode(model, gptconf, tokenizer, tasks, mode, args.all_positions, device)


if __name__ == "__main__":
    main()
