"""
Full-model Activation Patching across all 64 attention heads (8 layers x 8 heads) of CrystaLLM-small.

Purpose:
    Tests the causal importance of every attention head in the model without
    restricting to specific layers or hypotheses. Runs activation patching on
    5 length-matched clean/corrupted pairs spanning chemistry, space-group
    symmetry, and in-context lattice copying, then prints clean 8x8 recovery
    matrices per task plus a global 64-head summary.

Usage:
    python activation_patching_all_heads.py                    # Denoising (clean -> corrupted), all positions
    python activation_patching_all_heads.py --mode noising     # Noising (corrupted -> clean)
    python activation_patching_all_heads.py --mode both        # Run both directions
    python activation_patching_all_heads.py --last-token-only  # Patch only the final token position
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
    """Defines 5 diverse, length-matched clean/corrupted pairs across the general model."""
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
def capture_head_outputs(model: GPT, gptconf: GPTConfig, idx: torch.Tensor):
    """Runs a forward pass and records every head's pre-c_proj output: [1, T, n_head, head_dim]."""
    n_head = gptconf.n_head
    head_dim = gptconf.n_embd // n_head
    cache = {}
    handles = []

    for l, block in enumerate(model.transformer.h):
        def make_hook(layer_idx):
            def pre_hook(mod, inputs):
                x = inputs[0].detach().clone()
                b, t, c = x.shape
                cache[layer_idx] = x.view(b, t, n_head, head_dim)
            return pre_hook
        handles.append(block.attn.c_proj.register_forward_pre_hook(make_hook(l)))

    try:
        logits, _ = model(idx)
    finally:
        for h in handles:
            h.remove()

    return logits[0, -1, :], cache


@torch.no_grad()
def patch_single_head(
    model: GPT,
    gptconf: GPTConfig,
    base_idx: torch.Tensor,
    donor_cache: dict[int, torch.Tensor],
    layer_idx: int,
    head_idx: int,
    last_token_only: bool,
) -> torch.Tensor:
    """Replaces one head's output in base_idx with donor_cache and returns final-position logits."""
    n_head = gptconf.n_head
    head_dim = gptconf.n_embd // n_head

    def pre_hook(mod, inputs):
        x = inputs[0].clone()
        b, t, c = x.shape
        x_heads = x.view(b, t, n_head, head_dim)
        if last_token_only:
            x_heads[:, -1, head_idx, :] = donor_cache[layer_idx][:, -1, head_idx, :]
        else:
            x_heads[:, :, head_idx, :] = donor_cache[layer_idx][:, :, head_idx, :]
        return (x_heads.view(b, t, c),)

    handle = model.transformer.h[layer_idx].attn.c_proj.register_forward_pre_hook(pre_hook)
    try:
        logits, _ = model(base_idx)
    finally:
        handle.remove()

    return logits[0, -1, :]


def scan_all_heads(
    model: GPT,
    gptconf: GPTConfig,
    tokenizer: CIFTokenizer,
    task: dict,
    mode: str,
    last_token_only: bool,
    device: str,
):
    """Scans all n_layer x n_head heads and returns the recovery/effect matrix (%)."""
    clean_ids = encode_prompt(tokenizer, task["clean_prompt"], device)
    corr_ids = encode_prompt(tokenizer, task["corr_prompt"], device)
    assert clean_ids.shape == corr_ids.shape, (
        f"Length mismatch in {task['name']}: clean={clean_ids.shape[1]}, corr={corr_ids.shape[1]}"
    )

    id_clean = tokenizer.encode([task["clean_tok"]])[0]
    id_corr = tokenizer.encode([task["corr_tok"]])[0]

    clean_logits, clean_cache = capture_head_outputs(model, gptconf, clean_ids)
    corr_logits, corr_cache = capture_head_outputs(model, gptconf, corr_ids)

    ld_clean = (clean_logits[id_clean] - clean_logits[id_corr]).item()
    ld_corr = (corr_logits[id_clean] - corr_logits[id_corr]).item()
    total_gap = ld_clean - ld_corr
    assert abs(total_gap) > 1e-4, f"Zero baseline gap in {task['name']}"

    n_layer, n_head = gptconf.n_layer, gptconf.n_head
    matrix = torch.zeros((n_layer, n_head), dtype=torch.float32)

    for l in range(n_layer):
        for h in range(n_head):
            if mode == "denoising":
                patched = patch_single_head(model, gptconf, corr_ids, clean_cache, l, h, last_token_only)
                ld_patched = (patched[id_clean] - patched[id_corr]).item()
                score = ((ld_patched - ld_corr) / total_gap) * 100.0
            else:
                patched = patch_single_head(model, gptconf, clean_ids, corr_cache, l, h, last_token_only)
                ld_patched = (patched[id_clean] - patched[id_corr]).item()
                # Positive score = corrupting this head drops logit diff toward corrupted baseline
                score = ((ld_clean - ld_patched) / total_gap) * 100.0
            matrix[l, h] = score

    return matrix, ld_clean, ld_corr, clean_ids.shape[1]


def fmt_pct(val: float, signed: bool = True) -> str:
    """Formats percentage cleanly without '-0.0' artifacts."""
    if abs(val) < 0.05:
        val = 0.0
    return f"{val:+6.1f}" if signed else f"{val:6.1f}"


def print_matrix(matrix: torch.Tensor, signed: bool = True):
    """Prints an 8x8 head matrix with wide spacing and no vertical bars."""
    n_layer, n_head = matrix.shape
    header = "        " + "  ".join(f"{'H' + str(h):>6}" for h in range(n_head))
    print(header)
    for l in range(n_layer):
        row = "  ".join(fmt_pct(matrix[l, h].item(), signed=signed) for h in range(n_head))
        print(f"  L{l}    {row}")


def print_top_heads(matrix: torch.Tensor, k: int = 6, signed: bool = True):
    """Prints the top-k heads ranked by absolute magnitude (or value for unsigned summary)."""
    n_layer, n_head = matrix.shape
    items = [(matrix[l, h].item(), l, h) for l in range(n_layer) for h in range(n_head)]
    items.sort(key=lambda x: abs(x[0]) if signed else x[0], reverse=True)
    parts = [
        f"L{l}.H{h} ({val:+.1f}%)" if signed else f"L{l}.H{h} ({val:.1f}%)"
        for val, l, h in items[:k]
    ]
    print("  Top heads:   " + "    ".join(parts))


def run_mode(model: GPT, gptconf: GPTConfig, tokenizer: CIFTokenizer, tasks: list[dict], mode: str, last_token_only: bool, device: str):
    """Runs all tasks for one patching direction and prints individual + global matrices."""
    scope = "last token only" if last_token_only else "all token positions"
    direction = "clean -> corrupted (Recovery %)" if mode == "denoising" else "corrupted -> clean (Drop %)"

    print("\n" + "=" * 86)
    print(f"ACTIVATION PATCHING   mode = {mode.upper()}   direction = {direction}   scope = {scope}")
    print("=" * 86)

    all_matrices = []
    for task in tasks:
        mat, ld_clean, ld_corr, seq_len = scan_all_heads(
            model, gptconf, tokenizer, task, mode, last_token_only, device
        )
        all_matrices.append(mat)

        print(f"\n{task['name']}     {task['desc']}     T = {seq_len}")
        print(f"  Baseline logit diff ('{task['clean_tok']}' - '{task['corr_tok']}'):   clean = {ld_clean:+.2f}     corrupted = {ld_corr:+.2f}")
        print("-" * 86)
        print_matrix(mat, signed=True)
        print_top_heads(mat, k=6, signed=True)

    # Global 64-head importance across all 5 tasks
    mean_abs = torch.stack([m.abs() for m in all_matrices], dim=0).mean(dim=0)
    max_abs = torch.stack([m.abs() for m in all_matrices], dim=0).max(dim=0).values

    print("\n" + "=" * 86)
    print(f"GLOBAL SUMMARY ACROSS ALL {len(tasks)} TASKS   Mean |Effect %| per Head ({mode.upper()})")
    print("=" * 86)
    print_matrix(mean_abs, signed=False)
    print_top_heads(mean_abs, k=8, signed=False)

    print("\nPeak |Effect %| across tasks (highlights task-specialized heads):")
    print_top_heads(max_abs, k=8, signed=False)


def main():
    parser = argparse.ArgumentParser(description="Full 64-head activation patching on CrystaLLM-small.")
    parser.add_argument("--mode", choices=["denoising", "noising", "both"], default="denoising")
    parser.add_argument("--last-token-only", action="store_true", help="Patch only the final token position.")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    model, gptconf = load_crystallm(device)
    tokenizer = CIFTokenizer()
    tasks = build_tasks()

    modes = ["denoising", "noising"] if args.mode == "both" else [args.mode]
    for mode in modes:
        run_mode(model, gptconf, tokenizer, tasks, mode, args.last_token_only, device)


if __name__ == "__main__":
    main()
