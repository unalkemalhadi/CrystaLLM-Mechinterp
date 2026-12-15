"""
Tuned Lens (Belrose et al., 2023) for CrystaLLM (small / 25M).

Purpose:
    Learns per-layer affine translators T_l(h) = h + A_l h + b_l on a general,
    unbiased sample of Materials Project (mp_20) CIFs across all token positions,
    caches the trained weights to disk, and compares RAW vs. TUNED Logit Lens
    probability distributions at the `_cell_length_a ` position on 6 held-out
    compounds (3 rock-salts + 3 cubic perovskites).

Usage:
    python logit_lens_2-2.py            # Load cached translators if available
    python logit_lens_2-2.py --retrain  # Force retraining from scratch
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pymatgen.core import Composition
from pymatgen.io.cif import CifWriter, Structure

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from crystallm import (
    CIFTokenizer,
    GPT,
    GPTConfig,
    add_atomic_props_block,
    extract_formula_units,
    get_atomic_props_block_for_formula,
    replace_data_formula_with_nonreduced_formula,
    round_numbers,
    semisymmetrize_cif,
)

# --- Configuration ---
SEED = 42
N_TRAIN_CIFS = 500
N_VAL_CIFS = 75
MAX_TOKENS_PER_CIF = 256
BATCH_SIZE = 2048
MAX_EPOCHS = 25
PATIENCE = 4
LR = 1e-3
WEIGHT_DECAY = 1e-2

CACHE_PATH = Path(__file__).resolve().parent / "tuned_lens_small.pt"
CKPT_PATH = ROOT_DIR / "crystallm_v1_small" / "ckpt.pt"
MP20_TRAIN_CSV = ROOT_DIR / "resources" / "benchmarks" / "mp_20" / "train.csv"
MP20_VAL_CSV = ROOT_DIR / "resources" / "benchmarks" / "mp_20" / "val.csv"

# 6 held-out test compounds (3 non-perovskites + 3 cubic perovskites)
TEST_COMPOUNDS = [
    ("NaCl",   "Na4Cl4", "Fm-3m", 5.64),
    ("KBr",    "K4Br4",  "Fm-3m", 6.60),
    ("MgO",    "Mg4O4",  "Fm-3m", 4.21),
    ("BaTiO3", "BaTiO3", "Pm-3m", 4.00),
    ("SrTiO3", "SrTiO3", "Pm-3m", 3.91),
    ("BaZrO3", "BaZrO3", "Pm-3m", 4.20),
]

# Strict polymorph exclusion by reduced chemical formula
EXCLUDED_REDUCED_FORMULAS = {
    Composition(formula).reduced_formula for _, formula, _, _ in TEST_COMPOUNDS
}


class TunedTranslator(nn.Module):
    """Zero-initialized residual affine map: T_l(h) = h + A_l h + b_l."""

    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.linear(h)


def load_crystallm(device: str):
    """Loads frozen CrystaLLM-small in deterministic eval mode."""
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


def build_official_test_prompt(formula: str, space_group: str) -> str:
    """Builds an in-distribution CrystaLLM prompt ending right after `_cell_length_a `."""
    comp_str = Composition(formula).formula.replace(" ", "")
    atom_block = get_atomic_props_block_for_formula(comp_str)
    text = f"data_{comp_str}\n{atom_block}\n_symmetry_space_group_name_H-M {space_group}\n"
    text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
    return text + "_cell_length_a "


def preprocess_mp20_cif(raw_cif: str) -> str | None:
    """Applies CrystaLLM's official CIF preprocessing (matches bin/prepare_csv_benchmark + preprocess)."""
    try:
        struct = Structure.from_str(raw_cif, fmt="cif")
        if struct.composition.reduced_formula in EXCLUDED_REDUCED_FORMULAS:
            return None
        cif = str(CifWriter(struct=struct, symprec=0.1))
        if extract_formula_units(cif) == 0:
            return None
        cif = replace_data_formula_with_nonreduced_formula(cif)
        cif = semisymmetrize_cif(cif)
        cif = add_atomic_props_block(cif, oxi=False)
        cif = round_numbers(cif, decimal_places=4)
        lines = [
            ln.strip()
            for ln in cif.splitlines()
            if ln.strip() and not ln.strip().startswith("#") and "pymatgen" not in ln
        ]
        return "\n".join(lines) + "\n"
    except Exception:
        return None


def sample_tokenized_cifs(csv_path: Path, target_count: int, tokenizer: CIFTokenizer, seed: int) -> list[list[int]]:
    """Randomly samples and preprocesses general CIFs from mp_20, strictly excluding test polymorphs."""
    df = pd.read_csv(csv_path, usecols=["pretty_formula", "cif"])
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    sequences = []
    for _, row in df.iterrows():
        if len(sequences) >= target_count:
            break
        try:
            if Composition(str(row["pretty_formula"])).reduced_formula in EXCLUDED_REDUCED_FORMULAS:
                continue
        except Exception:
            continue

        cif = preprocess_mp20_cif(row["cif"])
        if cif is None:
            continue
        tokens = tokenizer.tokenize_cif(cif)
        if "<unk>" in tokens or len(tokens) < 32:
            continue
        sequences.append(tokenizer.encode(tokens[:MAX_TOKENS_PER_CIF]))

    return sequences


@torch.no_grad()
def collect_all_position_residuals(model: GPT, sequences: list[list[int]], device: str):
    """Collects per-layer residual states (float16 on CPU) and L7 target probs across all token positions."""
    n_layers = len(model.transformer.h)
    per_layer = {l: [] for l in range(n_layers - 1)}
    target_probs = []

    for token_ids in sequences:
        idx = torch.tensor([token_ids], dtype=torch.long, device=device)
        cache = {}
        handles = []
        for l, block in enumerate(model.transformer.h):
            def make_hook(layer_idx):
                def fn(mod, inp, out):
                    cache[layer_idx] = out[0].detach().clone()  # [T, d_model]
                return fn
            handles.append(block.register_forward_hook(make_hook(l)))

        try:
            _ = model(idx)
            for l in range(n_layers - 1):
                per_layer[l].append(cache[l].half().cpu())
            final_logits = model.lm_head(model.transformer.ln_f(cache[n_layers - 1]))
            target_probs.append(F.softmax(final_logits, dim=-1).half().cpu())
        finally:
            for h in handles:
                h.remove()

    h_dict = {l: torch.cat(per_layer[l], dim=0) for l in range(n_layers - 1)}
    p_target = torch.cat(target_probs, dim=0)
    return h_dict, p_target


@torch.no_grad()
def compute_batched_kl(
    model: GPT,
    translator: nn.Module | None,
    h_cpu: torch.Tensor,
    p_cpu: torch.Tensor,
    device: str,
) -> float:
    """Computes exact mean KL(P_L7 || P_l) over a dataset in mini-batches."""
    total_kl = 0.0
    n = h_cpu.shape[0]
    for start in range(0, n, BATCH_SIZE):
        h_b = h_cpu[start:start + BATCH_SIZE].to(device=device, dtype=torch.float32)
        p_b = p_cpu[start:start + BATCH_SIZE].to(device=device, dtype=torch.float32)
        if translator is not None:
            h_b = translator(h_b)
        logits = model.lm_head(model.transformer.ln_f(h_b))
        kl = F.kl_div(F.log_softmax(logits, dim=-1), p_b, reduction="sum").item()
        total_kl += kl
    return total_kl / n


def train_and_save_translators(model: GPT, gptconf: GPTConfig, tokenizer: CIFTokenizer, device: str):
    """Trains Tuned Lens translators on general mp_20 CIFs (all token positions) and saves cache."""
    print(f"Sampling {N_TRAIN_CIFS} train + {N_VAL_CIFS} val CIFs from mp_20 (excluding all test polymorphs)...")
    train_seqs = sample_tokenized_cifs(MP20_TRAIN_CSV, N_TRAIN_CIFS, tokenizer, seed=SEED)
    val_seqs = sample_tokenized_cifs(MP20_VAL_CSV, N_VAL_CIFS, tokenizer, seed=SEED + 1)

    print("Collecting residual streams across all token positions...")
    h_train, p_train = collect_all_position_residuals(model, train_seqs, device)
    h_val, p_val = collect_all_position_residuals(model, val_seqs, device)
    n_train_tokens = p_train.shape[0]
    n_val_tokens = p_val.shape[0]
    print(f"Collected {n_train_tokens:,} train tokens and {n_val_tokens:,} val tokens.")

    n_layers = len(model.transformer.h)
    translators = {}
    val_kl_summary = {}

    print("\nTraining per-layer Tuned Lens translators...")
    for l in range(n_layers - 1):
        raw_val_kl = compute_batched_kl(model, None, h_val[l], p_val, device)
        trans = TunedTranslator(gptconf.n_embd).to(device)
        opt = torch.optim.AdamW(trans.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        best_val_kl = raw_val_kl
        best_state = {k: v.detach().cpu().clone() for k, v in trans.state_dict().items()}
        stale_epochs = 0

        gen = torch.Generator().manual_seed(SEED + l)
        for _ in range(MAX_EPOCHS):
            trans.train()
            perm = torch.randperm(n_train_tokens, generator=gen)
            for start in range(0, n_train_tokens, BATCH_SIZE):
                idx_b = perm[start:start + BATCH_SIZE]
                h_b = h_train[l][idx_b].to(device=device, dtype=torch.float32)
                p_b = p_train[idx_b].to(device=device, dtype=torch.float32)

                opt.zero_grad()
                logits = model.lm_head(model.transformer.ln_f(trans(h_b)))
                loss = F.kl_div(F.log_softmax(logits, dim=-1), p_b, reduction="batchmean")
                loss.backward()
                opt.step()

            trans.eval()
            val_kl = compute_batched_kl(model, trans, h_val[l], p_val, device)
            if val_kl < best_val_kl - 1e-4:
                best_val_kl = val_kl
                best_state = {k: v.detach().cpu().clone() for k, v in trans.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= PATIENCE:
                    break

        trans.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        trans.eval()
        translators[l] = trans
        val_kl_summary[l] = (raw_val_kl, best_val_kl)
        print(f"  L{l}   val KL: {raw_val_kl:5.2f} -> {best_val_kl:5.2f}")

    meta = {
        "n_train_cifs": len(train_seqs),
        "n_val_cifs": len(val_seqs),
        "n_train_tokens": n_train_tokens,
        "n_val_tokens": n_val_tokens,
        "val_kl": val_kl_summary,
        "excluded_formulas": sorted(EXCLUDED_REDUCED_FORMULAS),
        "seed": SEED,
    }
    torch.save(
        {
            "state_dicts": {l: translators[l].cpu().state_dict() for l in range(n_layers - 1)},
            "meta": meta,
        },
        CACHE_PATH,
    )
    for l in range(n_layers - 1):
        translators[l].to(device).eval()

    print(f"Saved Tuned Lens weights to: {CACHE_PATH.name}\n")
    return translators, meta


def load_cached_translators(gptconf: GPTConfig, device: str):
    """Loads previously trained Tuned Lens translators from disk."""
    saved = torch.load(CACHE_PATH, map_location=device, weights_only=False)
    translators = {}
    for l, sd in saved["state_dicts"].items():
        trans = TunedTranslator(gptconf.n_embd).to(device)
        trans.load_state_dict(sd)
        trans.eval()
        translators[int(l)] = trans
    return translators, saved["meta"]


def format_top2(probs: torch.Tensor, tokenizer: CIFTokenizer) -> str:
    """Formats the top-2 probability distribution cleanly without vertical dividers."""
    top_p, top_i = torch.topk(probs, 2)
    t1 = repr(tokenizer.decode([top_i[0].item()]))
    t2 = repr(tokenizer.decode([top_i[1].item()]))
    return f"{t1:<8} {top_p[0].item() * 100:5.1f}%    {t2:<8} {top_p[1].item() * 100:5.1f}%"


@torch.no_grad()
def evaluate_compound(
    model: GPT,
    gptconf: GPTConfig,
    tokenizer: CIFTokenizer,
    translators: dict[int, nn.Module],
    name: str,
    formula: str,
    space_group: str,
    true_a: float,
    device: str,
):
    """Compares RAW vs. TUNED probability distributions at `_cell_length_a `."""
    prompt = build_official_test_prompt(formula, space_group)
    tokens = tokenizer.tokenize_cif(prompt)
    assert "<unk>" not in tokens, f"Unexpected <unk> token in {name}: {tokens}"
    idx = torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)

    # Greedy prediction of full `_cell_length_a`
    curr = idx.clone()
    for _ in range(8):
        lg, _ = model(curr[:, -gptconf.block_size:])
        curr = torch.cat([curr, torch.argmax(lg[0, -1, :]).view(1, 1)], dim=1)
    pred_a = tokenizer.decode(curr[0].tolist()).split("_cell_length_a ")[-1].split("\n")[0].strip()

    # Collect last-token residual stream for each layer
    n_layers = len(model.transformer.h)
    cache = {}
    handles = []
    for l, block in enumerate(model.transformer.h):
        def make_hook(layer_idx):
            def fn(mod, inp, out):
                cache[layer_idx] = out[:, -1, :].detach().clone().float()  # [1, d_model]
            return fn
        handles.append(block.register_forward_hook(make_hook(l)))

    try:
        _ = model(idx)
    finally:
        for h in handles:
            h.remove()

    final_logits = model.lm_head(model.transformer.ln_f(cache[n_layers - 1]))[0]
    p_final = F.softmax(final_logits, dim=-1)

    print(f"\n{name} ({space_group})     true a = {true_a:.2f}     pred a = {pred_a}     T = {len(tokens)}")
    print("-" * 102)
    print(f"  {'Layer':<8}{'RAW Distribution':<38}{'TUNED Distribution':<38}{'KL (raw -> tuned)'}")

    for l in range(n_layers):
        h_l = cache[l]

        raw_logits = model.lm_head(model.transformer.ln_f(h_l))[0]
        raw_probs = F.softmax(raw_logits, dim=-1)
        raw_kl = max(0.0, F.kl_div(F.log_softmax(raw_logits, dim=-1), p_final, reduction="sum").item())

        h_tuned = translators[l](h_l) if l < n_layers - 1 else h_l
        tuned_logits = model.lm_head(model.transformer.ln_f(h_tuned))[0]
        tuned_probs = F.softmax(tuned_logits, dim=-1)
        tuned_kl = max(0.0, F.kl_div(F.log_softmax(tuned_logits, dim=-1), p_final, reduction="sum").item())

        raw_str = format_top2(raw_probs, tokenizer)
        tuned_str = format_top2(tuned_probs, tokenizer)
        print(f"  L{l:<7}{raw_str:<38}{tuned_str:<38}{raw_kl:5.2f} -> {tuned_kl:5.2f}")


def main():
    parser = argparse.ArgumentParser(description="RAW vs. TUNED Logit Lens on 6 held-out crystals.")
    parser.add_argument("--retrain", action="store_true", help="Ignore cache and retrain Tuned Lens.")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    model, gptconf = load_crystallm(device)
    tokenizer = CIFTokenizer()

    if CACHE_PATH.exists() and not args.retrain:
        translators, meta = load_cached_translators(gptconf, device)
        print(
            f"Loaded cached Tuned Lens ({CACHE_PATH.name}): "
            f"{meta['n_train_cifs']} mp_20 CIFs, {meta['n_train_tokens']:,} train tokens, "
            f"excluded={meta['excluded_formulas']}"
        )
    else:
        translators, meta = train_and_save_translators(model, gptconf, tokenizer, device)

    val_summary = "   ".join(f"L{l} {r:.2f}->{t:.2f}" for l, (r, t) in sorted(meta["val_kl"].items()))
    print(f"Validation KL (all positions):  {val_summary}")

    for name, formula, sg, true_a in TEST_COMPOUNDS:
        evaluate_compound(model, gptconf, tokenizer, translators, name, formula, sg, true_a, device)


if __name__ == "__main__":
    main()
