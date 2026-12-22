"""
Shared utilities for comparing CrystaLLM-small (25M, 8L) and CrystaLLM-large (200M, 16L).

Purpose:
    Provides deterministic model loading (eval mode with dropout strictly disabled),
    official 4-decimal CrystaLLM prompt builders, the standard 20-crystal benchmark,
    the 5 length-matched activation patching tasks, and a cached unbiased mp_20
    Tuned Lens trainer/loader for both model scales.
"""

from __future__ import annotations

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

DIR_200M = Path(__file__).resolve().parent
KEMAL_DIR = DIR_200M.parent
ROOT_DIR = KEMAL_DIR.parent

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

SEED = 42

CKPT_PATHS = {
    "small": ROOT_DIR / "crystallm_v1_small" / "ckpt.pt",
    "large": ROOT_DIR / "crystallm_v1_large" / "ckpt.pt",
}

TUNED_LENS_PATHS = {
    "small": KEMAL_DIR / "tuned_lens_small.pt",
    "large": DIR_200M / "tuned_lens_large.pt",
}

MP20_TRAIN_CSV = ROOT_DIR / "resources" / "benchmarks" / "mp_20" / "train.csv"
MP20_VAL_CSV = ROOT_DIR / "resources" / "benchmarks" / "mp_20" / "val.csv"

# 20 naturally occurring crystals (5 families x 4 compounds) used in 25M ablation
CRYSTALS_20 = [
    ("Rock-salt",      "LiF",     "Li4F4",     "Fm-3m", 4.03),
    ("Rock-salt",      "MgO",     "Mg4O4",     "Fm-3m", 4.21),
    ("Rock-salt",      "NaCl",    "Na4Cl4",    "Fm-3m", 5.64),
    ("Rock-salt",      "KBr",     "K4Br4",     "Fm-3m", 6.60),
    ("Oxide-Perov",    "MgSiO3",  "Mg1Si1O3",  "Pm-3m", 3.45),
    ("Oxide-Perov",    "SrTiO3",  "Sr1Ti1O3",  "Pm-3m", 3.91),
    ("Oxide-Perov",    "BaTiO3",  "Ba1Ti1O3",  "Pm-3m", 4.00),
    ("Oxide-Perov",    "BaZrO3",  "Ba1Zr1O3",  "Pm-3m", 4.20),
    ("Halide-Perov",   "CsPbCl3", "Cs1Pb1Cl3", "Pm-3m", 5.60),
    ("Halide-Perov",   "CsPbBr3", "Cs1Pb1Br3", "Pm-3m", 5.87),
    ("Halide-Perov",   "CsSnI3",  "Cs1Sn1I3",  "Pm-3m", 6.22),
    ("Halide-Perov",   "CsPbI3",  "Cs1Pb1I3",  "Pm-3m", 6.29),
    ("B2 / Intermet.", "CuZn",    "Cu1Zn1",    "Pm-3m", 2.95),
    ("B2 / Intermet.", "Ni3Al",   "Ni3Al1",    "Pm-3m", 3.57),
    ("B2 / Intermet.", "Cu3Au",   "Cu3Au1",    "Pm-3m", 3.75),
    ("B2 / Intermet.", "CsCl",    "Cs1Cl1",    "Pm-3m", 4.12),
    ("Other FCC",      "Cu",      "Cu4",       "Fm-3m", 3.61),
    ("Other FCC",      "Al",      "Al4",       "Fm-3m", 4.05),
    ("Other FCC",      "CaF2",    "Ca4F8",     "Fm-3m", 5.46),
    ("Other FCC",      "Cu2MnAl", "Cu8Mn4Al4", "Fm-3m", 5.95),
]

# 6 held-out compounds matching logit_lens_2-2.py
TEST_COMPOUNDS_6 = [
    ("NaCl",   "Na4Cl4", "Fm-3m", 5.64),
    ("KBr",    "K4Br4",  "Fm-3m", 6.60),
    ("MgO",    "Mg4O4",  "Fm-3m", 4.21),
    ("BaTiO3", "BaTiO3", "Pm-3m", 4.00),
    ("SrTiO3", "SrTiO3", "Pm-3m", 3.91),
    ("BaZrO3", "BaZrO3", "Pm-3m", 4.20),
]

# Exclude all 20 benchmark crystal polymorphs when training the 200M Tuned Lens
EXCLUDED_REDUCED_FORMULAS = {
    Composition(formula).reduced_formula for _, _, formula, _, _ in CRYSTALS_20
}

VALID_FLOAT_RE = re.compile(r"^\d{1,2}\.\d{3,4}$")


def get_device() -> str:
    """Selects Apple Silicon MPS if available, otherwise CUDA or CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(size: str = "large", device: str | None = None):
    """Loads frozen CrystaLLM ('small' = 25M or 'large' = 200M) with dropout=0.0."""
    if size not in CKPT_PATHS:
        raise ValueError(f"Unknown model size '{size}'. Expected 'small' or 'large'.")
    device = device or get_device()
    checkpoint = torch.load(CKPT_PATHS[size], map_location="cpu", weights_only=False)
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

    return model, gptconf, device


def build_official_prompt(formula: str, space_group: str, suffix: str = "_cell_length_a ") -> str:
    """Builds an official in-distribution 4-decimal CrystaLLM prompt."""
    comp_str = Composition(formula).formula.replace(" ", "")
    atom_block = get_atomic_props_block_for_formula(comp_str)
    text = f"data_{comp_str}\n{atom_block}\n_symmetry_space_group_name_H-M {space_group}\n"
    text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
    return text + suffix


def encode_prompt(tokenizer: CIFTokenizer, prompt: str, device: str) -> torch.Tensor:
    """Tokenizes and encodes a prompt, asserting zero <unk> tokens."""
    tokens = tokenizer.tokenize_cif(prompt)
    assert "<unk>" not in tokens, f"Unexpected <unk> token in prompt: {tokens}"
    return torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)


def build_patching_tasks() -> list[dict]:
    """Returns the same 5 length-matched tasks used in activation_patching_attn_vs_mlp.py."""
    return [
        {
            "id": "task1",
            "short": "Rock-Salt Chem",
            "name": "Task 1: Rock-Salt Chemistry (Fm-3m)",
            "desc": "K4Br4 vs Mg4O4",
            "clean_prompt": build_official_prompt("K4Br4", "Fm-3m"),
            "corr_prompt": build_official_prompt("Mg4O4", "Fm-3m"),
            "clean_tok": "6",
            "corr_tok": "4",
        },
        {
            "id": "task2",
            "short": "Oxide Perov Chem",
            "name": "Task 2: Oxide Perovskite Chemistry (Pm-3m)",
            "desc": "BaZrO3 vs SrTiO3",
            "clean_prompt": build_official_prompt("BaZrO3", "Pm-3m"),
            "corr_prompt": build_official_prompt("SrTiO3", "Pm-3m"),
            "clean_tok": "4",
            "corr_tok": "3",
        },
        {
            "id": "task3",
            "short": "Halide vs Silicate",
            "name": "Task 3: Halide vs Silicate Perovskite (Pm-3m)",
            "desc": "CsPbI3 vs MgSiO3",
            "clean_prompt": build_official_prompt("CsPbI3", "Pm-3m"),
            "corr_prompt": build_official_prompt("MgSiO3", "Pm-3m"),
            "clean_tok": "6",
            "corr_tok": "3",
        },
        {
            "id": "task4",
            "short": "Space-Group Switch",
            "name": "Task 4: Space-Group Switch (Same Formula BaTiO3)",
            "desc": "Fm-3m vs Pm-3m",
            "clean_prompt": build_official_prompt("BaTiO3", "Fm-3m"),
            "corr_prompt": build_official_prompt("BaTiO3", "Pm-3m"),
            "clean_tok": "5",
            "corr_tok": "3",
        },
        {
            "id": "task5",
            "short": "In-Context Copying",
            "name": "Task 5: In-Context Lattice Copying (a -> b, BaTiO3 Pm-3m)",
            "desc": "a=5.1234 vs a=3.1234",
            "clean_prompt": build_official_prompt("BaTiO3", "Pm-3m", "_cell_length_a 5.1234\n_cell_length_b "),
            "corr_prompt": build_official_prompt("BaTiO3", "Pm-3m", "_cell_length_a 3.1234\n_cell_length_b "),
            "clean_tok": "5",
            "corr_tok": "3",
        },
    ]


class TunedTranslator(nn.Module):
    """Zero-initialized residual affine map: T_l(h) = h + A_l h + b_l."""

    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.linear(h)


def _preprocess_mp20_cif(raw_cif: str) -> str | None:
    """Applies official CrystaLLM CIF preprocessing while excluding all benchmark polymorphs."""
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


def _sample_tokenized_cifs(
    csv_path: Path, target_count: int, tokenizer: CIFTokenizer, seed: int, max_tokens: int = 256
) -> list[list[int]]:
    """Randomly samples general mp_20 CIFs with strict polymorph exclusion."""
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
        cif = _preprocess_mp20_cif(row["cif"])
        if cif is None:
            continue
        tokens = tokenizer.tokenize_cif(cif)
        if "<unk>" in tokens or len(tokens) < 32:
            continue
        sequences.append(tokenizer.encode(tokens[:max_tokens]))
    return sequences


@torch.no_grad()
def _collect_residuals_batched(model: GPT, sequences: list[list[int]], device: str):
    """Collects per-layer residual states (float16 on CPU) and final-layer probs."""
    n_layers = len(model.transformer.h)
    per_layer = {l: [] for l in range(n_layers - 1)}
    target_probs = []

    for token_ids in sequences:
        idx = torch.tensor([token_ids], dtype=torch.long, device=device)
        cache = {}
        handles = []
        for l, block in enumerate(model.transformer.h):
            def make_hook(layer_idx: int):
                def fn(mod, inp, out):
                    cache[layer_idx] = out[0].detach().clone()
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
def _compute_kl(
    model: GPT,
    translator: nn.Module | None,
    h_cpu: torch.Tensor,
    p_cpu: torch.Tensor,
    device: str,
    batch_size: int = 2048,
) -> float:
    """Computes exact mean KL(P_final || P_l) in mini-batches."""
    total_kl = 0.0
    n = h_cpu.shape[0]
    for start in range(0, n, batch_size):
        h_b = h_cpu[start:start + batch_size].to(device=device, dtype=torch.float32)
        p_b = p_cpu[start:start + batch_size].to(device=device, dtype=torch.float32)
        if translator is not None:
            h_b = translator(h_b)
        logits = model.lm_head(model.transformer.ln_f(h_b))
        total_kl += F.kl_div(F.log_softmax(logits, dim=-1), p_b, reduction="sum").item()
    return total_kl / n


def load_or_train_tuned_lens(
    size: str,
    model: GPT,
    gptconf: GPTConfig,
    tokenizer: CIFTokenizer,
    device: str,
    retrain: bool = False,
    n_train_cifs: int = 350,
    n_val_cifs: int = 60,
):
    """Loads cached Tuned Lens translators or trains unbiased general mp_20 translators."""
    cache_path = TUNED_LENS_PATHS[size]
    n_layers = gptconf.n_layer

    if cache_path.exists() and not retrain:
        payload = torch.load(cache_path, map_location=device, weights_only=False)
        translators = {}
        for l in range(n_layers - 1):
            t = TunedTranslator(gptconf.n_embd).to(device)
            t.load_state_dict(payload["state_dicts"][l])
            t.eval()
            translators[l] = t
        return translators, payload["meta"]

    print(f"[{size.upper()}] Training unbiased mp_20 Tuned Lens ({n_train_cifs} train / {n_val_cifs} val CIFs)...")
    train_seqs = _sample_tokenized_cifs(MP20_TRAIN_CSV, n_train_cifs, tokenizer, seed=SEED)
    val_seqs = _sample_tokenized_cifs(MP20_VAL_CSV, n_val_cifs, tokenizer, seed=SEED + 1)

    h_train, p_train = _collect_residuals_batched(model, train_seqs, device)
    h_val, p_val = _collect_residuals_batched(model, val_seqs, device)
    n_train_tokens = p_train.shape[0]
    n_val_tokens = p_val.shape[0]
    print(f"[{size.upper()}] Collected {n_train_tokens:,} train tokens and {n_val_tokens:,} val tokens.")

    translators = {}
    val_kl = {}
    batch_size = 2048
    max_epochs = 20
    patience = 4

    for l in range(n_layers - 1):
        raw_kl = _compute_kl(model, None, h_val[l], p_val, device, batch_size)
        trans = TunedTranslator(gptconf.n_embd).to(device)
        opt = torch.optim.AdamW(trans.parameters(), lr=1e-3, weight_decay=1e-2)

        best_kl = raw_kl
        best_state = {k: v.detach().cpu().clone() for k, v in trans.state_dict().items()}
        stale = 0
        gen = torch.Generator().manual_seed(SEED + l)

        for _ in range(max_epochs):
            trans.train()
            perm = torch.randperm(n_train_tokens, generator=gen)
            for start in range(0, n_train_tokens, batch_size):
                b_idx = perm[start:start + batch_size]
                h_b = h_train[l][b_idx].to(device=device, dtype=torch.float32)
                p_b = p_train[b_idx].to(device=device, dtype=torch.float32)

                opt.zero_grad(set_to_none=True)
                logits = model.lm_head(model.transformer.ln_f(trans(h_b)))
                loss = F.kl_div(F.log_softmax(logits, dim=-1), p_b, reduction="batchmean")
                loss.backward()
                opt.step()

            trans.eval()
            cur_kl = _compute_kl(model, trans, h_val[l], p_val, device, batch_size)
            if cur_kl < best_kl - 1e-4:
                best_kl = cur_kl
                best_state = {k: v.detach().cpu().clone() for k, v in trans.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        trans.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        trans.eval()
        translators[l] = trans
        val_kl[l] = (raw_kl, best_kl)
        print(f"  L{l:<2d}   Val KL: {raw_kl:.2f} -> {best_kl:.2f}")

    meta = {
        "model_size": size,
        "n_layer": n_layers,
        "n_embd": gptconf.n_embd,
        "n_train_cifs": len(train_seqs),
        "n_val_cifs": len(val_seqs),
        "n_train_tokens": n_train_tokens,
        "n_val_tokens": n_val_tokens,
        "excluded_reduced_formulas": sorted(EXCLUDED_REDUCED_FORMULAS),
        "val_kl": val_kl,
    }
    payload = {
        "meta": meta,
        "state_dicts": {l: {k: v.detach().cpu() for k, v in t.state_dict().items()} for l, t in translators.items()},
    }
    torch.save(payload, cache_path)
    print(f"[{size.upper()}] Saved Tuned Lens cache to {cache_path}")
    return translators, meta
