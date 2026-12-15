"""
Sub-layer Linear Probing Sweep (Embed, Attn, MLP) across all 8 layers of CrystaLLM-small.

Purpose:
    Measures when crystallographic properties become linearly decodable at the
    `_cell_length_a ` prediction position across all 17 sub-layer stages
    (Embed, L0.attn, L0.out, ..., L7.attn, L7.out) using three controlled probes:
      1) General mp_20 continuous lattice constant `a` (Ridge regression, 400 train / 150 test)
      2) Pure-chemistry controlled Pm-3m `a` (exact same space group & T=93, 150 train / 60 test)
      3) 7-class crystal system classification on mp_20 (Logistic regression, 400 train / 150 test)
    Includes shuffled-target selectivity controls (Hewitt & Liang, 2019) to verify
    zero overfitting, and caches extracted activations to disk for fast re-runs.

Usage:
    python probing_layer_sweep.py              # Use cached activations if available
    python probing_layer_sweep.py --recompute  # Re-extract activations from scratch
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Composition
from pymatgen.io.cif import CifWriter, Structure
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    extract_numeric_property,
    replace_data_formula_with_nonreduced_formula,
    round_numbers,
    semisymmetrize_cif,
)

# --- Configuration ---
SEED = 42
N_GEN_TRAIN = 400
N_GEN_TEST = 150
N_PM3M_TRAIN = 150
N_PM3M_TEST = 60
PM3M_FIXED_LEN = 93
RIDGE_ALPHAS = np.logspace(-1, 5, 25)

CACHE_PATH = Path(__file__).resolve().parent / "probing_cache_small.pt"
CKPT_PATH = ROOT_DIR / "crystallm_v1_small" / "ckpt.pt"
MP20_DIR = ROOT_DIR / "resources" / "benchmarks" / "mp_20"


def sg_to_crystal_system(sg_num: int) -> int:
    """Maps international space group number (1-230) to 7 crystal systems (0-6)."""
    if sg_num <= 2:
        return 0  # Triclinic
    if sg_num <= 15:
        return 1  # Monoclinic
    if sg_num <= 74:
        return 2  # Orthorhombic
    if sg_num <= 142:
        return 3  # Tetragonal
    if sg_num <= 167:
        return 4  # Trigonal
    if sg_num <= 194:
        return 5  # Hexagonal
    return 6      # Cubic


def load_crystallm(device: str):
    """Loads frozen CrystaLLM-small in deterministic eval mode with dropout disabled."""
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


def preprocess_up_to_cell_a(raw_cif: str) -> tuple[str, float, str] | None:
    """Preprocesses an mp_20 CIF and returns (prompt_ending_at_cell_a_space, true_a, reduced_formula)."""
    try:
        struct = Structure.from_str(raw_cif, fmt="cif")
        red_formula = struct.composition.reduced_formula
        cif = str(CifWriter(struct=struct, symprec=0.1))
        if extract_formula_units(cif) == 0:
            return None
        true_a = extract_numeric_property(cif, "_cell_length_a", numeric_type=float)
        if not (2.0 <= true_a <= 25.0):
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
        clean_cif = "\n".join(lines) + "\n"
        clean_cif = re.sub(r"[ \t]+", " ", clean_cif)

        marker = "_cell_length_a "
        pos = clean_cif.find(marker)
        if pos == -1:
            return None
        prompt = clean_cif[: pos + len(marker)]
        return prompt, true_a, red_formula
    except Exception:
        return None


def sample_general_split(
    csv_path: Path,
    target_n: int,
    tokenizer: CIFTokenizer,
    excluded_formulas: set[str],
    seed: int,
) -> tuple[list[list[int]], np.ndarray, np.ndarray, set[str]]:
    """Samples diverse mp_20 crystals disjoint from excluded_formulas."""
    df = pd.read_csv(csv_path, usecols=["pretty_formula", "spacegroup.number", "cif"])
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    seqs, y_a, y_sys = [], [], []
    used_formulas = set()

    for _, row in df.iterrows():
        if len(seqs) >= target_n:
            break
        try:
            rf = Composition(str(row["pretty_formula"])).reduced_formula
            if rf in excluded_formulas or rf in used_formulas:
                continue
        except Exception:
            continue

        res = preprocess_up_to_cell_a(row["cif"])
        if res is None:
            continue
        prompt, true_a, red_formula = res
        if red_formula in excluded_formulas or red_formula in used_formulas:
            continue

        tokens = tokenizer.tokenize_cif(prompt)
        if "<unk>" in tokens or len(tokens) > 512:
            continue

        seqs.append(tokenizer.encode(tokens))
        y_a.append(true_a)
        y_sys.append(sg_to_crystal_system(int(row["spacegroup.number"])))
        used_formulas.add(red_formula)

    return seqs, np.array(y_a, dtype=np.float32), np.array(y_sys, dtype=np.int64), used_formulas


def sample_pure_chemistry_pm3m(
    tokenizer: CIFTokenizer,
    n_train: int,
    n_test: int,
    seed: int,
) -> tuple[list[list[int]], np.ndarray, list[list[int]], np.ndarray]:
    """Samples real 5-atom ternary Pm-3m crystals from mp_20 with exact T=93 tokens (zero SG/length confound)."""
    dfs = [
        pd.read_csv(MP20_DIR / fn, usecols=["pretty_formula", "spacegroup.number", "cif"])
        for fn in ["train.csv", "val.csv", "test.csv"]
    ]
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["spacegroup.number"] == 221].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    seqs, y_a = [], []
    seen_formulas = set()
    needed = n_train + n_test

    for _, row in df.iterrows():
        if len(seqs) >= needed:
            break
        try:
            comp = Composition(str(row["pretty_formula"]))
            if len(comp.elements) != 3 or int(round(comp.num_atoms)) != 5:
                continue
            if comp.reduced_formula in seen_formulas:
                continue
        except Exception:
            continue

        res = preprocess_up_to_cell_a(row["cif"])
        if res is None:
            continue
        prompt, true_a, red_formula = res
        if red_formula in seen_formulas or "_symmetry_space_group_name_H-M Pm-3m\n" not in prompt:
            continue

        tokens = tokenizer.tokenize_cif(prompt)
        if "<unk>" in tokens or len(tokens) != PM3M_FIXED_LEN:
            continue

        seqs.append(tokenizer.encode(tokens))
        y_a.append(true_a)
        seen_formulas.add(red_formula)

    assert len(seqs) == needed, f"Only found {len(seqs)}/{needed} T={PM3M_FIXED_LEN} Pm-3m crystals."
    y_arr = np.array(y_a, dtype=np.float32)
    return seqs[:n_train], y_arr[:n_train], seqs[n_train:], y_arr[n_train:]


@torch.no_grad()
def extract_stage_activations(model: GPT, sequences: list[list[int]], device: str) -> tuple[list[str], dict[str, np.ndarray]]:
    """Extracts last-token residual states at Embed(pre-L0), L_i.attn, and L_i.out for all layers."""
    n_layers = len(model.transformer.h)
    stage_names = ["Embed(pre-L0)"]
    for l in range(n_layers):
        stage_names.extend([f"L{l}.attn", f"L{l}.out"])

    collected = {name: [] for name in stage_names}

    for token_ids in sequences:
        idx = torch.tensor([token_ids], dtype=torch.long, device=device)
        step_cache = {}
        handles = []

        def embed_hook(mod, inp, out):
            step_cache["Embed(pre-L0)"] = out[0, -1, :].detach().cpu().numpy()

        handles.append(model.transformer.drop.register_forward_hook(embed_hook))

        for l, block in enumerate(model.transformer.h):
            def make_attn_hook(layer_idx: int):
                def pre_hook(mod, inputs):
                    step_cache[f"L{layer_idx}.attn"] = inputs[0][0, -1, :].detach().cpu().numpy()
                return pre_hook

            def make_out_hook(layer_idx: int):
                def post_hook(mod, inp, out):
                    step_cache[f"L{layer_idx}.out"] = out[0, -1, :].detach().cpu().numpy()
                return post_hook

            handles.append(block.ln_2.register_forward_pre_hook(make_attn_hook(l)))
            handles.append(block.register_forward_hook(make_out_hook(l)))

        try:
            _ = model(idx)
        finally:
            for h in handles:
                h.remove()

        for name in stage_names:
            collected[name].append(step_cache[name])

    return stage_names, {name: np.stack(vecs, axis=0).astype(np.float32) for name, vecs in collected.items()}


def build_or_load_cache(recompute: bool, device: str) -> dict:
    """Loads cached probing activations from disk or extracts them once from mp_20."""
    if CACHE_PATH.exists() and not recompute:
        return torch.load(CACHE_PATH, map_location="cpu", weights_only=False)

    model, _ = load_crystallm(device)
    tokenizer = CIFTokenizer()

    print(f"Sampling mp_20 datasets (General: {N_GEN_TRAIN}/{N_GEN_TEST}, Pure-Chem Pm-3m: {N_PM3M_TRAIN}/{N_PM3M_TEST})...")
    gen_tr_seq, gen_tr_a, gen_tr_sys, tr_formulas = sample_general_split(
        MP20_DIR / "train.csv", N_GEN_TRAIN, tokenizer, set(), seed=SEED
    )
    gen_te_seq, gen_te_a, gen_te_sys, _ = sample_general_split(
        MP20_DIR / "val.csv", N_GEN_TEST, tokenizer, tr_formulas, seed=SEED + 1
    )
    pm_tr_seq, pm_tr_a, pm_te_seq, pm_te_a = sample_pure_chemistry_pm3m(
        tokenizer, N_PM3M_TRAIN, N_PM3M_TEST, seed=SEED + 2
    )

    print("Extracting 17 sub-layer residual activations at `_cell_length_a `...")
    stage_names, x_gen_tr = extract_stage_activations(model, gen_tr_seq, device)
    _, x_gen_te = extract_stage_activations(model, gen_te_seq, device)
    _, x_pm_tr = extract_stage_activations(model, pm_tr_seq, device)
    _, x_pm_te = extract_stage_activations(model, pm_te_seq, device)

    bundle = {
        "stage_names": stage_names,
        "gen": {
            "x_train": x_gen_tr, "y_a_train": gen_tr_a, "y_sys_train": gen_tr_sys,
            "x_test": x_gen_te, "y_a_test": gen_te_a, "y_sys_test": gen_te_sys,
        },
        "pm3m": {
            "x_train": x_pm_tr, "y_a_train": pm_tr_a,
            "x_test": x_pm_te, "y_a_test": pm_te_a,
        },
    }
    torch.save(bundle, CACHE_PATH)
    print(f"Saved probing activation cache to: {CACHE_PATH.name}\n")
    return bundle


def eval_ridge_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, rng: np.random.Generator):
    """Fits CV-tuned Ridge regression + shuffled-target selectivity control."""
    # If input features are constant (e.g., Embed(pre-L0) on fixed-T Pm-3m), return exact mean baseline
    if float(np.std(x_tr)) < 1e-7:
        pred = np.full_like(y_te, float(np.mean(y_tr)))
        return float(r2_score(y_te, pred)), float(mean_absolute_error(y_te, pred)), 0.0

    probe = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
    probe.fit(x_tr, y_tr)
    pred = probe.predict(x_te)
    r2 = float(r2_score(y_te, pred))
    mae = float(mean_absolute_error(y_te, pred))

    y_shuf = rng.permutation(y_tr)
    ctrl = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
    ctrl.fit(x_tr, y_shuf)
    shuf_r2 = float(r2_score(y_te, ctrl.predict(x_te)))
    return r2, mae, shuf_r2


def eval_system_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> float:
    """Fits regularized linear classifier for 7 crystal systems and returns test accuracy (%)."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500, random_state=SEED))
    clf.fit(x_tr, y_tr)
    return float(accuracy_score(y_te, clf.predict(x_te))) * 100.0


def main():
    parser = argparse.ArgumentParser(description="Sub-layer linear probing sweep on CrystaLLM-small.")
    parser.add_argument("--recompute", action="store_true", help="Ignore cache and re-extract activations.")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_or_load_cache(args.recompute, device)

    stage_names = bundle["stage_names"]
    gen = bundle["gen"]
    pm = bundle["pm3m"]

    # Baselines (mean predictor & majority class)
    gen_mean_mae = float(mean_absolute_error(gen["y_a_test"], np.full_like(gen["y_a_test"], gen["y_a_train"].mean())))
    pm_mean_mae = float(mean_absolute_error(pm["y_a_test"], np.full_like(pm["y_a_test"], pm["y_a_train"].mean())))
    maj_cls = int(np.bincount(gen["y_sys_train"]).argmax())
    maj_acc = float((gen["y_sys_test"] == maj_cls).mean()) * 100.0

    print("SUB-LAYER LINEAR PROBING AT `_cell_length_a ` (CrystaLLM-small, 0 formula overlap)")
    print(f"  General mp_20 :   {len(gen['y_a_train'])} train / {len(gen['y_a_test'])} test   "
          f"a range = [{gen['y_a_test'].min():.2f}, {gen['y_a_test'].max():.2f}] A   mean-baseline MAE = {gen_mean_mae:.2f} A")
    print(f"  Pure-Chem Pm3m:   {len(pm['y_a_train'])} train / {len(pm['y_a_test'])} test   "
          f"a range = [{pm['y_a_test'].min():.2f}, {pm['y_a_test'].max():.2f}] A   mean-baseline MAE = {pm_mean_mae:.2f} A   (exact T={PM3M_FIXED_LEN})")
    print(f"  Crystal System:   7 classes on General mp_20   majority-class baseline = {maj_acc:.1f}%\n")

    print("-" * 106)
    print(
        f"  {'Stage':<16}"
        f"{'General mp_20 a (R2 / MAE / Shuf)':<37}"
        f"{'Pure-Chem Pm-3m a (R2 / MAE / Shuf)':<38}"
        f"{'Crystal Sys Acc'}"
    )
    print("-" * 106)

    rng = np.random.default_rng(SEED)
    for name in stage_names:
        g_r2, g_mae, g_shuf = eval_ridge_probe(
            gen["x_train"][name], gen["y_a_train"], gen["x_test"][name], gen["y_a_test"], rng
        )
        p_r2, p_mae, p_shuf = eval_ridge_probe(
            pm["x_train"][name], pm["y_a_train"], pm["x_test"][name], pm["y_a_test"], rng
        )
        sys_acc = eval_system_probe(
            gen["x_train"][name], gen["y_sys_train"], gen["x_test"][name], gen["y_sys_test"]
        )

        g_str = f"{g_r2:+.3f}   {g_mae:4.2f} A   ({g_shuf:+.2f})"
        p_str = f"{p_r2:+.3f}   {p_mae:4.2f} A   ({p_shuf:+.2f})"
        print(f"  {name:<16}{g_str:<37}{p_str:<38}{sys_acc:6.1f}%")


if __name__ == "__main__":
    main()
