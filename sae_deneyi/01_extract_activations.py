"""Step 1: Extract Layer 5 residual stream activations from 3,000 real crystals.

Design goals:
- Simple, transparent, zero data leakage (2,400 train CIFs / 600 held-out test CIFs).
- Uses official `crystallm_v1_small` (8 layers, d_model=512) in deterministic eval mode
  (dropout=0.0, pure float32).
- Uses real held-out CIFs from official Zenodo `cifs_v1_test.pkl.gz` (10,286 crystals).
- Saves compact float16 activation matrices + full crystallographic metadata for the
  600 held-out test crystals so every learned SAE feature can be objectively evaluated.
"""
import gzip
import json
import os
import pickle
import random
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

SAE_DIR = os.path.dirname(os.path.abspath(__file__))
CRYSTALLM_ROOT = os.path.abspath(os.path.join(SAE_DIR, "..", ".."))
if CRYSTALLM_ROOT not in sys.path:
    sys.path.insert(0, CRYSTALLM_ROOT)

from crystallm import CIFTokenizer, GPT, GPTConfig

CACHE_DIR = os.path.join(SAE_DIR, "cache")
RESULTS_DIR = os.path.join(SAE_DIR, "results")
FIGURES_DIR = os.path.join(SAE_DIR, "figures")
DATA_PATH = os.path.join(CRYSTALLM_ROOT, "eval_dropout_ablation", "data", "cifs_v1_test.pkl.gz")
CKPT_PATH = os.path.join(CRYSTALLM_ROOT, "crystallm_v1_small", "ckpt.pt")

TARGET_LAYER = 5  # Layer 5 output (post-block 5, i.e., after 6 of 8 layers = 75% depth)
N_TRAIN_CIFS = 2400
N_TEST_CIFS = 600
SHUFFLE_SEED = 42

SECTION_NAMES = [
    "formula_header",    # 0: data_...
    "atomic_props",      # 1: loop_ _atom_type_... rows
    "space_group",       # 2: _symmetry_space_group_name_H-M ...
    "cell_lengths",      # 3: _cell_length_a/b/c ...
    "cell_angles",       # 4: _cell_angle_alpha/beta/gamma ...
    "sym_and_meta",      # 5: Int_Tables, formula_structural/sum, volume, Z
    "sym_ops",           # 6: loop_ _symmetry_equiv_pos_...
    "atom_site_header",  # 7: loop_ _atom_site_... header tags
    "atom_site_coords",  # 8: actual atomic site rows (symbol, label, mult, x, y, z, occ)
]

ALKALI = {"Li", "Na", "K", "Rb", "Cs", "Fr"}
ALKALINE_EARTH = {"Be", "Mg", "Ca", "Sr", "Ba", "Ra"}
HALIDES = {"F", "Cl", "Br", "I", "At"}
CHALCOGENS = {"S", "Se", "Te", "Po"}
PNICTIDES = {"N", "P", "As", "Sb", "Bi"}
LANTHANIDES = {
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
}
TRANSITION_METALS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
}
LIGHT_NONMETALS = {"B", "C", "Si"}


def sg_num_to_crystal_system(sg_num: int) -> str:
    if sg_num <= 2:
        return "Triclinic"
    if sg_num <= 15:
        return "Monoclinic"
    if sg_num <= 74:
        return "Orthorhombic"
    if sg_num <= 142:
        return "Tetragonal"
    if sg_num <= 167:
        return "Trigonal"
    if sg_num <= 194:
        return "Hexagonal"
    return "Cubic"


def clean_cif(cif: str) -> str:
    lines = []
    for line in cif.split("\n"):
        line = line.strip()
        if len(line) > 0 and not line.startswith("#") and "pymatgen" not in line:
            lines.append(line)
    lines.append("\n")
    return "\n".join(lines)


def parse_crystal_metadata(cid: str, cleaned_cif: str) -> Optional[Dict]:
    """Extract clean, ground-truth physical and chemical properties directly from the CIF."""
    def _float(tag: str) -> Optional[float]:
        m = re.search(rf"^{tag}\s+([0-9.\-eE]+)", cleaned_cif, re.MULTILINE)
        return float(m.group(1)) if m else None

    def _str(tag: str) -> Optional[str]:
        m = re.search(rf"^{tag}\s+(\S+)", cleaned_cif, re.MULTILINE)
        return m.group(1).strip("'\"") if m else None

    a = _float("_cell_length_a")
    b = _float("_cell_length_b")
    c = _float("_cell_length_c")
    alpha = _float("_cell_angle_alpha")
    beta = _float("_cell_angle_beta")
    gamma = _float("_cell_angle_gamma")
    volume = _float("_cell_volume")
    z_val = _float("_cell_formula_units_Z")
    sg_num_f = _float("_symmetry_Int_Tables_number")
    sg_hm = _str("_symmetry_space_group_name_H-M")
    formula_struct = _str("_chemical_formula_structural")

    if any(v is None for v in (a, b, c, alpha, beta, gamma, volume, z_val, sg_num_f)) or sg_hm is None:
        return None
    sg_num = int(round(sg_num_f))
    if not (1 <= sg_num <= 230):
        return None

    # Parse atomic properties block (symbol, electronegativity, radius, ionic_radius)
    lines = cleaned_cif.split("\n")
    elements: List[str] = []
    enegs: List[float] = []
    radii: List[float] = []
    iradii: List[float] = []
    in_atom_props = False
    for line in lines:
        s = line.strip()
        if s == "_atom_type_ionic_radius":
            in_atom_props = True
            continue
        if in_atom_props:
            if s.startswith("_") or s.startswith("loop_") or not s:
                in_atom_props = False
                continue
            parts = s.split()
            if len(parts) == 4:
                try:
                    elements.append(parts[0])
                    enegs.append(float(parts[1]))
                    radii.append(float(parts[2]))
                    iradii.append(float(parts[3]))
                except ValueError:
                    pass

    # Count unique Wyckoff atom sites and total atoms in unit cell
    n_sites = 0
    n_atoms_cell = 0
    in_sites = False
    for line in lines:
        s = line.strip()
        if s == "_atom_site_occupancy":
            in_sites = True
            continue
        if in_sites:
            if not s or s.startswith("_") or s.startswith("loop_"):
                in_sites = False
                continue
            parts = s.split()
            if len(parts) >= 7:
                n_sites += 1
                try:
                    n_atoms_cell += int(round(float(parts[2])))
                except ValueError:
                    pass

    if not elements or n_sites == 0 or n_atoms_cell == 0:
        return None

    el_set = set(elements)
    return {
        "cid": cid,
        "formula": formula_struct or "",
        "space_group": sg_hm,
        "sg_num": sg_num,
        "crystal_system": sg_num_to_crystal_system(sg_num),
        "a": a,
        "b": b,
        "c": c,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "volume": volume,
        "vol_per_atom": volume / n_atoms_cell,
        "Z": int(round(z_val)),
        "n_sites": n_sites,
        "n_atoms_cell": n_atoms_cell,
        "elements": sorted(el_set),
        "n_elements": len(el_set),
        "mean_eneg": float(np.mean(enegs)),
        "mean_radius": float(np.mean(radii)),
        "mean_ionic_radius": float(np.mean(iradii)),
        # Chemical family flags (ground-truth binary labels)
        "is_oxide": ("O" in el_set),
        "is_halide": bool(el_set & HALIDES),
        "is_chalcogenide": bool(el_set & CHALCOGENS),
        "is_pnictide": bool(el_set & PNICTIDES),
        "has_alkali": bool(el_set & ALKALI),
        "has_alkaline_earth": bool(el_set & ALKALINE_EARTH),
        "has_transition_metal": bool(el_set & TRANSITION_METALS),
        "has_lanthanide": bool(el_set & LANTHANIDES),
        "has_B_C_Si": bool(el_set & LIGHT_NONMETALS),
        "is_gamma_120": abs(gamma - 120.0) < 0.5,
        "is_non_orthogonal": (
            abs(alpha - 90.0) > 0.5 or abs(beta - 90.0) > 0.5 or abs(gamma - 90.0) > 0.5
        ),
    }


def label_token_sections(tokens: List[str]) -> Tuple[List[int], int, int, int]:
    """Assign each token to one of the 9 CIF sections and find key prediction positions.

    Returns:
        sections: list of section indices (0..8) for each token
        pos_sg: index of the space token right before `_symmetry_space_group_name_H-M` value
        pos_cell_a: index of the space token right before `_cell_length_a` value
        pos_gamma: index of the space token right before `_cell_angle_gamma` value
    """
    sections = []
    cur = 0  # start in formula_header
    seen_atom_site_occ = False
    pos_sg = -1
    pos_cell_a = -1
    pos_gamma = -1

    for i, tok in enumerate(tokens):
        if tok == "data_":
            cur = 0
        elif tok == "loop_":
            # Look ahead to classify which loop this is
            ahead = tokens[i + 1 : i + 5]
            if any(t.startswith("_atom_type_") for t in ahead):
                cur = 1
            elif any(t.startswith("_symmetry_equiv_pos_") for t in ahead):
                cur = 6
            elif any(t.startswith("_atom_site_") for t in ahead):
                cur = 7
        elif tok == "_symmetry_space_group_name_H-M":
            cur = 2
            if i + 1 < len(tokens) and tokens[i + 1] == " ":
                pos_sg = i + 1
        elif tok in ("_cell_length_a", "_cell_length_b", "_cell_length_c"):
            cur = 3
            if tok == "_cell_length_a" and i + 1 < len(tokens) and tokens[i + 1] == " ":
                pos_cell_a = i + 1
        elif tok in ("_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma"):
            cur = 4
            if tok == "_cell_angle_gamma" and i + 1 < len(tokens) and tokens[i + 1] == " ":
                pos_gamma = i + 1
        elif tok in (
            "_symmetry_Int_Tables_number",
            "_chemical_formula_structural",
            "_chemical_formula_sum",
            "_cell_volume",
            "_cell_formula_units_Z",
        ):
            cur = 5
        elif tok == "_atom_site_occupancy":
            cur = 7
            seen_atom_site_occ = True
        elif seen_atom_site_occ and cur == 7 and tok == "\n":
            # Keep newline in header, next token transitions to coords
            sections.append(cur)
            cur = 8
            continue

        sections.append(cur)

    return sections, pos_sg, pos_cell_a, pos_gamma


def load_crystallm_small(device: str):
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model_args = dict(ckpt["model_args"])
    model_args["dropout"] = 0.0
    cfg = GPTConfig(**model_args)
    model = GPT(cfg)
    sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd)
    model.to(device).float().eval()
    for block in model.transformer.h:
        block.attn.dropout = 0.0
    for p in model.parameters():
        p.requires_grad = False

    # Verify strict determinism
    test_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long, device=device)
    with torch.no_grad():
        y1, _ = model(test_ids)
        y2, _ = model(test_ids)
    diff = (y1 - y2).abs().max().item()
    assert diff == 0.0, f"Model is not deterministic! max_diff={diff}"
    print(f"[OK] Loaded crystallm_v1_small on {device} (pure fp32, deterministic diff={diff})")
    return model, cfg, CIFTokenizer()


@torch.no_grad()
def extract_layer_activations(
    model: GPT,
    token_seqs: List[List[int]],
    target_layer: int,
    device: str,
    bucket: int = 64,
    batch_size: int = 8,
) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
    """Extract residual stream activations right after `transformer.h[target_layer]`.

    Groups sequences by bucketed length for fast, OOM-free MPS execution while
    preserving exact original sequence order.
    """
    n_total_tokens = sum(len(s) for s in token_seqs)
    d_model = model.config.n_embd
    out = torch.empty((n_total_tokens, d_model), dtype=torch.float16)

    # Record exact slice [start, end) for each crystal in original order
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for s in token_seqs:
        offsets.append((cursor, cursor + len(s)))
        cursor += len(s)

    # Group indices by padded bucket length so every batch has uniform shape
    buckets: Dict[int, List[int]] = {}
    for idx, s in enumerate(token_seqs):
        L = len(s)
        padded = ((L + bucket - 1) // bucket) * bucket
        padded = min(padded, model.config.block_size)
        buckets.setdefault(padded, []).append(idx)

    done = 0
    t0 = time.time()
    for padded_len in sorted(buckets.keys()):
        idxs = buckets[padded_len]
        for start in range(0, len(idxs), batch_size):
            batch_idxs = idxs[start : start + batch_size]
            B = len(batch_idxs)
            x_ids = torch.zeros((B, padded_len), dtype=torch.long, device=device)
            lens = []
            for row, orig_i in enumerate(batch_idxs):
                seq = token_seqs[orig_i]
                lens.append(len(seq))
                x_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

            pos = torch.arange(0, padded_len, dtype=torch.long, device=device).unsqueeze(0)
            h = model.transformer.wte(x_ids) + model.transformer.wpe(pos)
            for layer_idx in range(target_layer + 1):
                h = model.transformer.h[layer_idx](h)

            h_cpu = h.to(dtype=torch.float16, device="cpu")
            for row, orig_i in enumerate(batch_idxs):
                s_off, e_off = offsets[orig_i]
                out[s_off:e_off] = h_cpu[row, : lens[row]]

            done += B
            if done % 500 == 0 or done == len(token_seqs):
                print(f"  extracted {done}/{len(token_seqs)} crystals ({time.time() - t0:.1f}s)")
        if device == "mps":
            torch.mps.empty_cache()

    return out, offsets


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, cfg, tok = load_crystallm_small(device)

    print(f"Loading CIFs from {DATA_PATH}...")
    with gzip.open(DATA_PATH, "rb") as f:
        raw = pickle.load(f)
    rng = random.Random(SHUFFLE_SEED)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    need = N_TRAIN_CIFS + N_TEST_CIFS
    selected_train_seqs: List[List[int]] = []
    selected_test_seqs: List[List[int]] = []
    test_records: List[Dict] = []

    skipped = 0
    for idx in indices:
        if len(selected_train_seqs) + len(selected_test_seqs) >= need:
            break
        cid, raw_cif = raw[idx]
        cleaned = clean_cif(raw_cif)
        meta = parse_crystal_metadata(str(cid), cleaned)
        if meta is None:
            skipped += 1
            continue
        tokens = tok.tokenize_cif(cleaned)
        ids = tok.encode(tokens)
        # Keep input ids[:-1] so every token has a valid next-token target, len <= block_size
        if len(ids) < 20 or len(ids) > cfg.block_size:
            skipped += 1
            continue
        # Use input sequence ids[:-1] (matches standard LM next-token prediction)
        in_tokens = tokens[:-1]
        in_ids = ids[:-1]
        sections, pos_sg, pos_cell_a, pos_gamma = label_token_sections(in_tokens)
        if pos_sg < 0 or pos_cell_a < 0 or pos_gamma < 0:
            skipped += 1
            continue

        if len(selected_train_seqs) < N_TRAIN_CIFS:
            selected_train_seqs.append(in_ids)
        else:
            meta["token_ids"] = in_ids
            meta["target_ids"] = ids[1:]
            meta["sections"] = sections
            meta["pos_sg"] = pos_sg
            meta["pos_cell_a"] = pos_cell_a
            meta["pos_gamma"] = pos_gamma
            meta["seq_len"] = len(in_ids)
            selected_test_seqs.append(in_ids)
            test_records.append(meta)

    assert len(selected_train_seqs) == N_TRAIN_CIFS
    assert len(selected_test_seqs) == N_TEST_CIFS
    print(f"Selected {N_TRAIN_CIFS} train + {N_TEST_CIFS} test crystals (skipped {skipped}).")
    print(f"Train tokens: {sum(len(s) for s in selected_train_seqs):,}")
    print(f"Test  tokens: {sum(len(s) for s in selected_test_seqs):,}")

    print("\nExtracting Layer 5 activations (TRAIN)...")
    train_acts, _ = extract_layer_activations(model, selected_train_seqs, TARGET_LAYER, device)
    print("\nExtracting Layer 5 activations (TEST)...")
    test_acts, test_offsets = extract_layer_activations(model, selected_test_seqs, TARGET_LAYER, device)

    for rec, (s_off, e_off) in zip(test_records, test_offsets):
        rec["offset_start"] = s_off
        rec["offset_end"] = e_off

    train_path = os.path.join(CACHE_DIR, "train_acts_l5.pt")
    test_path = os.path.join(CACHE_DIR, "test_acts_l5.pt")
    meta_path = os.path.join(CACHE_DIR, "test_meta.json")

    torch.save(train_acts, train_path)
    torch.save(test_acts, test_path)
    with open(meta_path, "w") as f:
        json.dump(
            {
                "target_layer": TARGET_LAYER,
                "n_train_cifs": N_TRAIN_CIFS,
                "n_test_cifs": N_TEST_CIFS,
                "n_train_tokens": int(train_acts.shape[0]),
                "n_test_tokens": int(test_acts.shape[0]),
                "d_model": int(train_acts.shape[1]),
                "section_names": SECTION_NAMES,
                "crystals": test_records,
            },
            f,
        )

    # Quick crystal-system distribution summary on test set
    from collections import Counter
    cs_counts = Counter(r["crystal_system"] for r in test_records)
    print("\nTest set crystal system distribution (600 crystals):")
    for k, v in cs_counts.most_common():
        print(f"  {k:14s}: {v:3d} ({v / len(test_records) * 100:.1f}%)")
    print(f"\nSaved:\n  {train_path} {tuple(train_acts.shape)}\n  {test_path} {tuple(test_acts.shape)}\n  {meta_path}")


if __name__ == "__main__":
    main()
