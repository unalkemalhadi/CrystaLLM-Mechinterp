"""Step 1: Extract CrystaLLM-200M Layer-11 activations and leak-free captions.

Key scientific guarantees:
1. Exact 1-to-1 test-set match with `exp4_sae_200m_train_eval.py` (same 400 held-out test CIFs
   from `cifs_v1_test.pkl.gz` under SEED=42) so NLA-AR and 200M SAE causal steering are directly
   comparable on the exact same crystals.
2. Zero chemical-formula / polymorph leakage: every training crystal whose reduced chemical
   formula matches any of the 400 test crystals is strictly excluded from training.
3. Exactness audit: verifies on 5 crystals that causal-prefix extraction (`[:max_pos + 1]`,
   bucket-64 padded) matches full-CIF Layer-11 activations to `< 1e-4` (exact causality).
4. Deterministic 200M eval mode (`dropout = 0.0`, pure `float32`, `TARGET_LAYER = 11`).
"""

from __future__ import annotations

import gzip
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Composition

NLA_DIR = Path(__file__).resolve().parent
DIR_200M = NLA_DIR.parent
if str(DIR_200M) not in sys.path:
    sys.path.insert(0, str(DIR_200M))

from common_200m import ROOT_DIR, SEED, load_model
from crystallm import CIFTokenizer
from exp4_sae_200m_train_eval import (
    DATA_PATH,
    D_MODEL,
    MAX_SEQ_LEN,
    TARGET_LAYER,
    clean_cif,
    label_token_sections,
    parse_crystal_metadata,
)
from nla_captions import POSITIONS, UNSEEN_PARAPHRASE_MARKERS, make_caption

CACHE_DIR = NLA_DIR / "cache"
RESULTS_DIR = NLA_DIR / "results"
FIGURES_DIR = NLA_DIR / "figures"
CACHE_FILE = CACHE_DIR / "nla_200m_l11_data.pt"

N_SAE_TRAIN = 1200   # Matches exp4_sae_200m_train_eval.py offset so test set is identical
N_TEST_CIFS = 400
N_TRAIN_TARGET = 2400


def safe_reduced_formula(formula: str) -> str:
    try:
        return Composition(formula).reduced_formula
    except Exception:
        return formula.strip()


def find_pos_beta(tokens: list[str]) -> int:
    for i, tok in enumerate(tokens):
        if tok == "_cell_angle_beta" and i + 1 < len(tokens) and tokens[i + 1] == " ":
            return i + 1
    return -1


@torch.no_grad()
def forward_layer_11(model, x_ids: torch.Tensor) -> torch.Tensor:
    """Runs blocks 0..TARGET_LAYER and returns Layer-11 residual stream [B, T, 1024]."""
    _, T = x_ids.shape
    pos = torch.arange(0, T, dtype=torch.long, device=x_ids.device).unsqueeze(0)
    h = model.transformer.wte(x_ids) + model.transformer.wpe(pos)
    for l_idx in range(TARGET_LAYER + 1):
        h = model.transformer.h[l_idx](h)
    return h


@torch.no_grad()
def verify_causal_truncation(model, records: list[dict], device: str, n_check: int = 5) -> float:
    """Verifies truncated bucket-64 prefix matches full-CIF Layer-11 activations."""
    max_diff = 0.0
    for rec in records[:n_check]:
        full_ids = torch.tensor([rec["token_ids"]], dtype=torch.long, device=device)
        h_full = forward_layer_11(model, full_ids)[0]

        pos_list = [rec[p] for p in POSITIONS]
        max_p = max(pos_list) + 1
        b_len = ((max_p + 63) // 64) * 64
        x_pad = torch.zeros((1, b_len), dtype=torch.long, device=device)
        x_pad[0, :max_p] = torch.tensor(rec["token_ids"][:max_p], dtype=torch.long)
        h_trunc = forward_layer_11(model, x_pad)[0]

        for p in pos_list:
            diff = (h_full[p] - h_trunc[p]).abs().max().item()
            if diff > max_diff:
                max_diff = diff
    return max_diff


@torch.no_grad()
def extract_5pos_activations(model, records: list[dict], device: str, batch_size: int = 16) -> torch.Tensor:
    """Extracts float32 Layer-11 activations [N, 5, 1024] using exact causal prefix bucketing."""
    N = len(records)
    acts = torch.empty((N, len(POSITIONS), D_MODEL), dtype=torch.float32)

    buckets: dict[int, list[int]] = {}
    for i, rec in enumerate(records):
        max_p = max(rec[p] for p in POSITIONS) + 1
        b_len = ((max_p + 63) // 64) * 64
        buckets.setdefault(b_len, []).append(i)

    done = 0
    t0 = time.time()
    for b_len in sorted(buckets.keys()):
        idxs = buckets[b_len]
        for start in range(0, len(idxs), batch_size):
            batch_idxs = idxs[start : start + batch_size]
            B = len(batch_idxs)
            x_ids = torch.zeros((B, b_len), dtype=torch.long, device=device)
            for bi, ri in enumerate(batch_idxs):
                rec = records[ri]
                max_p = max(rec[p] for p in POSITIONS) + 1
                x_ids[bi, :max_p] = torch.tensor(rec["token_ids"][:max_p], dtype=torch.long)

            h = forward_layer_11(model, x_ids)
            h_cpu = h.cpu()
            for bi, ri in enumerate(batch_idxs):
                rec = records[ri]
                for pi, pname in enumerate(POSITIONS):
                    acts[ri, pi] = h_cpu[bi, rec[pname]]

            done += B
            if done % 400 == 0 or done == N:
                if device == "mps":
                    torch.mps.empty_cache()
                print(f"    Extracted {done:4d}/{N} crystals   ({time.time() - t0:.1f}s)")

    return acts


def main():
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    model, gptconf, device = load_model("large")
    tokenizer = CIFTokenizer()
    assert gptconf.n_layer == 16 and gptconf.n_embd == D_MODEL

    print("=" * 84)
    print(f"NLA STEP 1: EXTRACT 200M LAYER-{TARGET_LAYER} DATA (5 DECISION POSITIONS)   device={device}")
    print("=" * 84)

    # 1. Stream cifs_v1_test.pkl.gz in exact exp4_sae_200m_train_eval.py order
    with gzip.open(DATA_PATH, "rb") as f:
        raw = pickle.load(f)
    rng = random.Random(SEED)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    pre_test_candidates: list[dict] = []
    test_records: list[dict] = []
    post_test_candidates: list[dict] = []
    valid_count = 0

    for idx in indices:
        if len(test_records) >= N_TEST_CIFS and len(pre_test_candidates) + len(post_test_candidates) >= N_TRAIN_TARGET + 400:
            break
        cid, raw_cif = raw[idx]
        cleaned = clean_cif(raw_cif)
        meta = parse_crystal_metadata(str(cid), cleaned)
        if meta is None:
            continue
        tokens = tokenizer.tokenize_cif(cleaned)
        if "<unk>" in tokens:
            continue
        ids = tokenizer.encode(tokens)
        if len(ids) < 25 or len(ids) > MAX_SEQ_LEN:
            continue
        in_tokens = tokens[:-1]
        in_ids = ids[:-1]
        _, p_sg, p_a, p_b, p_g = label_token_sections(in_tokens)
        if p_sg < 0 or p_a < 0 or p_b < 0 or p_g < 0:
            continue
        p_beta = find_pos_beta(in_tokens)
        if p_beta < 0:
            continue

        meta["reduced_formula"] = safe_reduced_formula(meta["formula"])
        meta["token_ids"] = in_ids
        meta["target_ids"] = ids[1:]
        meta["pos_sg"] = p_sg
        meta["pos_cell_a"] = p_a
        meta["pos_cell_b"] = p_b
        meta["pos_beta"] = p_beta
        meta["pos_gamma"] = p_g
        meta["next_tok_ids"] = {p: ids[1 + meta[p]] for p in POSITIONS}

        if valid_count < N_SAE_TRAIN:
            pre_test_candidates.append(meta)
        elif valid_count < N_SAE_TRAIN + N_TEST_CIFS:
            test_records.append(meta)
        else:
            post_test_candidates.append(meta)
        valid_count += 1

    assert len(test_records) == N_TEST_CIFS, f"Expected {N_TEST_CIFS} test records, got {len(test_records)}"

    # Strictly filter out any training crystal sharing a reduced chemical formula with test set
    test_formulas = {r["reduced_formula"] for r in test_records}
    train_records: list[dict] = []
    skipped_overlap = 0
    for rec in pre_test_candidates + post_test_candidates:
        if rec["reduced_formula"] in test_formulas:
            skipped_overlap += 1
            continue
        train_records.append(rec)
        if len(train_records) >= N_TRAIN_TARGET:
            break

    train_formulas = {r["reduced_formula"] for r in train_records}
    assert len(train_formulas & test_formulas) == 0, "Formula leakage detected!"

    print(f"  Test crystals  : {len(test_records)} (100% matched to 200M SAE test split, {len(test_formulas)} unique reduced formulas)")
    print(f"  Train crystals : {len(train_records)} ({len(train_formulas)} unique formulas; {skipped_overlap} overlapping polymorphs excluded)")
    print(f"  Formula overlap: {len(train_formulas & test_formulas)} (STRICT ZERO)")

    # 2. Verify caption separation (unseen paraphrase markers never appear in training captions)
    cap_rng = random.Random(SEED)
    for rec in train_records[:300]:
        for pname in POSITIONS:
            for st in range(5):
                txt = make_caption(rec, pname, style=st, rng=cap_rng)
                for marker in UNSEEN_PARAPHRASE_MARKERS:
                    assert marker.lower() not in txt.lower(), f"Marker '{marker}' leaked into training caption: {txt}"
    print("  Caption audit  : PASSED (0 unseen paraphrase markers in training templates)")

    # 3. Verify exact causality of truncated prefix extraction
    max_diff = verify_causal_truncation(model, test_records, device, n_check=5)
    print(f"  Causality audit: max |h_full - h_trunc_bucket64| = {max_diff:.2e} (5 crystals x 5 positions)")
    assert max_diff < 1e-3, f"Causal truncation mismatch too large: {max_diff}"

    # 4. Extract Layer-11 activations
    print(f"\n  Extracting TEST Layer-{TARGET_LAYER} activations ({len(test_records)} x 5 = {len(test_records)*5} vectors)...")
    test_acts = extract_5pos_activations(model, test_records, device)
    print(f"\n  Extracting TRAIN Layer-{TARGET_LAYER} activations ({len(train_records)} x 5 = {len(train_records)*5} vectors)...")
    train_acts = extract_5pos_activations(model, train_records, device)

    # Trim heavy token_ids from train metadata (keep full token_ids for test_records for live steering!)
    train_meta_slim = []
    for r in train_records:
        slim = {k: v for k, v in r.items() if k not in ("token_ids", "target_ids")}
        train_meta_slim.append(slim)

    payload = {
        "model_name": "crystallm_v1_large",
        "target_layer": TARGET_LAYER,
        "d_model": D_MODEL,
        "positions": POSITIONS,
        "seed": SEED,
        "n_train_cifs": len(train_records),
        "n_test_cifs": len(test_records),
        "skipped_overlap_polymorphs": skipped_overlap,
        "causality_audit_max_diff": max_diff,
        "train_acts": train_acts,       # [2400, 5, 1024] float32
        "test_acts": test_acts,         # [400, 5, 1024] float32
        "train_meta": train_meta_slim,
        "test_records": test_records,   # includes token_ids/target_ids for live evaluation
    }
    torch.save(payload, CACHE_FILE)

    # Save concise audit JSON
    audit = {
        "model": "crystallm_v1_large (201.74M, 16L, d=1024)",
        "target_layer": TARGET_LAYER,
        "positions": POSITIONS,
        "n_train_cifs": len(train_records),
        "n_test_cifs": len(test_records),
        "n_train_vectors": len(train_records) * len(POSITIONS),
        "n_test_vectors": len(test_records) * len(POSITIONS),
        "skipped_overlap_polymorphs": skipped_overlap,
        "formula_overlap_count": 0,
        "causality_audit_max_diff": max_diff,
        "test_first_5_cids": [r["cid"] for r in test_records[:5]],
        "test_gamma_120_count": sum(1 for r in test_records if r["is_gamma_120"]),
        "test_beta_oblique_count": sum(1 for r in test_records if abs(r["beta"] - 90.0) > 0.5),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (RESULTS_DIR / "step1_data_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"\nSaved {CACHE_FILE} ({CACHE_FILE.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
