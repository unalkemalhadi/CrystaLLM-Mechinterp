"""
Experiment 3: Tuned Lens Symmetry Cross-Swap, Digit Emergence & Final-Layer Alignment (25M vs. 200M).

Purpose:
    Trains/loads unbiased general mp_20 Tuned Lens translators for CrystaLLM-large (200M)
    and loads the cached 25M Tuned Lens, then compares three core properties:
      3A) Space-Group Cross-Swap TVD (Fm-3m <-> Pm-3m) across every layer
      3B) Digit-by-Digit Emergence (d0 integer, '.' dot, d1, d2, d3) in Raw & Tuned Lens
      3C) Final-Layer Linear Alignment Replacement (skipping L7->T6 vs skipping L15->T14)

Usage:
    python exp3_digits_and_symmetry_lens.py
    python exp3_digits_and_symmetry_lens.py --retrain-large
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F

from common_200m import (
    CRYSTALS_20,
    DIR_200M,
    SEED,
    TEST_COMPOUNDS_6,
    VALID_FLOAT_RE,
    build_official_prompt,
    encode_prompt,
    load_model,
    load_or_train_tuned_lens,
)
from crystallm import CIFTokenizer

OUT_JSON = DIR_200M / "results_exp3_lens.json"

CROSS_SWAPS = [
    ("NaCl",   "Na4Cl4", "Fm-3m", "Pm-3m"),
    ("BaTiO3", "BaTiO3", "Pm-3m", "Fm-3m"),
    ("KBr",    "K4Br4",  "Fm-3m", "Pm-3m"),
    ("SrTiO3", "SrTiO3", "Pm-3m", "Fm-3m"),
]


@torch.no_grad()
def get_layer_probs(model, translators: dict, idx: torch.Tensor):
    """Returns raw_probs[l] and tuned_probs[l] at the final token for every layer l."""
    n_layer = len(model.transformer.h)
    residuals = {}
    handles = []

    for l, block in enumerate(model.transformer.h):
        def make_hook(layer_idx: int):
            def fn(mod, inp, out):
                residuals[layer_idx] = out[:, -1, :].detach().clone()
            return fn
        handles.append(block.register_forward_hook(make_hook(l)))

    try:
        _ = model(idx)
        raw_probs = []
        tuned_probs = []
        for l in range(n_layer):
            h = residuals[l]
            raw_logits = model.lm_head(model.transformer.ln_f(h))[0]
            p_raw = F.softmax(raw_logits, dim=-1).cpu()
            raw_probs.append(p_raw)

            if l < n_layer - 1:
                h_t = translators[l](h)
                tuned_logits = model.lm_head(model.transformer.ln_f(h_t))[0]
                p_tuned = F.softmax(tuned_logits, dim=-1).cpu()
            else:
                p_tuned = p_raw
            tuned_probs.append(p_tuned)
    finally:
        for h in handles:
            h.remove()

    return raw_probs, tuned_probs


@torch.no_grad()
def greedy_full_a(model, tokenizer: CIFTokenizer, idx: torch.Tensor, steps: int = 7) -> str:
    """Greedily generates `_cell_length_a` from full model."""
    curr = idx.clone()
    for _ in range(steps):
        logits, _ = model(curr[:, -model.config.block_size:])
        nxt = torch.argmax(logits[0, -1, :]).view(1, 1)
        curr = torch.cat([curr, nxt], dim=1)
    text = tokenizer.decode(curr[0].tolist())
    return text.split("_cell_length_a ")[-1].split("\n")[0].strip()


@torch.no_grad()
def generate_with_last_layer_replaced(model, translator_penultimate, tokenizer: CIFTokenizer, idx: torch.Tensor, steps: int = 7):
    """Skips final transformer block L_{N-1} and applies linear translator T_{N-2} before ln_f."""
    n_layer = len(model.transformer.h)

    def forward_replaced(cur_idx: torch.Tensor) -> torch.Tensor:
        idx_cond = cur_idx[:, -model.config.block_size:]
        _, t = idx_cond.size()
        pos = torch.arange(0, t, dtype=torch.long, device=idx_cond.device).unsqueeze(0)
        x = model.transformer.wte(idx_cond) + model.transformer.wpe(pos)
        for i in range(n_layer - 1):
            x = model.transformer.h[i](x)
        x_last = translator_penultimate(x[:, [-1], :])
        return model.lm_head(model.transformer.ln_f(x_last))[:, -1, :]

    curr = idx.clone()
    for _ in range(steps):
        logits = forward_replaced(curr)[0]
        nxt = torch.argmax(logits).view(1, 1)
        curr = torch.cat([curr, nxt], dim=1)

    text = tokenizer.decode(curr[0].tolist())
    raw_s = text.split("_cell_length_a ")[-1].split("\n")[0].strip()
    val = None
    if VALID_FLOAT_RE.match(raw_s):
        v = float(raw_s)
        if 1.5 <= v <= 20.0:
            val = v
    return raw_s, val


def run_lens_for_model(size: str, tokenizer: CIFTokenizer, retrain_large: bool) -> dict:
    """Runs 3A (Cross-Swap TVD), 3B (Digit Emergence), and 3C (Last-Layer Linear Alignment)."""
    t0 = time.time()
    model, gptconf, device = load_model(size)
    n_layer = gptconf.n_layer
    label = "25M (8L)" if size == "small" else "200M (16L)"

    translators, meta = load_or_train_tuned_lens(
        size=size,
        model=model,
        gptconf=gptconf,
        tokenizer=tokenizer,
        device=device,
        retrain=(retrain_large and size == "large"),
    )

    print("\n" + "=" * 86)
    print(f"EXPERIMENT 3: TUNED LENS SYMMETRY & DIGITS     CrystaLLM-{label}     device = {device}")
    print("=" * 86)

    # --- 3A: Space-Group Cross-Swap TVD ---
    swap_results = []
    mean_tvd_per_layer = [0.0] * n_layer

    print("\n  3A. Space-Group Cross-Swap TVD (Real vs. Swapped Space Group, Tuned Lens):")
    for name, formula, real_sg, swap_sg in CROSS_SWAPS:
        idx_real = encode_prompt(tokenizer, build_official_prompt(formula, real_sg), device)
        idx_swap = encode_prompt(tokenizer, build_official_prompt(formula, swap_sg), device)
        _, pt_real = get_layer_probs(model, translators, idx_real)
        _, pt_swap = get_layer_probs(model, translators, idx_swap)

        tvds = [0.5 * torch.abs(pt_real[l] - pt_swap[l]).sum().item() for l in range(n_layer)]
        for l, tv in enumerate(tvds):
            mean_tvd_per_layer[l] += tv / len(CROSS_SWAPS)

        a_real = greedy_full_a(model, tokenizer, idx_real)
        a_swap = greedy_full_a(model, tokenizer, idx_swap)
        top_real_l0 = tokenizer.decode([int(torch.argmax(pt_real[0]))])
        top_swap_l0 = tokenizer.decode([int(torch.argmax(pt_swap[0]))])

        print(
            f"    {name:<8} ({real_sg}->{swap_sg}):   a = {a_real} -> {a_swap}     "
            f"L0 top1: '{top_real_l0}'->'{top_swap_l0}'     L0 TVD = {tvds[0]:.2f}     L_last TVD = {tvds[-1]:.2f}"
        )
        swap_results.append({
            "name": name,
            "real_sg": real_sg,
            "swap_sg": swap_sg,
            "a_real": a_real,
            "a_swap": a_swap,
            "tvd_per_layer": tvds,
        })

    # --- 3B: Digit-by-Digit Emergence (d0, '.', d1, d2, d3) ---
    # Evaluated on both strictly held-out 6 compounds (zero leakage for BOTH 25M and 200M)
    # and all 20 real crystals (strictly held-out for 200M; Raw Logit Lens has zero leakage for both).
    digit_keys = ["d0", "dot", "d1", "d2", "d3"]

    def eval_digit_set(compounds: list[tuple[str, str, str]]):
        raw_acc = {k: [0.0] * n_layer for k in digit_keys}
        tuned_acc = {k: [0.0] * n_layer for k in digit_keys}
        raw_prob = {k: [0.0] * n_layer for k in digit_keys}
        tuned_prob = {k: [0.0] * n_layer for k in digit_keys}
        per_compound = []
        valid_n = 0

        for name, formula, sg in compounds:
            base_prompt = build_official_prompt(formula, sg)
            base_idx = encode_prompt(tokenizer, base_prompt, device)
            pred_a = greedy_full_a(model, tokenizer, base_idx)
            if not (len(pred_a) >= 5 and pred_a[1] == "."):
                continue
            valid_n += 1

            # Teacher-force the model's OWN predicted prefix up to each character position:
            # pos 0 -> d0, pos 1 -> '.', pos 2 -> d1, pos 3 -> d2, pos 4 -> d3
            prefixes = ["", pred_a[:1], pred_a[:2], pred_a[:3], pred_a[:4]]
            targets = [pred_a[0], pred_a[1], pred_a[2], pred_a[3], pred_a[4]]
            comp_record = {"name": name, "pred_a": pred_a}

            for k, pref, tgt_ch in zip(digit_keys, prefixes, targets):
                idx = encode_prompt(tokenizer, base_prompt + pref, device)
                tgt_id = tokenizer.encode([tgt_ch])[0]
                p_raw, p_tuned = get_layer_probs(model, translators, idx)

                for l in range(n_layer):
                    if int(torch.argmax(p_raw[l])) == tgt_id:
                        raw_acc[k][l] += 1.0
                    if int(torch.argmax(p_tuned[l])) == tgt_id:
                        tuned_acc[k][l] += 1.0
                    raw_prob[k][l] += p_raw[l][tgt_id].item() * 100.0
                    tuned_prob[k][l] += p_tuned[l][tgt_id].item() * 100.0

                comp_record[k] = {
                    "target": tgt_ch,
                    "penult_raw_prob": p_raw[-2][tgt_id].item() * 100.0,
                    "penult_tuned_prob": p_tuned[-2][tgt_id].item() * 100.0,
                    "final_prob": p_raw[-1][tgt_id].item() * 100.0,
                }
            per_compound.append(comp_record)

        for k in digit_keys:
            for l in range(n_layer):
                raw_acc[k][l] = 100.0 * raw_acc[k][l] / valid_n
                tuned_acc[k][l] = 100.0 * tuned_acc[k][l] / valid_n
                raw_prob[k][l] = raw_prob[k][l] / valid_n
                tuned_prob[k][l] = tuned_prob[k][l] / valid_n

        return {
            "n_compounds": valid_n,
            "raw_top1_acc_pct": raw_acc,
            "tuned_top1_acc_pct": tuned_acc,
            "raw_mean_prob_pct": raw_prob,
            "tuned_mean_prob_pct": tuned_prob,
            "per_compound": per_compound,
        }

    heldout6 = [(n, f, sg) for n, f, sg, _ in TEST_COMPOUNDS_6]
    all20 = [(n, f, sg) for _, n, f, sg, _ in CRYSTALS_20]

    digits_6 = eval_digit_set(heldout6)
    digits_20 = eval_digit_set(all20)

    print(f"\n  3B. Digit-by-Digit Emergence on 20 Real Crystals (Tuned Lens Top-1 Match % with Final Model):")
    print(f"      {'Layer':<8}{'d0 (int)':>11}{'. (dot)':>11}{'d1 (0.X)':>11}{'d2 (0.0X)':>11}{'d3 (0.00X)':>12}     {'Raw . %':>9}")
    for l in range(n_layer):
        print(
            f"      L{l:<7d}"
            f"{digits_20['tuned_top1_acc_pct']['d0'][l]:10.1f}%"
            f"{digits_20['tuned_top1_acc_pct']['dot'][l]:10.1f}%"
            f"{digits_20['tuned_top1_acc_pct']['d1'][l]:10.1f}%"
            f"{digits_20['tuned_top1_acc_pct']['d2'][l]:10.1f}%"
            f"{digits_20['tuned_top1_acc_pct']['d3'][l]:11.1f}%"
            f"     {digits_20['raw_top1_acc_pct']['dot'][l]:8.1f}%"
        )

    # --- 3C: Final-Layer Linear Alignment Replacement (skip L_{N-1}, apply T_{N-2}) ---
    t_penult = translators[n_layer - 2]
    valid_replaced = 0
    drifts_replaced = []
    d1_match = 0
    d2_match = 0
    samples_3c = []

    for _, name, formula, sg, _ in CRYSTALS_20:
        idx = encode_prompt(tokenizer, build_official_prompt(formula, sg), device)
        full_s = greedy_full_a(model, tokenizer, idx)
        full_v = float(full_s)
        rep_s, rep_v = generate_with_last_layer_replaced(model, t_penult, tokenizer, idx)
        if rep_v is not None:
            valid_replaced += 1
            drifts_replaced.append(abs(rep_v - full_v))
            if len(rep_s) >= 3 and len(full_s) >= 3 and rep_s[2] == full_s[2]:
                d1_match += 1
            if len(rep_s) >= 4 and len(full_s) >= 4 and rep_s[3] == full_s[3]:
                d2_match += 1
        samples_3c.append({"name": name, "full": full_s, "replaced": rep_s})

    med_rep = statistics.median(drifts_replaced) if drifts_replaced else None
    mean_rep = (sum(drifts_replaced) / len(drifts_replaced)) if drifts_replaced else None

    print(f"\n  3C. Final-Layer Replacement (Skip L{n_layer-1}, apply single linear matrix T_{n_layer-2}):")
    print(
        f"      Valid floats: {valid_replaced}/20 ({100.0 * valid_replaced / 20:.0f}%)     "
        f"Median |da|: {med_rep:.3f} A     Mean |da|: {mean_rep:.3f} A     "
        f"d1 exact: {d1_match}/20     d2 exact: {d2_match}/20"
    )
    print(f"\n  Finished {label} in {time.time() - t0:.1f}s.")

    del model, translators
    if device == "mps":
        torch.mps.empty_cache()

    return {
        "size": size,
        "n_layer": n_layer,
        "tuned_lens_meta": {
            "n_train_cifs": meta.get("n_train_cifs"),
            "n_train_tokens": meta.get("n_train_tokens"),
            "val_kl": {str(k): list(v) for k, v in meta.get("val_kl", {}).items()},
        },
        "cross_swap": {
            "mean_tvd_per_layer": mean_tvd_per_layer,
            "swaps": swap_results,
        },
        "digits_heldout6": digits_6,
        "digits_all20": digits_20,
        "last_layer_linear_replacement": {
            "valid_count": valid_replaced,
            "valid_rate_pct": 100.0 * valid_replaced / 20.0,
            "median_drift_A": med_rep,
            "mean_drift_A": mean_rep,
            "d1_exact_count": d1_match,
            "d2_exact_count": d2_match,
            "samples": samples_3c,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Tuned Lens symmetry & digit comparison (25M vs 200M).")
    parser.add_argument("--retrain-large", action="store_true", help="Force retraining 200M Tuned Lens.")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    tokenizer = CIFTokenizer()

    results = {
        "small": run_lens_for_model("small", tokenizer, retrain_large=False),
        "large": run_lens_for_model("large", tokenizer, retrain_large=args.retrain_large),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Experiment 3 metrics to {OUT_JSON}")


if __name__ == "__main__":
    main()
