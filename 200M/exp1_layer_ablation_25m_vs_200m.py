"""
Experiment 1: All-Layer Bypass Ablation Comparison (CrystaLLM-25M vs. CrystaLLM-200M).

Purpose:
    Tests single-layer bypass ablation across all layers of CrystaLLM-small (L0-L7)
    and CrystaLLM-large (L0-L15) on 20 naturally occurring crystals spanning 5 families.
    Measures Valid CIF Float Rate (%), continuous physical drift |a_ablate - a_full| (A),
    and first-digit survival (%) to compare how early-layer parsing, middle-layer
    redundancy, and final-layer sensitivity change when scaling from 25M to 200M.

Usage:
    python exp1_layer_ablation_25m_vs_200m.py
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from common_200m import (
    CRYSTALS_20,
    DIR_200M,
    SEED,
    VALID_FLOAT_RE,
    build_official_prompt,
    encode_prompt,
    load_model,
)
from crystallm import CIFTokenizer

OUT_JSON = DIR_200M / "results_exp1_ablation.json"


@torch.no_grad()
def forward_bypass(model, idx: torch.Tensor, skip_layers: set[int]) -> torch.Tensor:
    """Runs one forward pass while skipping every layer index in `skip_layers`."""
    idx_cond = idx[:, -model.config.block_size:]
    _, t = idx_cond.size()
    pos = torch.arange(0, t, dtype=torch.long, device=idx_cond.device).unsqueeze(0)
    x = model.transformer.wte(idx_cond) + model.transformer.wpe(pos)
    for i, block in enumerate(model.transformer.h):
        if i in skip_layers:
            continue
        x = block(x)
    x = model.transformer.ln_f(x)
    return model.lm_head(x[:, [-1], :])[:, -1, :]


@torch.no_grad()
def generate_lattice_a(model, tokenizer: CIFTokenizer, idx: torch.Tensor, skip_layers: set[int], steps: int = 7):
    """Greedily generates `_cell_length_a` and returns (raw_str, float_or_None, first_tok)."""
    first_logits = forward_bypass(model, idx, skip_layers)[0]
    first_tok = tokenizer.decode([torch.argmax(first_logits).item()])

    curr = idx.clone()
    for _ in range(steps):
        logits = forward_bypass(model, curr, skip_layers)[0]
        nxt = torch.argmax(logits).view(1, 1)
        curr = torch.cat([curr, nxt], dim=1)

    text = tokenizer.decode(curr[0].tolist())
    raw_str = text.split("_cell_length_a ")[-1].split("\n")[0].strip()
    val = None
    if VALID_FLOAT_RE.match(raw_str):
        v = float(raw_str)
        if 1.5 <= v <= 20.0:
            val = v
    return raw_str, val, first_tok


def run_ablation_for_model(size: str, tokenizer: CIFTokenizer) -> dict:
    """Runs full + single-layer bypass ablation across all 20 crystals for one model size."""
    t0 = time.time()
    model, gptconf, device = load_model(size)
    n_layers = gptconf.n_layer
    label = "25M (8L)" if size == "small" else "200M (16L)"

    print("\n" + "=" * 86)
    print(f"EXPERIMENT 1: LAYER-BYPASS ABLATION     CrystaLLM-{label}     device = {device}")
    print("=" * 86)

    prompts = [
        (fam, name, formula, sg, exp_a, encode_prompt(tokenizer, build_official_prompt(formula, sg), device))
        for fam, name, formula, sg, exp_a in CRYSTALS_20
    ]

    # Baseline full model
    baselines = []
    for fam, name, formula, sg, exp_a, idx in prompts:
        raw_s, val, first_t = generate_lattice_a(model, tokenizer, idx, set())
        assert val is not None, f"Baseline failed on {size} {name}: {raw_s!r}"
        baselines.append({
            "family": fam,
            "name": name,
            "space_group": sg,
            "exp_a": exp_a,
            "full_a": val,
            "full_raw": raw_s,
            "full_first": first_t,
            "err_vs_exp": abs(val - exp_a),
        })

    mean_exp_mae = sum(b["err_vs_exp"] for b in baselines) / len(baselines)
    print(f"  Full model baseline:  20/20 valid    MAE vs experimental a = {mean_exp_mae:.3f} A\n")
    print(f"  {'Condition':<12}{'Valid Rate':>14}{'Mean |da| (A)':>16}{'Median |da|':>14}{'Max |da|':>12}{'1st-Digit Acc':>16}")
    print("-" * 86)

    layer_stats = []
    for l in range(n_layers):
        drifts = []
        valid_count = 0
        first_ok = 0
        per_family_drifts = {}
        raw_samples = []

        for (fam, name, formula, sg, exp_a, idx), base in zip(prompts, baselines):
            raw_s, val, first_t = generate_lattice_a(model, tokenizer, idx, {l})
            if first_t == base["full_first"]:
                first_ok += 1
            if val is not None:
                valid_count += 1
                d = abs(val - base["full_a"])
                drifts.append(d)
                per_family_drifts.setdefault(fam, []).append(d)
            raw_samples.append({"name": name, "raw": raw_s, "val": val})

        valid_pct = 100.0 * valid_count / len(prompts)
        first_pct = 100.0 * first_ok / len(prompts)
        mean_d = sum(drifts) / len(drifts) if drifts else None
        med_d = statistics.median(drifts) if drifts else None
        max_d = max(drifts) if drifts else None

        fam_means = {
            fam: (sum(vals) / len(vals) if vals else None)
            for fam, vals in per_family_drifts.items()
        }

        m_str = f"{mean_d:8.3f}" if mean_d is not None else "collapse"
        med_str = f"{med_d:8.3f}" if med_d is not None else "collapse"
        max_str = f"{max_d:8.3f}" if max_d is not None else "collapse"
        print(
            f"  L{l:<2d} off     "
            f"{valid_pct:6.1f}% ({valid_count:2d}/20)"
            f"{m_str:>16}{med_str:>14}{max_str:>12}{first_pct:15.1f}%"
        )

        layer_stats.append({
            "layer": l,
            "rel_depth": l / (n_layers - 1),
            "valid_count": valid_count,
            "valid_rate_pct": valid_pct,
            "mean_drift_A": mean_d,
            "median_drift_A": med_d,
            "max_drift_A": max_d,
            "first_digit_acc_pct": first_pct,
            "family_mean_drift_A": fam_means,
            "samples": raw_samples,
        })

    # Multi-layer late bypass check (does 200M need skipping last 2 layers to match L7?)
    late_checks = []
    for k in [1, 2, 3]:
        if k >= n_layers:
            continue
        skip_set = set(range(n_layers - k, n_layers))
        valid_count = 0
        drifts = []
        first_ok = 0
        for (_, name, _, _, _, idx), base in zip(prompts, baselines):
            _, val, first_t = generate_lattice_a(model, tokenizer, idx, skip_set)
            if first_t == base["full_first"]:
                first_ok += 1
            if val is not None:
                valid_count += 1
                drifts.append(abs(val - base["full_a"]))
        late_checks.append({
            "skipped_last_k": k,
            "skipped_layers": sorted(skip_set),
            "valid_rate_pct": 100.0 * valid_count / len(prompts),
            "mean_drift_A": (sum(drifts) / len(drifts)) if drifts else None,
            "first_digit_acc_pct": 100.0 * first_ok / len(prompts),
        })

    print("\n  Late multi-layer bypass check:")
    for lc in late_checks:
        md = f"{lc['mean_drift_A']:.3f} A" if lc["mean_drift_A"] is not None else "collapse"
        print(
            f"    Skip last {lc['skipped_last_k']} ({lc['skipped_layers']}):   "
            f"valid = {lc['valid_rate_pct']:5.1f}%     mean |da| = {md:<10}     1st-digit = {lc['first_digit_acc_pct']:5.1f}%"
        )

    print(f"\n  Finished {label} in {time.time() - t0:.1f}s.")
    del model
    if device == "mps":
        torch.mps.empty_cache()

    return {
        "size": size,
        "n_layer": n_layers,
        "n_head": gptconf.n_head,
        "n_embd": gptconf.n_embd,
        "baseline_mae_vs_exp_A": mean_exp_mae,
        "baselines": baselines,
        "layers": layer_stats,
        "late_multi_layer_bypass": late_checks,
    }


def main():
    torch.manual_seed(SEED)
    tokenizer = CIFTokenizer()

    results = {
        "small": run_ablation_for_model("small", tokenizer),
        "large": run_ablation_for_model("large", tokenizer),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Experiment 1 metrics to {OUT_JSON}")


if __name__ == "__main__":
    main()
