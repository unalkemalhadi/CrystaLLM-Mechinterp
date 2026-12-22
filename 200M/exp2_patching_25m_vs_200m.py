"""
Experiment 2: Layer-wise Attention vs. MLP Activation Patching (CrystaLLM-25M vs. 200M).

Purpose:
    Runs causal denoising activation patching at the final token (t=-1) across every
    layer of CrystaLLM-small (L0-L7) and CrystaLLM-large (L0-L15) on 5 length-matched
    tasks covering chemistry (Tasks 1-3), space-group symmetry (Task 4), and in-context
    lattice copying (Task 5). Also measures path-isolated Pure Direct Attn vs. Pure Direct
    MLP and head-level patching on the peak symmetry and copying layers of 200M.

Usage:
    python exp2_patching_25m_vs_200m.py
"""

from __future__ import annotations

import json
import time

import torch

from common_200m import (
    DIR_200M,
    SEED,
    build_patching_tasks,
    encode_prompt,
    load_model,
)
from crystallm import CIFTokenizer

OUT_JSON = DIR_200M / "results_exp2_patching.json"


@torch.no_grad()
def capture_sublayers(model, idx: torch.Tensor):
    """Captures attn, mlp, block residual, and per-head pre-projection states."""
    cache = {"attn": {}, "mlp": {}, "resid": {}, "z": {}}
    handles = []

    for l, block in enumerate(model.transformer.h):
        def make_hook(kind: str, layer_idx: int):
            def fn(mod, inp, out):
                cache[kind][layer_idx] = out.detach().clone()
            return fn

        def make_pre_hook(layer_idx: int):
            def fn(mod, inp):
                cache["z"][layer_idx] = inp[0].detach().clone()
            return fn

        handles.append(block.attn.register_forward_hook(make_hook("attn", l)))
        handles.append(block.mlp.register_forward_hook(make_hook("mlp", l)))
        handles.append(block.register_forward_hook(make_hook("resid", l)))
        handles.append(block.attn.c_proj.register_forward_pre_hook(make_pre_hook(l)))

    try:
        logits, _ = model(idx)
    finally:
        for h in handles:
            h.remove()

    return logits[0, -1, :], cache


@torch.no_grad()
def patch_modules(model, base_idx: torch.Tensor, patches: list[tuple[str, int, torch.Tensor]], all_positions: bool = False):
    """Applies a list of (kind, layer_idx, replacement) hooks in one forward pass."""
    handles = []
    for kind, layer_idx, replacement in patches:
        block = model.transformer.h[layer_idx]
        module = block.attn if kind == "attn" else (block.mlp if kind == "mlp" else block)

        def make_hook(donor: torch.Tensor):
            def fn(mod, inp, out):
                if all_positions:
                    return donor.clone()
                patched = out.clone()
                patched[:, -1, :] = donor[:, -1, :]
                return patched
            return fn

        handles.append(module.register_forward_hook(make_hook(replacement)))

    try:
        logits, _ = model(base_idx)
    finally:
        for h in handles:
            h.remove()

    return logits[0, -1, :]


@torch.no_grad()
def patch_single_head(model, base_idx: torch.Tensor, layer_idx: int, head_idx: int, donor_z: torch.Tensor, head_dim: int):
    """Patches one attention head across all token positions at `c_proj` input."""
    start = head_idx * head_dim
    end = start + head_dim

    def pre_hook(mod, inp):
        z = inp[0].clone()
        z[:, :, start:end] = donor_z[:, :, start:end]
        return (z,)

    handle = model.transformer.h[layer_idx].attn.c_proj.register_forward_pre_hook(pre_hook)
    try:
        logits, _ = model(base_idx)
    finally:
        handle.remove()
    return logits[0, -1, :]


def recovery_pct(patched_logits: torch.Tensor, id_clean: int, id_corr: int, ld_clean: float, ld_corr: float) -> float:
    """Computes normalized denoising recovery (%): 0% = corrupted, 100% = clean."""
    ld = (patched_logits[id_clean] - patched_logits[id_corr]).item()
    return ((ld - ld_corr) / (ld_clean - ld_corr)) * 100.0


def fmt_pct(v: float) -> str:
    if abs(v) < 0.05:
        v = 0.0
    return f"{v:+6.1f}%"


def run_patching_for_model(size: str, tokenizer: CIFTokenizer) -> dict:
    """Runs Attn vs MLP patching + direct path decomposition + peak-layer head scan."""
    t0 = time.time()
    model, gptconf, device = load_model(size)
    n_layer = gptconf.n_layer
    n_head = gptconf.n_head
    head_dim = gptconf.n_embd // n_head
    label = "25M (8L)" if size == "small" else "200M (16L)"

    print("\n" + "=" * 86)
    print(f"EXPERIMENT 2: ATTN vs. MLP ACTIVATION PATCHING     CrystaLLM-{label}     device = {device}")
    print("=" * 86)

    tasks = build_patching_tasks()
    task_results = {}

    for task in tasks:
        clean_ids = encode_prompt(tokenizer, task["clean_prompt"], device)
        corr_ids = encode_prompt(tokenizer, task["corr_prompt"], device)
        assert clean_ids.shape == corr_ids.shape, f"Length mismatch in {task['name']}"

        clean_logits, clean_cache = capture_sublayers(model, clean_ids)
        corr_logits, corr_cache = capture_sublayers(model, corr_ids)

        pred_clean = tokenizer.decode([int(torch.argmax(clean_logits))])
        pred_corr = tokenizer.decode([int(torch.argmax(corr_logits))])

        # Use the model's actual predicted first digits whenever clean and corrupted differ
        if pred_clean != pred_corr:
            clean_tok, corr_tok = pred_clean, pred_corr
        else:
            clean_tok, corr_tok = task["clean_tok"], task["corr_tok"]
        id_clean = tokenizer.encode([clean_tok])[0]
        id_corr = tokenizer.encode([corr_tok])[0]

        ld_clean = (clean_logits[id_clean] - clean_logits[id_corr]).item()
        ld_corr = (corr_logits[id_clean] - corr_logits[id_corr]).item()

        attn_rec = []
        mlp_rec = []
        both_rec = []
        resid_rec = []

        for l in range(n_layer):
            sa = recovery_pct(
                patch_modules(model, corr_ids, [("attn", l, clean_cache["attn"][l])], all_positions=False),
                id_clean, id_corr, ld_clean, ld_corr,
            )
            sm = recovery_pct(
                patch_modules(model, corr_ids, [("mlp", l, clean_cache["mlp"][l])], all_positions=False),
                id_clean, id_corr, ld_clean, ld_corr,
            )
            sb = recovery_pct(
                patch_modules(
                    model, corr_ids,
                    [("attn", l, clean_cache["attn"][l]), ("mlp", l, clean_cache["mlp"][l])],
                    all_positions=False,
                ),
                id_clean, id_corr, ld_clean, ld_corr,
            )
            sr = recovery_pct(
                patch_modules(model, corr_ids, [("resid", l, clean_cache["resid"][l])], all_positions=False),
                id_clean, id_corr, ld_clean, ld_corr,
            )
            attn_rec.append(sa)
            mlp_rec.append(sm)
            both_rec.append(sb)
            resid_rec.append(sr)

        # Path-isolated direct contributions at final token (t=-1)
        pure_attn_patches = (
            [("attn", l, clean_cache["attn"][l]) for l in range(n_layer)]
            + [("mlp", l, corr_cache["mlp"][l]) for l in range(n_layer)]
        )
        pure_mlp_patches = (
            [("mlp", l, clean_cache["mlp"][l]) for l in range(n_layer)]
            + [("attn", l, corr_cache["attn"][l]) for l in range(n_layer)]
        )
        direct_attn = recovery_pct(
            patch_modules(model, corr_ids, pure_attn_patches, all_positions=False),
            id_clean, id_corr, ld_clean, ld_corr,
        )
        direct_mlp = recovery_pct(
            patch_modules(model, corr_ids, pure_mlp_patches, all_positions=False),
            id_clean, id_corr, ld_clean, ld_corr,
        )

        # Head-level scan on top-2 Attn layers for Task 4 (Space-Group) and Task 5 (Copying)
        head_scan = {}
        if task["id"] in {"task4", "task5"}:
            top_layers = sorted(range(n_layer), key=lambda x: abs(attn_rec[x]), reverse=True)[:2]
            for l in top_layers:
                h_scores = []
                for h in range(n_head):
                    lg = patch_single_head(model, corr_ids, l, h, clean_cache["z"][l], head_dim)
                    h_scores.append(recovery_pct(lg, id_clean, id_corr, ld_clean, ld_corr))
                head_scan[str(l)] = h_scores

        print(f"\n{task['name']}     {task['desc']}     T = {clean_ids.shape[1]}")
        print(
            f"  Preds: clean='{pred_clean}'  corr='{pred_corr}'     "
            f"Logit diff ('{clean_tok}'-'{corr_tok}'): clean={ld_clean:+.2f}   corr={ld_corr:+.2f}"
        )
        print(f"  {'Layer':<10}{'Attn':>10}{'MLP':>12}{'Attn+MLP':>14}{'Resid':>12}")
        for l in range(n_layer):
            print(
                f"  L{l:<9d}{fmt_pct(attn_rec[l]):>10}{fmt_pct(mlp_rec[l]):>12}"
                f"{fmt_pct(both_rec[l]):>14}{fmt_pct(resid_rec[l]):>12}"
            )
        print(f"  Direct Path (t=-1):   Pure Attn = {fmt_pct(direct_attn)}     Pure MLP = {fmt_pct(direct_mlp)}")

        if head_scan:
            for l_str, scores in head_scan.items():
                ranked = sorted(enumerate(scores), key=lambda kv: abs(kv[1]), reverse=True)[:4]
                top_txt = "   ".join(f"L{l_str}.H{h} ({s:+.1f}%)" for h, s in ranked)
                print(f"  Top Heads in L{l_str}:   {top_txt}")

        task_results[task["id"]] = {
            "name": task["name"],
            "short": task["short"],
            "desc": task["desc"],
            "clean_tok": clean_tok,
            "corr_tok": corr_tok,
            "pred_clean": pred_clean,
            "pred_corr": pred_corr,
            "ld_clean": ld_clean,
            "ld_corr": ld_corr,
            "attn": attn_rec,
            "mlp": mlp_rec,
            "attn_plus_mlp": both_rec,
            "resid": resid_rec,
            "pure_direct_attn": direct_attn,
            "pure_direct_mlp": direct_mlp,
            "peak_layer_head_scan": head_scan,
        }

    print(f"\n  Finished {label} in {time.time() - t0:.1f}s.")
    del model
    if device == "mps":
        torch.mps.empty_cache()

    return {
        "size": size,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_embd": gptconf.n_embd,
        "tasks": task_results,
    }


def main():
    torch.manual_seed(SEED)
    tokenizer = CIFTokenizer()

    results = {
        "small": run_patching_for_model("small", tokenizer),
        "large": run_patching_for_model("large", tokenizer),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Experiment 2 metrics to {OUT_JSON}")


if __name__ == "__main__":
    main()
