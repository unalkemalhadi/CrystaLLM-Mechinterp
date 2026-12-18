"""Step 4: Simple, transparent single-feature causal verification on held-out crystals.

Tests whether the cleanest crystallographic concepts discovered by the TopK SAE
(F702/F316 for gamma=120 deg, F1753/F946 for lattice size `a`, F1557/F624 for
cubic `b = a` symmetry) actually CAUSALLY steer live CrystaLLM predictions
when added/removed at Layer 5, compared against random SAE features of equal norm.
"""
import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

SAE_DIR = os.path.dirname(os.path.abspath(__file__))
CRYSTALLM_ROOT = os.path.abspath(os.path.join(SAE_DIR, "..", ".."))
if CRYSTALLM_ROOT not in sys.path:
    sys.path.insert(0, CRYSTALLM_ROOT)

from crystallm import CIFTokenizer, GPT, GPTConfig

CACHE_DIR = os.path.join(SAE_DIR, "cache")
RESULTS_DIR = os.path.join(SAE_DIR, "results")
CKPT_PATH = os.path.join(CRYSTALLM_ROOT, "crystallm_v1_small", "ckpt.pt")

sys.path.insert(0, SAE_DIR)
from importlib import import_module
TopKSAE = import_module("02_train_sae").TopKSAE


def load_model_and_sae(device: str):
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model_args = dict(ckpt["model_args"])
    model_args["dropout"] = 0.0
    model = GPT(GPTConfig(**model_args))
    sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd)
    model.to(device).float().eval()
    for block in model.transformer.h:
        block.attn.dropout = 0.0
    for p in model.parameters():
        p.requires_grad = False

    sae_ckpt = torch.load(os.path.join(RESULTS_DIR, "sae_l5_top16.pt"), map_location=device, weights_only=False)
    cfg = sae_ckpt["config"]
    sae = TopKSAE(d_in=cfg["d_in"], n_features=cfg["n_features"], k=cfg["k"]).to(device)
    sae.load_state_dict(sae_ckpt["state_dict"])
    sae.eval()
    return model, sae, cfg["target_layer"]


@torch.no_grad()
def forward_with_l5_steer(
    model: GPT,
    token_ids: List[int],
    pos_idx: int,
    target_layer: int,
    delta_vec: torch.Tensor,  # shape (512,) or None
    device: str,
) -> torch.Tensor:
    """Run prefix up to pos_idx (inclusive), add delta_vec at Layer 5 (pos_idx only), return next-token logits."""
    prefix = token_ids[: pos_idx + 1]
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    T = ids.shape[1]
    pos = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)

    h = model.transformer.wte(ids) + model.transformer.wpe(pos)
    for l_idx in range(len(model.transformer.h)):
        h = model.transformer.h[l_idx](h)
        if l_idx == target_layer and delta_vec is not None:
            h = h.clone()
            h[0, -1] = h[0, -1] + delta_vec
    h = model.transformer.ln_f(h)
    logits = model.lm_head(h)[0, -1]  # (V,)
    return logits


@torch.no_grad()
def forward_with_sae_ablate(
    model: GPT,
    sae: TopKSAE,
    token_ids: List[int],
    pos_idx: int,
    target_layer: int,
    ablate_fids: List[int],
    device: str,
) -> torch.Tensor:
    """Splice SAE at Layer 5 (pos_idx only), optionally zeroing specific feature IDs, return next-token logits."""
    prefix = token_ids[: pos_idx + 1]
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    T = ids.shape[1]
    pos = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)

    h = model.transformer.wte(ids) + model.transformer.wpe(pos)
    for l_idx in range(len(model.transformer.h)):
        h = model.transformer.h[l_idx](h)
        if l_idx == target_layer:
            x_last = h[0, -1:].clone()
            f, _, _ = sae.encode(x_last)
            if ablate_fids:
                f = f.clone()
                for fid in ablate_fids:
                    f[:, fid] = 0.0
            h = h.clone()
            h[0, -1:] = sae.decode(f)
    h = model.transformer.ln_f(h)
    logits = model.lm_head(h)[0, -1]
    return logits


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = CIFTokenizer()
    model, sae, target_layer = load_model_and_sae(device)

    with open(os.path.join(CACHE_DIR, "test_meta.json")) as f:
        meta = json.load(f)
    crystals = meta["crystals"]

    # Unit-norm decoder directions W_dec[:, j]
    W_dec = sae.W_dec.detach()  # (512, 2048)
    rng = np.random.RandomState(123)
    rand_fids = [int(x) for x in rng.choice(2048, size=10, replace=False)]

    id_1 = tok.token_to_id["1"]
    id_9 = tok.token_to_id["9"]
    digit_ids = [tok.token_to_id[str(d)] for d in range(1, 10)]
    digit_vals = torch.tensor(list(range(1, 10)), dtype=torch.float32, device=device)

    results = {"random_control_fids": rand_fids}

    # ==================================================================
    # CAUSAL TEST 1: Angle Geometry (90 deg <-> 120 deg) via F702 & F316
    # ==================================================================
    c_120 = [r for r in crystals if r["is_gamma_120"]][:25]
    c_90 = [r for r in crystals if not r["is_non_orthogonal"]][:25]
    print(f"\n=== CAUSAL TEST 1: Gamma Angle (90 vs 120 deg) — F702 & F316 ===")

    # 1A: Ablate F702 / F316 on gamma=120 crystals inside SAE
    ablation_120 = {}
    for label, fids in [
        ("sae_clean", []),
        ("ablate_F702", [702]),
        ("ablate_F316", [316]),
        ("ablate_F702_F316", [702, 316]),
        ("ablate_2_random", rand_fids[:2]),
    ]:
        p1s, p9s, ldiffs = [], [], []
        for rec in c_120:
            logits = forward_with_sae_ablate(model, sae, rec["token_ids"], rec["pos_gamma"], target_layer, fids, device)
            probs = F.softmax(logits, dim=-1)
            p1s.append(probs[id_1].item())
            p9s.append(probs[id_9].item())
            ldiffs.append((logits[id_1] - logits[id_9]).item())
        ablation_120[label] = {
            "mean_P_120": round(float(np.mean(p1s)), 4),
            "mean_P_90": round(float(np.mean(p9s)), 4),
            "mean_logit_1_minus_9": round(float(np.mean(ldiffs)), 3),
            "frac_flipped_to_90": round(float(np.mean([p9 > p1 for p1, p9 in zip(p1s, p9s)])), 3),
        }
        print(f"  [120->90 Ablation] {label:18s}: P('1')={ablation_120[label]['mean_P_120']:.3f} | P('9')={ablation_120[label]['mean_P_90']:.3f} | logit(1-9)={ablation_120[label]['mean_logit_1_minus_9']:+.2f} | flipped={ablation_120[label]['frac_flipped_to_90']*100:.1f}%")

    # 1B: Inject F702 / F316 into gamma=90 crystals (pure orthogonal crystals -> steer toward 120 deg!)
    steer_90_to_120 = {}
    alphas_1 = [0.0, 5.0, 10.0, 15.0, 20.0]
    for label, vec in [
        ("F702", W_dec[:, 702]),
        ("F316", W_dec[:, 316]),
        ("F702+F316_norm", F.normalize(W_dec[:, 702] + W_dec[:, 316], dim=0)),
        ("random_ctrl_mean", None),
    ]:
        rows = []
        for alpha in alphas_1:
            p1s, p9s, ldiffs = [], [], []
            if vec is not None:
                dv = alpha * vec if alpha != 0.0 else None
                for rec in c_90:
                    logits = forward_with_l5_steer(model, rec["token_ids"], rec["pos_gamma"], target_layer, dv, device)
                    probs = F.softmax(logits, dim=-1)
                    p1s.append(probs[id_1].item())
                    p9s.append(probs[id_9].item())
                    ldiffs.append((logits[id_1] - logits[id_9]).item())
            else:
                for rfid in rand_fids[:5]:
                    dv = alpha * W_dec[:, rfid] if alpha != 0.0 else None
                    for rec in c_90:
                        logits = forward_with_l5_steer(model, rec["token_ids"], rec["pos_gamma"], target_layer, dv, device)
                        probs = F.softmax(logits, dim=-1)
                        p1s.append(probs[id_1].item())
                        p9s.append(probs[id_9].item())
                        ldiffs.append((logits[id_1] - logits[id_9]).item())
            rows.append({
                "alpha": alpha,
                "mean_P_120": round(float(np.mean(p1s)), 4),
                "mean_P_90": round(float(np.mean(p9s)), 4),
                "mean_logit_1_minus_9": round(float(np.mean(ldiffs)), 3),
                "frac_flipped_to_120": round(float(np.mean([p1 > p9 for p1, p9 in zip(p1s, p9s)])), 3),
            })
        steer_90_to_120[label] = rows
        r20 = rows[-1]
        r0 = rows[0]
        print(f"  [90->120 Steer @a=20] {label:16s}: P('1') {r0['mean_P_120']:.3f} -> {r20['mean_P_120']:.3f} | logit(1-9) {r0['mean_logit_1_minus_9']:+.2f} -> {r20['mean_logit_1_minus_9']:+.2f} | flipped={r20['frac_flipped_to_120']*100:.1f}%")

    results["test1_gamma_angle"] = {
        "n_120": len(c_120),
        "n_90": len(c_90),
        "ablation_on_120_crystals": ablation_120,
        "steering_on_90_crystals": steer_90_to_120,
    }

    # ==================================================================
    # CAUSAL TEST 2: Continuous Lattice Constant `a` via F1753 & F946
    # ==================================================================
    # Pick 40 held-out crystals with single-digit a in [3.0, 8.9] so expected first digit is clean
    c_lat = [r for r in crystals if 3.0 <= r["a"] < 9.0][:40]
    alphas_2 = [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0]
    print(f"\n=== CAUSAL TEST 2: Lattice Size `a` (N={len(c_lat)}) — F1753 (large) & F946 (small) ===")

    steer_a = {}
    for label, fid in [("F1753_large_vol", 1753), ("F946_small_a", 946), ("random_ctrl_5", -1)]:
        rows = []
        for alpha in alphas_2:
            exp_digits = []
            if fid >= 0:
                dv = alpha * W_dec[:, fid] if alpha != 0.0 else None
                for rec in c_lat:
                    logits = forward_with_l5_steer(model, rec["token_ids"], rec["pos_cell_a"], target_layer, dv, device)
                    d_probs = F.softmax(logits[digit_ids], dim=-1)
                    exp_digits.append(float((d_probs * digit_vals).sum().item()))
            else:
                for rfid in rand_fids[:5]:
                    dv = alpha * W_dec[:, rfid] if alpha != 0.0 else None
                    for rec in c_lat:
                        logits = forward_with_l5_steer(model, rec["token_ids"], rec["pos_cell_a"], target_layer, dv, device)
                        d_probs = F.softmax(logits[digit_ids], dim=-1)
                        exp_digits.append(float((d_probs * digit_vals).sum().item()))
            rows.append({
                "alpha": alpha,
                "mean_expected_digit": round(float(np.mean(exp_digits)), 4),
            })
        steer_a[label] = rows
        d_neg = rows[0]["mean_expected_digit"]
        d_zero = rows[3]["mean_expected_digit"]
        d_pos = rows[-1]["mean_expected_digit"]
        print(f"  {label:18s}: E[d1] @-15={d_neg:.3f} | @0={d_zero:.3f} | @+15={d_pos:.3f} (span={d_pos - d_neg:+.3f})")

    results["test2_lattice_a"] = {
        "n_crystals": len(c_lat),
        "alphas": alphas_2,
        "steering": steer_a,
    }

    # ==================================================================
    # CAUSAL TEST 3: Cubic Equality (`b = a`) via F1557 & F624
    # ==================================================================
    # Pick 30 held-out NON-cubic crystals where first digit of a != first digit of b (and both 1..9)
    cell_b_id = tok.token_to_id["_cell_length_b"]
    c_noncubic_diff = []
    for rec in crystals:
        if rec["crystal_system"] == "Cubic":
            continue
        if not (2.0 <= rec["a"] < 10.0 and 2.0 <= rec["b"] < 10.0):
            continue
        da, db = int(rec["a"]), int(rec["b"])
        if da == db:
            continue
        tids = rec["token_ids"]
        try:
            pb = tids.index(cell_b_id) + 1  # space right before _cell_length_b value
        except ValueError:
            continue
        if pb < len(tids) and tids[pb] == tok.token_to_id[" "]:
            c_noncubic_diff.append((rec, pb, tok.token_to_id[str(da)], tok.token_to_id[str(db)]))
        if len(c_noncubic_diff) >= 30:
            break

    print(f"\n=== CAUSAL TEST 3: Cubic b=a Copying on Non-Cubic Crystals (N={len(c_noncubic_diff)}) — F1557 & F624 ===")
    steer_cubic = {}
    alphas_3 = [0.0, 5.0, 10.0, 15.0, 20.0]
    for label, fid in [("F1557_cubic", 1557), ("F624_cubic_b", 624), ("random_ctrl_5", -1)]:
        rows = []
        for alpha in alphas_3:
            pa_list, pb_list, ldiff_list = [], [], []
            fids_to_run = [fid] if fid >= 0 else rand_fids[:5]
            for f_run in fids_to_run:
                dv = alpha * W_dec[:, f_run] if alpha != 0.0 else None
                for rec, pb_pos, id_da, id_db in c_noncubic_diff:
                    logits = forward_with_l5_steer(model, rec["token_ids"], pb_pos, target_layer, dv, device)
                    probs = F.softmax(logits, dim=-1)
                    pa_list.append(probs[id_da].item())
                    pb_list.append(probs[id_db].item())
                    ldiff_list.append((logits[id_da] - logits[id_db]).item())
            rows.append({
                "alpha": alpha,
                "mean_P_copy_a": round(float(np.mean(pa_list)), 4),
                "mean_P_true_b": round(float(np.mean(pb_list)), 4),
                "mean_logit_a_minus_b": round(float(np.mean(ldiff_list)), 3),
                "frac_prefers_copy_a": round(float(np.mean([pa > pb for pa, pb in zip(pa_list, pb_list)])), 3),
            })
        steer_cubic[label] = rows
        r0, r20 = rows[0], rows[-1]
        print(f"  {label:16s}: P(copy a) {r0['mean_P_copy_a']:.3f} -> {r20['mean_P_copy_a']:.3f} | logit(a-b) {r0['mean_logit_a_minus_b']:+.2f} -> {r20['mean_logit_a_minus_b']:+.2f} | copy>b: {r0['frac_prefers_copy_a']*100:.0f}% -> {r20['frac_prefers_copy_a']*100:.0f}%")

    results["test3_cubic_b_equals_a"] = {
        "n_crystals": len(c_noncubic_diff),
        "alphas": alphas_3,
        "steering": steer_cubic,
    }

    out_path = os.path.join(RESULTS_DIR, "causal_check.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved causal check results to {out_path}")


if __name__ == "__main__":
    main()
