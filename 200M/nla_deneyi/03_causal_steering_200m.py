"""Step 3: Live Text-Edit Causal Steering on CrystaLLM-200M (Layer 11) vs. 200M TopK SAE.

Tests Anthropic's NLA text-editing steering mechanism (`Delta = AR(z_new) - AR(z_old)`) directly
inside live CrystaLLM-200M on the EXACT same held-out test crystals used in `exp4_sae_200m_train_eval.py`:

  Test 1 (Gamma = 90 <-> 120 deg, n=25 each)  : Bidirectional angle flipping via text edits
  Test 2 (Lattice Constant `a`, n=30)         : Continuous +/- steering + dose-response sweep
  Test 3 (Symmetry `b = a` Copying, n=30)     : Inducing `b = a` copying on Orthorhombic/Monoclinic crystals
  Test 4 (Monoclinic Beta > 90 deg, n=25 each): Bonus 4th concept — tilting orthogonal beta=90 -> >90 deg

For EVERY test, we compare:
  - AR-Finetuned (in-template full edit, minimal single-clause edit, AND strictly UNSEEN paraphrase edit!)
  - AR-Frozen (unseen paraphrase edit — zero encoder fine-tuning!)
  - Controls: Norm-matched random orthogonal text-edit diffs (5 pairs) & Shuffled-AR edit diff
  - Direct head-to-head table against 200M TopK SAE (`results_exp4_sae_200m.json`)
  - Geometric alignment: Cosine similarity & rank of `Delta_AR` against all 4,096 unsupervised 200M SAE features!
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

NLA_DIR = Path(__file__).resolve().parent
DIR_200M = NLA_DIR.parent
if str(DIR_200M) not in sys.path:
    sys.path.insert(0, str(DIR_200M))

from common_200m import SEED, load_model
from crystallm import CIFTokenizer
from exp4_sae_200m_train_eval import (
    D_MODEL,
    N_FEATURES,
    SAE_CKPT_PATH,
    TARGET_LAYER,
    TOP_K,
    TopKSAE,
    forward_steer_l11,
    greedy_generate_number_steered,
)
from nla_captions import STEERING_TEXT_PAIRS

# Import TextARModel / MLPHead / predict helpers cleanly from 02_train_ar_200m.py
spec = importlib.util.spec_from_file_location("train_ar", str(NLA_DIR / "02_train_ar_200m.py"))
train_ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_ar)

CACHE_FILE = NLA_DIR / "cache" / "nla_200m_l11_data.pt"
RESULTS_DIR = NLA_DIR / "results"
AR_CKPT_FILE = RESULTS_DIR / "ar_200m_l11.pt"
SAE_RESULTS_FILE = DIR_200M / "results_exp4_sae_200m.json"
OUT_FILE = RESULTS_DIR / "step3_causal_steering.json"

# 5 unrelated / neutral counterfactual text pairs (same position, same structure, irrelevant edits)
# Plus random Gaussian norm-matched control vectors for strict null baseline
UNRELATED_PAIRS = {
    "gamma_120": [
        ("Position: cell_angle_gamma. Cubic crystal, orthogonal angle gamma = 90.0 deg, a = 4.50 A.",
         "Position: cell_angle_gamma. Cubic crystal, orthogonal angle gamma = 90.0 deg, a = 5.50 A."),
        ("Position: cell_angle_gamma. Orthorhombic crystal, orthogonal angle gamma = 90.0 deg, a = 5.00 A.",
         "Position: cell_angle_gamma. Tetragonal crystal, orthogonal angle gamma = 90.0 deg, a = 5.00 A."),
    ],
    "lattice_a": [
        ("Position: cell_length_a. Cubic crystal, medium lattice a = 5.00 A, oxide.",
         "Position: cell_length_a. Cubic crystal, medium lattice a = 5.00 A, halide."),
        ("Position: cell_length_a. Orthorhombic crystal, medium lattice a = 5.00 A, gamma = 90 deg.",
         "Position: cell_length_a. Tetragonal crystal, medium lattice a = 5.00 A, gamma = 90 deg."),
    ],
    "b_eq_a_copying": [
        ("Position: cell_length_b. Orthorhombic crystal, symmetry allows b different from a (no copy), oxide.",
         "Position: cell_length_b. Orthorhombic crystal, symmetry allows b different from a (no copy), halide."),
        ("Position: cell_length_b. Orthorhombic crystal, symmetry allows b different from a (no copy), a = 5.00 A.",
         "Position: cell_length_b. Orthorhombic crystal, symmetry allows b different from a (no copy), a = 5.20 A."),
    ],
    "beta_oblique": [
        ("Position: cell_angle_beta. Orthorhombic crystal, orthogonal angle beta = 90.0 deg, a = 4.50 A.",
         "Position: cell_angle_beta. Orthorhombic crystal, orthogonal angle beta = 90.0 deg, a = 5.50 A."),
        ("Position: cell_angle_beta. Cubic crystal, orthogonal angle beta = 90.0 deg, a = 5.00 A.",
         "Position: cell_angle_beta. Tetragonal crystal, orthogonal angle beta = 90.0 deg, a = 5.00 A."),
    ],
}


def compute_delta_ft(ar_model, hf_tok, z_old: str, z_new: str, device: str) -> torch.Tensor:
    vecs = train_ar.predict_ar_texts(ar_model, hf_tok, [z_old, z_new], device)
    return (vecs[1] - vecs[0]).to(device)


def compute_delta_frozen(frozen_enc, head, hf_tok, z_old: str, z_new: str, device: str) -> torch.Tensor:
    embs = train_ar.encode_frozen_texts(frozen_enc, hf_tok, [z_old, z_new], device).to(device)
    with torch.no_grad():
        vecs = head(embs)
    return (vecs[1] - vecs[0]).detach()


def make_random_unit_controls(n: int = 5, d: int = D_MODEL, seed: int = SEED, device: str = "cpu") -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed + 1234)
    vecs = torch.randn(n, d, generator=g)
    vecs = F.normalize(vecs, p=2, dim=-1).to(device)
    return [vecs[i] for i in range(n)]


def sae_alignment(delta_vec: torch.Tensor, W_dec: torch.Tensor, expected_fid: int | None = None) -> dict:
    """Computes cosine similarity of Delta_AR against all 4,096 unit-norm 200M SAE decoder vectors."""
    d_unit = F.normalize(delta_vec.detach().cpu().float(), p=2, dim=-1)
    cos_all = torch.mv(W_dec.t().cpu().float(), d_unit)  # [4096]
    abs_cos = cos_all.abs()
    top_vals, top_idx = torch.topk(abs_cos, 10)
    top_list = [
        {"feature_id": int(idx.item()), "cosine": float(cos_all[idx].item()), "abs_cosine": float(val.item())}
        for val, idx in zip(top_vals, top_idx)
    ]
    res = {"delta_norm": float(delta_vec.norm().item()), "top10_sae_features": top_list}
    if expected_fid is not None:
        exp_cos = float(cos_all[expected_fid].item())
        rank = int((abs_cos > abs(exp_cos)).sum().item()) + 1
        res["expected_sae_fid"] = expected_fid
        res["expected_sae_cosine"] = exp_cos
        res["expected_sae_rank_of_4096"] = rank
    return res


def eval_gamma_steering(model, tokenizer, cifs_90, cifs_120, delta: torch.Tensor, scales: list[float], device: str) -> dict:
    id_1 = tokenizer.encode(["1"])[0]
    id_9 = tokenizer.encode(["9"])[0]
    d_norm = float(delta.norm().item())
    sweep = []
    for alpha in scales:
        p1_90, flip_90, lg_90 = [], [], []
        for rec in cifs_90:
            lg = forward_steer_l11(model, rec["token_ids"], rec["pos_gamma"], alpha * delta, device)
            probs = F.softmax(lg, dim=-1)
            p1 = probs[id_1].item() * 100.0
            p1_90.append(p1)
            flip_90.append(100.0 if int(torch.argmax(lg)) == id_1 else 0.0)
            lg_90.append((lg[id_1] - lg[id_9]).item())

        p1_120, flip_120, lg_120 = [], [], []
        for rec in cifs_120:
            lg = forward_steer_l11(model, rec["token_ids"], rec["pos_gamma"], -alpha * delta, device)
            probs = F.softmax(lg, dim=-1)
            p1 = probs[id_1].item() * 100.0
            p1_120.append(p1)
            flip_120.append(100.0 if int(torch.argmax(lg)) == id_9 else 0.0)
            lg_120.append((lg[id_1] - lg[id_9]).item())

        sweep.append(
            {
                "alpha": alpha,
                "injected_norm": round(alpha * d_norm, 2),
                "on_90_mean_p120_pct": float(np.mean(p1_90)),
                "on_90_flip_to_120_pct": float(np.mean(flip_90)),
                "on_90_mean_logit_1_minus_9": float(np.mean(lg_90)),
                "on_120_mean_p120_pct": float(np.mean(p1_120)),
                "on_120_flip_to_90_pct": float(np.mean(flip_120)),
                "on_120_mean_logit_1_minus_9": float(np.mean(lg_120)),
            }
        )
    return {"delta_norm": round(d_norm, 2), "sweep": sweep}


def eval_lattice_a_steering(model, tokenizer, cifs_a, delta: torch.Tensor, scales: list[float], device: str) -> dict:
    d_norm = float(delta.norm().item())
    # Baseline clean values
    base_vals = [
        greedy_generate_number_steered(model, tokenizer, rec["token_ids"], rec["pos_cell_a"], None, device)
        for rec in cifs_a
    ]
    sweep = []
    for alpha in scales:
        dp_list, dm_list = [], []
        for rec, v0 in zip(cifs_a, base_vals):
            if v0 is None:
                continue
            vp = greedy_generate_number_steered(model, tokenizer, rec["token_ids"], rec["pos_cell_a"], alpha * delta, device)
            vm = greedy_generate_number_steered(model, tokenizer, rec["token_ids"], rec["pos_cell_a"], -alpha * delta, device)
            if vp is not None:
                dp_list.append(vp - v0)
            if vm is not None:
                dm_list.append(vm - v0)
        sweep.append(
            {
                "alpha": alpha,
                "injected_norm": round(alpha * d_norm, 2),
                "mean_shift_plus_A": float(np.mean(dp_list)) if dp_list else 0.0,
                "median_shift_plus_A": float(np.median(dp_list)) if dp_list else 0.0,
                "n_valid_plus": len(dp_list),
                "mean_shift_minus_A": float(np.mean(dm_list)) if dm_list else 0.0,
                "median_shift_minus_A": float(np.median(dm_list)) if dm_list else 0.0,
                "n_valid_minus": len(dm_list),
            }
        )
    return {"delta_norm": round(d_norm, 2), "n_cifs": len(cifs_a), "sweep": sweep}


def eval_b_eq_a_steering(model, tokenizer, cifs_non_beq, delta: torch.Tensor, scales: list[float], device: str) -> dict:
    d_norm = float(delta.norm().item())
    sweep = []
    for alpha in scales:
        pa_list, top1_copy_list = [], []
        for rec in cifs_non_beq:
            id_a_dig = tokenizer.encode([str(int(rec["a"]))])[0]
            lg = forward_steer_l11(model, rec["token_ids"], rec["pos_cell_b"], alpha * delta, device)
            pa_list.append(F.softmax(lg, dim=-1)[id_a_dig].item() * 100.0)
            top1_copy_list.append(100.0 if int(torch.argmax(lg)) == id_a_dig else 0.0)
        sweep.append(
            {
                "alpha": alpha,
                "injected_norm": round(alpha * d_norm, 2),
                "mean_p_copy_a_pct": float(np.mean(pa_list)),
                "top1_copy_a_pct": float(np.mean(top1_copy_list)),
            }
        )
    return {"delta_norm": round(d_norm, 2), "n_cifs": len(cifs_non_beq), "sweep": sweep}


def eval_beta_steering(model, tokenizer, cifs_ortho_beta, cifs_mono_beta, delta: torch.Tensor, scales: list[float], device: str) -> dict:
    """Tests tilting beta = 90 deg -> oblique (>90 deg, first digit '1' e.g. 100-130) and vice versa."""
    id_1 = tokenizer.encode(["1"])[0]
    id_9 = tokenizer.encode(["9"])[0]
    d_norm = float(delta.norm().item())
    sweep = []
    for alpha in scales:
        p1_90, flip_90 = [], []
        for rec in cifs_ortho_beta:
            lg = forward_steer_l11(model, rec["token_ids"], rec["pos_beta"], alpha * delta, device)
            p1_90.append(F.softmax(lg, dim=-1)[id_1].item() * 100.0)
            flip_90.append(100.0 if int(torch.argmax(lg)) == id_1 else 0.0)

        p9_mono, flip_mono = [], []
        for rec in cifs_mono_beta:
            lg = forward_steer_l11(model, rec["token_ids"], rec["pos_beta"], -alpha * delta, device)
            p9_mono.append(F.softmax(lg, dim=-1)[id_9].item() * 100.0)
            flip_mono.append(100.0 if int(torch.argmax(lg)) == id_9 else 0.0)

        sweep.append(
            {
                "alpha": alpha,
                "injected_norm": round(alpha * d_norm, 2),
                "on_90_mean_p_oblique_pct": float(np.mean(p1_90)),
                "on_90_flip_to_oblique_pct": float(np.mean(flip_90)),
                "on_mono_mean_p90_pct": float(np.mean(p9_mono)),
                "on_mono_flip_to_90_pct": float(np.mean(flip_mono)),
            }
        )
    return {"delta_norm": round(d_norm, 2), "sweep": sweep}


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 88)
    print(f"NLA STEP 3: LIVE TEXT-EDIT CAUSAL STEERING ON CRYSTALLM-200M (LAYER {TARGET_LAYER}) vs. 200M SAE")
    print("=" * 88)

    data = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
    test_records = data["test_records"]
    ar_ckpt = torch.load(AR_CKPT_FILE, map_location="cpu", weights_only=False)
    sae_res = json.loads(SAE_RESULTS_FILE.read_text())

    # Load 200M SAE decoder weights for geometric alignment audit
    sae_ckpt = torch.load(SAE_CKPT_PATH, map_location="cpu", weights_only=False)
    W_dec = sae_ckpt["state_dict"]["W_dec"]  # [1024, 4096], unit norm columns

    # Load AR models on CPU (fast for ~20 short text prompts; keeps MPS 100% free for 200M CrystaLLM)
    hf_tok = AutoTokenizer.from_pretrained(ar_ckpt["encoder_name"])
    ar_ft = train_ar.TextARModel(ar_ckpt["encoder_name"], unfreeze_top_k=ar_ckpt["unfreeze_top_k"], d_out=D_MODEL)
    ar_ft.load_state_dict(ar_ckpt["ar_finetuned_state_dict"])
    ar_ft.eval()

    frozen_enc = AutoModel.from_pretrained(ar_ckpt["encoder_name"]).eval()
    head_frozen = train_ar.MLPHead(d_in=frozen_enc.config.hidden_size, d_hidden=1024, d_out=D_MODEL)
    head_frozen.load_state_dict(ar_ckpt["ar_frozen_head_state_dict"])
    head_frozen.eval()

    head_shuf = train_ar.MLPHead(d_in=frozen_enc.config.hidden_size, d_hidden=1024, d_out=D_MODEL)
    head_shuf.load_state_dict(ar_ckpt["ar_shuffled_head_state_dict"])
    head_shuf.eval()

    # Precompute all text-edit delta vectors on CPU first
    expected_sae_fids = {
        "gamma_120": 1304,
        "lattice_a": 2592,
        "b_eq_a_copying": 1234,
        "beta_oblique": 2143,
    }

    deltas_cpu = {}
    alignments = {}
    print("\n[1/5] Computing Text-Edit Delta Vectors & 4,096-Feature 200M SAE Alignment...")
    for task, pairs in STEERING_TEXT_PAIRS.items():
        deltas_cpu[task] = {}
        alignments[task] = {}
        for variant, (z0, z1) in pairs.items():
            d_ft = compute_delta_ft(ar_ft, hf_tok, z0, z1, "cpu")
            deltas_cpu[task][f"ft_{variant}"] = d_ft
            al = sae_alignment(d_ft, W_dec, expected_fid=expected_sae_fids[task])
            alignments[task][f"ft_{variant}"] = al
            top1 = al["top10_sae_features"][0]
            print(
                f"  {task:<15} {variant:<20} | ||Delta||={al['delta_norm']:5.1f} | "
                f"Top-1 SAE: F{top1['feature_id']} (cos={top1['cosine']:+.3f}) | "
                f"Target F{al['expected_sae_fid']}: cos={al['expected_sae_cosine']:+.3f} (rank #{al['expected_sae_rank_of_4096']}/4096)"
            )

        # Frozen AR on sameslot & unseen paraphrase + Shuffled AR on in_template_full
        z0_sp, z1_sp = pairs["sameslot_paraphrase"]
        deltas_cpu[task]["frozen_sameslot_paraphrase"] = compute_delta_frozen(frozen_enc, head_frozen, hf_tok, z0_sp, z1_sp, "cpu")
        z0_p, z1_p = pairs["unseen_paraphrase"]
        deltas_cpu[task]["frozen_unseen_paraphrase"] = compute_delta_frozen(frozen_enc, head_frozen, hf_tok, z0_p, z1_p, "cpu")
        z0_f, z1_f = pairs["in_template_full"]
        deltas_cpu[task]["shuffled_control"] = compute_delta_frozen(frozen_enc, head_shuf, hf_tok, z0_f, z1_f, "cpu")
        deltas_cpu[task]["unrelated_edits"] = [
            compute_delta_ft(ar_ft, hf_tok, u0, u1, "cpu") for u0, u1 in UNRELATED_PAIRS[task]
        ]

    # Free encoders before loading 200M CrystaLLM
    del ar_ft, frozen_enc, head_frozen, head_shuf

    # Load CrystaLLM-200M on MPS
    model, _, device = load_model("large")
    tokenizer = CIFTokenizer()
    rand_units = make_random_unit_controls(n=5, d=D_MODEL, seed=SEED, device=device)

    # Select EXACT same test crystal subsets as exp4_sae_200m_train_eval.py
    cifs_90 = [r for r in test_records if abs(r["gamma"] - 90.0) < 0.5][:25]
    cifs_120 = [r for r in test_records if r["is_gamma_120"]][:25]
    cifs_a = [r for r in test_records if 3.0 <= r["a"] <= 9.0][:30]
    cifs_non_beq = [
        r for r in test_records
        if r["crystal_system"] in ("Orthorhombic", "Monoclinic")
        and int(r["a"]) != int(r["b"])
        and 1 <= int(r["a"]) <= 9
        and 1 <= int(r["b"]) <= 9
        and r["pos_cell_b"] > 0
    ][:30]
    cifs_ortho_beta = [r for r in test_records if r["crystal_system"] in ("Cubic", "Orthorhombic", "Tetragonal") and abs(r["beta"] - 90.0) < 0.5][:25]
    cifs_mono_beta = [r for r in test_records if r["crystal_system"] == "Monoclinic" and r["beta"] > 100.0][:25]

    print(
        f"\n  Test Subsets (exact 200M SAE split): gamma90={len(cifs_90)}, gamma120={len(cifs_120)}, "
        f"lattice_a={len(cifs_a)}, non_beq={len(cifs_non_beq)}, beta90={len(cifs_ortho_beta)}, beta_mono={len(cifs_mono_beta)}"
    )

    results = {"sae_200m_reference": sae_res["causal_checks"], "sae_alignment": alignments}

    ALL_KEYS = [
        "ft_in_template_full",
        "ft_in_template_minimal",
        "ft_sameslot_paraphrase",
        "ft_unseen_paraphrase",
        "frozen_sameslot_paraphrase",
        "frozen_unseen_paraphrase",
        "shuffled_control",
    ]
    # ------------------------------------------------------------------
    # Test 1: Gamma = 90 <-> 120 deg
    # ------------------------------------------------------------------
    print("\n[2/5] Running Test 1: Gamma 90 <-> 120 deg (n=25 each)...")
    t1_res = {}
    for key in ALL_KEYS:
        d = deltas_cpu["gamma_120"][key].to(device)
        t1_res[key] = eval_gamma_steering(model, tokenizer, cifs_90, cifs_120, d, [0.0, 1.0, 2.0, 3.0, 4.0], device)
    # Norm-matched random control (matched to ft_in_template_full norm at alpha=3.0, plus SAE norm ~125)
    ref_norm_g = float(deltas_cpu["gamma_120"]["ft_in_template_full"].norm().item())
    rand_g_90, rand_g_120 = [], []
    id_1, id_9 = tokenizer.encode(["1"])[0], tokenizer.encode(["9"])[0]
    for rv in rand_units:
        d_r = (3.0 * ref_norm_g) * rv
        rand_g_90.append(float(np.mean([F.softmax(forward_steer_l11(model, r["token_ids"], r["pos_gamma"], d_r, device), -1)[id_1].item() * 100 for r in cifs_90])))
        rand_g_120.append(float(np.mean([F.softmax(forward_steer_l11(model, r["token_ids"], r["pos_gamma"], -d_r, device), -1)[id_1].item() * 100 for r in cifs_120])))
    t1_res["random_norm_matched_alpha3"] = {
        "injected_norm": round(3.0 * ref_norm_g, 2),
        "on_90_mean_p120_pct": float(np.mean(rand_g_90)),
        "on_120_mean_p120_pct": float(np.mean(rand_g_120)),
    }
    # Unrelated text edit control at alpha=3.0
    unrel_g_90, unrel_g_120 = [], []
    for du in deltas_cpu["gamma_120"]["unrelated_edits"]:
        d_u = 3.0 * du.to(device)
        unrel_g_90.append(float(np.mean([F.softmax(forward_steer_l11(model, r["token_ids"], r["pos_gamma"], d_u, device), -1)[id_1].item() * 100 for r in cifs_90])))
        unrel_g_120.append(float(np.mean([F.softmax(forward_steer_l11(model, r["token_ids"], r["pos_gamma"], -d_u, device), -1)[id_1].item() * 100 for r in cifs_120])))
    t1_res["unrelated_text_edit_alpha3"] = {
        "on_90_mean_p120_pct": float(np.mean(unrel_g_90)),
        "on_120_mean_p120_pct": float(np.mean(unrel_g_120)),
    }
    results["test1_gamma_120"] = t1_res
    for k in ALL_KEYS:
        best_s = t1_res[k]["sweep"][-2]  # alpha=3.0
        print(
            f"  {k:<25} (a=3, ||d||={best_s['injected_norm']:5.1f}): "
            f"90->120 P('1')={best_s['on_90_mean_p120_pct']:5.1f}% (flip {best_s['on_90_flip_to_120_pct']:5.1f}%) | "
            f"120->90 P('1')={best_s['on_120_mean_p120_pct']:5.1f}% (flip {best_s['on_120_flip_to_90_pct']:5.1f}%)"
        )
    print(f"  random_norm_matched (a=3) : 90->120 P('1')={t1_res['random_norm_matched_alpha3']['on_90_mean_p120_pct']:5.1f}% | 120->90 P('1')={t1_res['random_norm_matched_alpha3']['on_120_mean_p120_pct']:5.1f}%")

    # ------------------------------------------------------------------
    # Test 2: Lattice Constant `a` Continuous Steering
    # ------------------------------------------------------------------
    print("\n[3/5] Running Test 2: Lattice Constant `a` Continuous Steering (n=30)...")
    t2_res = {}
    for key in ALL_KEYS:
        d = deltas_cpu["lattice_a"][key].to(device)
        t2_res[key] = eval_lattice_a_steering(model, tokenizer, cifs_a, d, [0.5, 1.0, 1.5, 2.0], device)

    ref_norm_a = float(deltas_cpu["lattice_a"]["ft_in_template_full"].norm().item())
    base_vals_a = [greedy_generate_number_steered(model, tokenizer, r["token_ids"], r["pos_cell_a"], None, device) for r in cifs_a]
    rand_a_shifts = []
    for rv in rand_units[:3]:
        d_r = (1.5 * ref_norm_a) * rv
        for rec, v0 in zip(cifs_a, base_vals_a):
            if v0 is None:
                continue
            vr = greedy_generate_number_steered(model, tokenizer, rec["token_ids"], rec["pos_cell_a"], d_r, device)
            if vr is not None:
                rand_a_shifts.append(vr - v0)
    t2_res["random_norm_matched_alpha1.5"] = {
        "injected_norm": round(1.5 * ref_norm_a, 2),
        "mean_shift_A": float(np.mean(rand_a_shifts)) if rand_a_shifts else 0.0,
        "n_valid": len(rand_a_shifts),
    }
    results["test2_lattice_a"] = t2_res
    for k in ALL_KEYS:
        s = t2_res[k]["sweep"][2]  # alpha=1.5
        print(
            f"  {k:<25} (a=1.5, ||d||={s['injected_norm']:5.1f}): "
            f"+steer={s['mean_shift_plus_A']:+.3f} A (n={s['n_valid_plus']}/30) | "
            f"-steer={s['mean_shift_minus_A']:+.3f} A (n={s['n_valid_minus']}/30)"
        )
    print(f"  random_norm_matched (1.5) : shift={t2_res['random_norm_matched_alpha1.5']['mean_shift_A']:+.3f} A")

    # ------------------------------------------------------------------
    # Test 3: Symmetry `b = a` Copying Steering (Orthorhombic/Monoclinic)
    # ------------------------------------------------------------------
    print("\n[4/5] Running Test 3: Symmetry `b = a` Copying on Orthorhombic/Monoclinic (n=30)...")
    t3_res = {}
    for key in ALL_KEYS:
        d = deltas_cpu["b_eq_a_copying"][key].to(device)
        t3_res[key] = eval_b_eq_a_steering(model, tokenizer, cifs_non_beq, d, [0.0, 1.0, 1.5, 2.0, 3.0], device)

    ref_norm_b = float(deltas_cpu["b_eq_a_copying"]["ft_in_template_full"].norm().item())
    rand_b_pa = []
    for rv in rand_units:
        d_r = (2.0 * ref_norm_b) * rv
        vals = []
        for rec in cifs_non_beq:
            id_a_dig = tokenizer.encode([str(int(rec["a"]))])[0]
            lg = forward_steer_l11(model, rec["token_ids"], rec["pos_cell_b"], d_r, device)
            vals.append(F.softmax(lg, dim=-1)[id_a_dig].item() * 100.0)
        rand_b_pa.append(float(np.mean(vals)))
    t3_res["random_norm_matched_alpha2"] = {
        "injected_norm": round(2.0 * ref_norm_b, 2),
        "mean_p_copy_a_pct": float(np.mean(rand_b_pa)),
    }
    results["test3_b_eq_a_copying"] = t3_res
    for k in ALL_KEYS:
        s0, s2 = t3_res[k]["sweep"][0], t3_res[k]["sweep"][3]  # alpha=0, alpha=2.0
        print(
            f"  {k:<25} (a=2.0, ||d||={s2['injected_norm']:5.1f}): "
            f"P(copy a): {s0['mean_p_copy_a_pct']:4.1f}% -> {s2['mean_p_copy_a_pct']:5.1f}% (top-1 copy {s2['top1_copy_a_pct']:5.1f}%)"
        )
    print(f"  random_norm_matched (a=2) : P(copy a)={t3_res['random_norm_matched_alpha2']['mean_p_copy_a_pct']:5.1f}%")

    # ------------------------------------------------------------------
    # Test 4: Bonus Concept — Monoclinic Beta Oblique Angle (90 <-> >100 deg)
    # ------------------------------------------------------------------
    print("\n[5/5] Running Test 4 (Bonus): Monoclinic Beta Oblique Angle 90 <-> >100 deg...")
    t4_res = {}
    for key in ALL_KEYS:
        d = deltas_cpu["beta_oblique"][key].to(device)
        t4_res[key] = eval_beta_steering(model, tokenizer, cifs_ortho_beta, cifs_mono_beta, d, [0.0, 1.0, 2.0, 3.0], device)
    ref_norm_bt = float(deltas_cpu["beta_oblique"]["ft_in_template_full"].norm().item())
    rand_bt_90, rand_bt_mono = [], []
    for rv in rand_units:
        d_r = (3.0 * ref_norm_bt) * rv
        rand_bt_90.append(float(np.mean([F.softmax(forward_steer_l11(model, r["token_ids"], r["pos_beta"], d_r, device), -1)[id_1].item() * 100 for r in cifs_ortho_beta])))
        rand_bt_mono.append(float(np.mean([F.softmax(forward_steer_l11(model, r["token_ids"], r["pos_beta"], -d_r, device), -1)[id_9].item() * 100 for r in cifs_mono_beta])))
    t4_res["random_norm_matched_alpha3"] = {
        "injected_norm": round(3.0 * ref_norm_bt, 2),
        "on_90_mean_p_oblique_pct": float(np.mean(rand_bt_90)),
        "on_mono_mean_p90_pct": float(np.mean(rand_bt_mono)),
    }
    results["test4_beta_oblique"] = t4_res
    for k in ALL_KEYS:
        s = t4_res[k]["sweep"][-1]  # alpha=3.0
        print(
            f"  {k:<25} (a=3.0, ||d||={s['injected_norm']:5.1f}): "
            f"90->oblique P('1')={s['on_90_mean_p_oblique_pct']:5.1f}% (flip {s['on_90_flip_to_oblique_pct']:5.1f}%) | "
            f"mono->90 P('9')={s['on_mono_mean_p90_pct']:5.1f}% (flip {s['on_mono_flip_to_90_pct']:5.1f}%)"
        )
    print(f"  random_norm_matched (a=3) : 90->oblique={t4_res['random_norm_matched_alpha3']['on_90_mean_p_oblique_pct']:5.1f}% | mono->90={t4_res['random_norm_matched_alpha3']['on_mono_mean_p90_pct']:5.1f}%")

    results["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Step 3 causal steering results to {OUT_FILE}   (Total: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
