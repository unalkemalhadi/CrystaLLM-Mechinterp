"""Step 6: Read CrystaLLM-200M's Internal "Thoughts" with Mini-AV on Corrupted Runs & SAE Features.

Directly answers: "What does 200M Layer 11 actually think during corrupted/conflicting prompts,
during live steering interventions, and what do individual 200M SAE decoder vectors mean?"

Zero CIF text is EVER passed to Mini-AV — it reads ONLY the single 1024-dim Layer-11 vector!

Four live probes:
  A) Fake Space-Group Corrupted Runs (e.g., BaTiO3 Pm-3m -> Fm-3m / P6_3/mmc; NaCl Fm-3m -> Pm-3m / P6_3/mmc)
  B) Symbol vs. Atomic-Property Swap Runs (NaCl symbols + KBr numeric table, and SrTiO3 <-> CsPbI3)
  C) Conflicting Lattice Runs (a=3.1357, b=6.2468 in Pm-3m vs P4mm vs Amm2)
  D) Live Steered-Activation Thought-Flip Check (does AV detect F1304 / F2143 / F2592 / Δ_AR injections?)
     + Automatic Natural-Language Labeling of Top Unsupervised 200M SAE Features!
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
from pymatgen.core import Composition
from transformers import AutoTokenizer

NLA_DIR = Path(__file__).resolve().parent
DIR_200M = NLA_DIR.parent
if str(DIR_200M) not in sys.path:
    sys.path.insert(0, str(DIR_200M))

from common_200m import SEED, build_official_prompt, encode_prompt, load_model
from crystallm import CIFTokenizer, get_atomic_props_block_for_formula
from exp4_sae_200m_train_eval import D_MODEL, SAE_CKPT_PATH, TARGET_LAYER, greedy_generate_number_steered

spec_av = importlib.util.spec_from_file_location("train_av", str(NLA_DIR / "05_train_av_200m.py"))
train_av = importlib.util.module_from_spec(spec_av)
spec_av.loader.exec_module(train_av)

spec_ar = importlib.util.spec_from_file_location("train_ar", str(NLA_DIR / "02_train_ar_200m.py"))
train_ar = importlib.util.module_from_spec(spec_ar)
spec_ar.loader.exec_module(train_ar)

from nla_captions import POSITIONS, STEERING_TEXT_PAIRS

CACHE_FILE = NLA_DIR / "cache" / "nla_200m_l11_data.pt"
RESULTS_DIR = NLA_DIR / "results"
AV_CKPT_FILE = RESULTS_DIR / "av_200m_l11.pt"
AR_CKPT_FILE = RESULTS_DIR / "ar_200m_l11.pt"
SAE_RESULTS_FILE = DIR_200M / "results_exp4_sae_200m.json"
OUT_FILE = RESULTS_DIR / "step6_av_corrupted_and_sae.json"


@torch.no_grad()
def get_l11_last_and_greedy_num(model, tokenizer: CIFTokenizer, prompt: str, device: str, steps: int = 7):
    """Runs live 200M on `prompt`, returning (h_11 at last token [1024], greedy generated value string)."""
    idx = encode_prompt(tokenizer, prompt, device)
    T = idx.shape[1]
    pos = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)
    h = model.transformer.wte(idx) + model.transformer.wpe(pos)
    for l_idx in range(TARGET_LAYER + 1):
        h = model.transformer.h[l_idx](h)
    h11_last = h[0, -1].detach().cpu().float()

    # Greedy continue for `steps` tokens
    curr = idx.clone()
    for _ in range(steps):
        T_c = curr.shape[1]
        p_c = torch.arange(0, T_c, dtype=torch.long, device=device).unsqueeze(0)
        hc = model.transformer.wte(curr) + model.transformer.wpe(p_c)
        for blk in model.transformer.h:
            hc = blk(hc)
        lg = model.lm_head(model.transformer.ln_f(hc))[0, -1]
        nxt = torch.argmax(lg).view(1, 1)
        if int(nxt.item()) == tokenizer.token_to_id["\n"]:
            break
        curr = torch.cat([curr, nxt], dim=1)
    gen = tokenizer.decode(curr[0, idx.shape[1]:].tolist()).split("\n")[0].strip()
    return h11_last, gen


def build_swapped_chemistry_prompt(sym_formula: str, props_formula: str, space_group: str) -> str:
    """Keeps header + element symbols from `sym_formula`, swaps numeric radii/eneg from `props_formula`."""
    c_sym = Composition(sym_formula).formula.replace(" ", "")
    c_prp = Composition(props_formula).formula.replace(" ", "")
    blk_sym = get_atomic_props_block_for_formula(c_sym).splitlines()
    blk_prp = get_atomic_props_block_for_formula(c_prp).splitlines()

    # Header lines (first 5 lines: loop_, _atom_type_...) + element rows (same element count!)
    assert len(blk_sym) == len(blk_prp), f"Element count mismatch: {sym_formula} vs {props_formula}"
    new_lines = list(blk_sym[:5])
    for ls, lp in zip(blk_sym[5:], blk_prp[5:]):
        s_parts = ls.split()
        p_parts = lp.split()
        # Keep symbol from sym_formula, take all 3 numeric columns from props_formula
        new_lines.append(f"{s_parts[0]}  {p_parts[1]}  {p_parts[2]}  {p_parts[3]}")
    atom_block = "\n".join(new_lines)
    text = f"data_{c_sym}\n{atom_block}\n_symmetry_space_group_name_H-M {space_group}\n"
    text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
    return text + "_cell_length_a "


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print(f"NLA STEP 6: MINI-AV THOUGHT READING ON CORRUPTED RUNS & 200M SAE FEATURES   device={device}")
    print("=" * 88)

    data = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
    test_records = data["test_records"]
    test_acts = data["test_acts"]            # [400, 5, 1024]
    pos_means = data["train_acts"][:2160].mean(dim=0)  # [5, 1024]

    # Load 200M CrystaLLM first to collect all corrupted-run Layer-11 vectors
    model, _, cryst_dev = load_model("large")
    tokenizer = CIFTokenizer()

    # ------------------------------------------------------------------
    # Probe A: Fake Space-Group Corrupted Runs
    # ------------------------------------------------------------------
    print("\n[1/4] Collecting 200M Layer-11 activations on Fake Space-Group Corrupted Runs...")
    probe_a_specs = [
        ("BaTiO3 Clean (Pm-3m)",        "BaTiO3", "Pm-3m",   "_cell_length_a "),
        ("BaTiO3 Fake SG (Fm-3m)",      "BaTiO3", "Fm-3m",   "_cell_length_a "),
        ("BaTiO3 Fake SG (P6_3/mmc)",   "BaTiO3", "P6_3/mmc","_cell_length_a "),
        ("SrTiO3 Clean (Pm-3m)",        "SrTiO3", "Pm-3m",   "_cell_length_a "),
        ("SrTiO3 Fake SG (Fm-3m)",      "SrTiO3", "Fm-3m",   "_cell_length_a "),
        ("NaCl Clean (Fm-3m)",          "Na4Cl4", "Fm-3m",   "_cell_length_a "),
        ("NaCl Fake SG (Pm-3m)",        "Na4Cl4", "Pm-3m",   "_cell_length_a "),
        ("NaCl Fake SG (P6_3/mmc)",     "Na4Cl4", "P6_3/mmc","_cell_length_a "),
        ("KBr Clean (Fm-3m)",           "K4Br4",  "Fm-3m",   "_cell_length_a "),
        ("KBr Fake SG (Pm-3m)",         "K4Br4",  "Pm-3m",   "_cell_length_a "),
        ("BaTiO3 Clean gamma (Pm-3m)",  "BaTiO3", "Pm-3m",   "_cell_length_a 3.9947\n_cell_length_b 3.9947\n_cell_length_c 3.9947\n_cell_angle_alpha 90.0000\n_cell_angle_beta 90.0000\n_cell_angle_gamma "),
        ("BaTiO3 Fake Hex gamma",       "BaTiO3", "P6_3/mmc","_cell_length_a 3.9947\n_cell_length_b 3.9947\n_cell_length_c 5.2000\n_cell_angle_alpha 90.0000\n_cell_angle_beta 90.0000\n_cell_angle_gamma "),
    ]
    probe_a_rows, probe_a_vecs = [], []
    for label, form, sg, suf in probe_a_specs:
        pr = build_official_prompt(form, sg, suf)
        h11, pred = get_l11_last_and_greedy_num(model, tokenizer, pr, cryst_dev)
        probe_a_rows.append({"label": label, "formula": form, "prompt_sg": sg, "model_200m_pred": pred})
        probe_a_vecs.append(h11)

    # ------------------------------------------------------------------
    # Probe B: Counterfactual Chemistry Swap (Element Names vs Numeric Radii)
    # ------------------------------------------------------------------
    print("[2/4] Collecting 200M Layer-11 activations on Symbol vs. Numeric Properties Swaps...")
    probe_b_specs = [
        ("NaCl Clean",                      "Na4Cl4", "Na4Cl4", "Fm-3m"),
        ("KBr Clean",                       "K4Br4",  "K4Br4",  "Fm-3m"),
        ("NaCl Symbols + KBr Numbers",      "Na4Cl4", "K4Br4",  "Fm-3m"),
        ("KBr Symbols + NaCl Numbers",      "K4Br4",  "Na4Cl4", "Fm-3m"),
        ("SrTiO3 Clean",                    "SrTiO3", "SrTiO3", "Pm-3m"),
        ("CsPbI3 Clean",                    "CsPbI3", "CsPbI3", "Pm-3m"),
        ("SrTiO3 Symbols + CsPbI3 Numbers", "SrTiO3", "CsPbI3", "Pm-3m"),
        ("CsPbI3 Symbols + SrTiO3 Numbers", "CsPbI3", "SrTiO3", "Pm-3m"),
    ]
    probe_b_rows, probe_b_vecs = [], []
    for label, s_f, p_f, sg in probe_b_specs:
        pr = build_swapped_chemistry_prompt(s_f, p_f, sg)
        h11, pred = get_l11_last_and_greedy_num(model, tokenizer, pr, cryst_dev)
        probe_b_rows.append({"label": label, "sym_formula": s_f, "props_formula": p_f, "sg": sg, "model_200m_pred_a": pred})
        probe_b_vecs.append(h11)

    # ------------------------------------------------------------------
    # Probe C: Conflicting Lattice Inputs (a != b in Cubic vs Tetragonal vs Orthorhombic)
    # ------------------------------------------------------------------
    print("[3/4] Collecting 200M Layer-11 activations on Conflicting Lattice Inputs...")
    probe_c_specs = [
        ("BaTiO3 Pm-3m (a=3.1357 -> b?)",             "BaTiO3", "Pm-3m", "_cell_length_a 3.1357\n_cell_length_b "),
        ("BaTiO3 Pm-3m (a=7.8421 -> b?)",             "BaTiO3", "Pm-3m", "_cell_length_a 7.8421\n_cell_length_b "),
        ("BaTiO3 Amm2 Ortho (a=3.1357 -> b?)",        "BaTiO3", "Amm2",  "_cell_length_a 3.1357\n_cell_length_b "),
        ("BaTiO3 Pm-3m conflict (a=3.13,b=6.25->g?)", "BaTiO3", "Pm-3m", "_cell_length_a 3.1357\n_cell_length_b 6.2468\n_cell_length_c 3.2468\n_cell_angle_alpha 90.0000\n_cell_angle_beta 90.0000\n_cell_angle_gamma "),
        ("BaTiO3 R3m conflict (a=3.13,b=6.25->g?)",   "BaTiO3", "R3m",   "_cell_length_a 3.1357\n_cell_length_b 6.2468\n_cell_length_c 3.2468\n_cell_angle_alpha 90.0000\n_cell_angle_beta 90.0000\n_cell_angle_gamma "),
    ]
    probe_c_rows, probe_c_vecs = [], []
    for label, form, sg, suf in probe_c_specs:
        pr = build_official_prompt(form, sg, suf)
        h11, pred = get_l11_last_and_greedy_num(model, tokenizer, pr, cryst_dev)
        probe_c_rows.append({"label": label, "sg": sg, "model_200m_pred": pred})
        probe_c_vecs.append(h11)

    # Free 200M CrystaLLM before loading Mini-AV + AR
    del model
    if device == "mps":
        torch.mps.empty_cache()

    # Load trained Mini-AV
    print("[4/4] Loading Mini-AV and reading thoughts (Corrupted Runs + Steered Flips + 200M SAE Auto-Labeling)...")
    av_ckpt = torch.load(AV_CKPT_FILE, map_location="cpu", weights_only=False)
    gpt_tok = AutoTokenizer.from_pretrained(av_ckpt["lm_name"])
    gpt_tok.pad_token = gpt_tok.eos_token
    av = train_av.MiniAVModel(av_ckpt["lm_name"], n_prefix=av_ckpt["n_prefix"], lora_r=av_ckpt["lora_rank"]).to(device)
    av.load_trainable_state_dict({k: v.to(device) for k, v in av_ckpt["trainable_state_dict"].items()})
    av.eval()

    # Verbalize Probes A, B, C
    av_a_texts = av.verbalize_batch(torch.stack(probe_a_vecs), gpt_tok, device)
    av_b_texts = av.verbalize_batch(torch.stack(probe_b_vecs), gpt_tok, device)
    av_c_texts = av.verbalize_batch(torch.stack(probe_c_vecs), gpt_tok, device)

    print("\n--- PROBE A: FAKE SPACE-GROUP CORRUPTED RUNS (200M Layer-11 Thoughts) ---")
    for row, txt in zip(probe_a_rows, av_a_texts):
        row["av_thought"] = txt
        row["av_parsed"] = train_av.parse_av_text(txt)
        print(f"  {row['label']:<28} | 200M={row['model_200m_pred']:<7} | AV: {txt}")

    print("\n--- PROBE B: SYMBOL vs. NUMERIC PROPERTIES SWAP (200M Layer-11 Thoughts) ---")
    for row, txt in zip(probe_b_rows, av_b_texts):
        row["av_thought"] = txt
        row["av_parsed"] = train_av.parse_av_text(txt)
        print(f"  {row['label']:<34} | 200M a={row['model_200m_pred_a']:<7} | AV: {txt}")

    print("\n--- PROBE C: CONFLICTING LATTICE INPUTS (200M Layer-11 Thoughts) ---")
    for row, txt in zip(probe_c_rows, av_c_texts):
        row["av_thought"] = txt
        row["av_parsed"] = train_av.parse_av_text(txt)
        print(f"  {row['label']:<42} | 200M={row['model_200m_pred']:<7} | AV: {txt}")

    # ------------------------------------------------------------------
    # Probe D1: Steered-Activation Thought-Flip Self-Consistency Check
    # ------------------------------------------------------------------
    sae_ckpt = torch.load(SAE_CKPT_PATH, map_location="cpu", weights_only=False)
    W_dec = sae_ckpt["state_dict"]["W_dec"].float()  # [1024, 4096]
    sae_res = json.loads(SAE_RESULTS_FILE.read_text())

    ar_ckpt = torch.load(AR_CKPT_FILE, map_location="cpu", weights_only=False)
    ar_tok = AutoTokenizer.from_pretrained(ar_ckpt["encoder_name"])
    ar_ft = train_ar.TextARModel(ar_ckpt["encoder_name"], unfreeze_top_k=ar_ckpt["unfreeze_top_k"], d_out=D_MODEL)
    ar_ft.load_state_dict(ar_ckpt["ar_finetuned_state_dict"])
    ar_ft.eval()

    def _delta_ar(task_key: str, variant: str = "in_template_minimal") -> torch.Tensor:
        z0, z1 = STEERING_TEXT_PAIRS[task_key][variant]
        v = train_ar.predict_ar_texts(ar_ft, ar_tok, [z0, z1], "cpu")
        return v[1] - v[0]

    d_gamma = _delta_ar("gamma_120", "in_template_minimal")
    d_beta = _delta_ar("beta_oblique", "in_template_minimal")
    d_a = _delta_ar("lattice_a", "in_template_minimal")
    d_beq = _delta_ar("b_eq_a_copying", "in_template_full")

    # 25 orthogonal gamma=90 crystals -> inject F1304 or Delta_AR -> ask AV what angle it sees!
    idx_90 = [i for i, r in enumerate(test_records) if abs(r["gamma"] - 90.0) < 0.5][:25]
    h_g90 = test_acts[idx_90, POSITIONS.index("pos_gamma")]  # [25, 1024]
    h_g90_sae = h_g90 + 124.7 * W_dec[:, 1304].unsqueeze(0)
    h_g90_ar = h_g90 + 1.0 * d_gamma.unsqueeze(0)

    av_g_clean = av.verbalize_batch(h_g90, gpt_tok, device)
    av_g_sae = av.verbalize_batch(h_g90_sae, gpt_tok, device)
    av_g_ar = av.verbalize_batch(h_g90_ar, gpt_tok, device)

    p_g_clean = float(np.mean([100.0 if train_av.parse_av_text(t)["gamma_120"] else 0.0 for t in av_g_clean]))
    p_g_sae = float(np.mean([100.0 if train_av.parse_av_text(t)["gamma_120"] else 0.0 for t in av_g_sae]))
    p_g_ar = float(np.mean([100.0 if train_av.parse_av_text(t)["gamma_120"] else 0.0 for t in av_g_ar]))

    # 25 orthogonal beta=90 crystals -> inject F2143 or Delta_AR -> ask AV!
    idx_b90 = [i for i, r in enumerate(test_records) if r["crystal_system"] in ("Cubic", "Orthorhombic", "Tetragonal") and abs(r["beta"] - 90.0) < 0.5][:25]
    h_b90 = test_acts[idx_b90, POSITIONS.index("pos_beta")]
    h_b90_sae = h_b90 + 100.0 * W_dec[:, 2143].unsqueeze(0)
    h_b90_ar = h_b90 + 1.5 * d_beta.unsqueeze(0)

    av_b_clean = av.verbalize_batch(h_b90, gpt_tok, device)
    av_b_sae = av.verbalize_batch(h_b90_sae, gpt_tok, device)
    av_b_ar = av.verbalize_batch(h_b90_ar, gpt_tok, device)

    p_b_clean = float(np.mean([100.0 if train_av.parse_av_text(t)["beta_oblique"] else 0.0 for t in av_b_clean]))
    p_b_sae = float(np.mean([100.0 if train_av.parse_av_text(t)["beta_oblique"] else 0.0 for t in av_b_sae]))
    p_b_ar = float(np.mean([100.0 if train_av.parse_av_text(t)["beta_oblique"] else 0.0 for t in av_b_ar]))

    # 30 lattice `a` crystals -> inject +/- Delta_AR or +/- F2592 -> check parsed `a` in AV's generated text!
    idx_a = [i for i, r in enumerate(test_records) if 3.0 <= r["a"] <= 9.0][:30]
    h_a = test_acts[idx_a, POSITIONS.index("pos_cell_a")]
    av_a0 = av.verbalize_batch(h_a, gpt_tok, device)
    av_ap = av.verbalize_batch(h_a + 1.0 * d_a.unsqueeze(0), gpt_tok, device)
    av_am = av.verbalize_batch(h_a - 1.0 * d_a.unsqueeze(0), gpt_tok, device)
    av_sae_p = av.verbalize_batch(h_a - 77.5 * W_dec[:, 2592].unsqueeze(0), gpt_tok, device)  # F2592 has r < 0!

    def _mean_shift(t_base, t_new):
        ds = []
        for tb, tn in zip(t_base, t_new):
            vb, vn = train_av.parse_av_text(tb)["a_val"], train_av.parse_av_text(tn)["a_val"]
            if vb is not None and vn is not None:
                ds.append(vn - vb)
        return float(np.mean(ds)) if ds else 0.0

    shift_av_ar_p = _mean_shift(av_a0, av_ap)
    shift_av_ar_m = _mean_shift(av_a0, av_am)
    shift_av_sae_p = _mean_shift(av_a0, av_sae_p)

    # 30 Ortho/Mono (b != a) crystals -> inject F1234 or d_beq -> does AV switch from "b different from a" to "b equals a"?
    idx_nb = [
        i for i, r in enumerate(test_records)
        if r["crystal_system"] in ("Orthorhombic", "Monoclinic") and int(r["a"]) != int(r["b"])
    ][:30]
    h_nb = test_acts[idx_nb, POSITIONS.index("pos_cell_b")]
    av_nb0 = av.verbalize_batch(h_nb, gpt_tok, device)
    av_nb_sae = av.verbalize_batch(h_nb + 80.0 * W_dec[:, 1234].unsqueeze(0), gpt_tok, device)
    av_nb_ar = av.verbalize_batch(h_nb + 1.5 * d_beq.unsqueeze(0), gpt_tok, device)

    p_nb_clean = float(np.mean([100.0 if train_av.parse_av_text(t)["b_eq_a"] else 0.0 for t in av_nb0]))
    p_nb_sae = float(np.mean([100.0 if train_av.parse_av_text(t)["b_eq_a"] else 0.0 for t in av_nb_sae]))
    p_nb_ar = float(np.mean([100.0 if train_av.parse_av_text(t)["b_eq_a"] else 0.0 for t in av_nb_ar]))

    print("\n--- PROBE D1: DOES MINI-AV DETECT LIVE STEERING INJECTIONS? (Self-Consistency) ---")
    print(f"  Gamma=120 thought on 90° crystals (n=25): Clean={p_g_clean:5.1f}% -> +SAE F1304={p_g_sae:5.1f}% | +NLA Δ_AR={p_g_ar:5.1f}%")
    print(f"  Beta oblique thought on 90° (n=25)      : Clean={p_b_clean:5.1f}% -> +SAE F2143={p_b_sae:5.1f}% | +NLA Δ_AR={p_b_ar:5.1f}%")
    print(f"  Lattice `a` thought shift (n=30)        : +NLA Δ_AR={shift_av_ar_p:+.2f} A | -NLA Δ_AR={shift_av_ar_m:+.2f} A | -SAE F2592={shift_av_sae_p:+.2f} A")
    print(f"  Symmetry `b=a` thought on b!=a (n=30)   : Clean={p_nb_clean:5.1f}% -> +SAE F1234={p_nb_sae:5.1f}% | +NLA Δ_AR={p_nb_ar:5.1f}%")

    # ------------------------------------------------------------------
    # Probe D2: Automatic Natural-Language Labeling of 200M SAE Features!
    # ------------------------------------------------------------------
    print("\n--- PROBE D2: AUTO-LABELING UNSUPERVISED 200M SAE FEATURES VIA MINI-AV ---")
    sae_targets = [
        (1304, "gamma = 120 deg (AUROC 1.000)",      "pos_gamma",  80.0),
        (2143, "Monoclinic beta > 90 (AUROC 0.997)", "pos_beta",   80.0),
        (1234, "Tetragonal b = a (AUROC 0.992)",     "pos_cell_b", 70.0),
        (2011, "Cubic a = b = c (AUROC 1.000)",      "pos_cell_b", 70.0),
        (2592, "Small Lattice a (r = -0.645)",       "pos_cell_a", 70.0),
        (2078, "Large Atomic Volume (r = +0.617)",   "pos_cell_a", 70.0),
        (3606, "Oxide O (AUROC 1.000)",              "pos_cell_a", 70.0),
        (1394, "Halide F/Cl/Br/I (AUROC 0.999)",     "pos_cell_a", 70.0),
        (912,  "Random Control Feature #1",          "pos_gamma",  80.0),
        (204,  "Random Control Feature #2",          "pos_cell_a", 70.0),
    ]
    base_pos_texts = {
        pname: av.verbalize_batch(pos_means[pi].unsqueeze(0), gpt_tok, device)[0]
        for pi, pname in enumerate(POSITIONS)
    }
    sae_label_rows = []
    for fid, true_desc, anchor_pos, scale in sae_targets:
        pi = POSITIONS.index(anchor_pos)
        v_plus = (pos_means[pi] + scale * W_dec[:, fid]).unsqueeze(0)
        v_minus = (pos_means[pi] - scale * W_dec[:, fid]).unsqueeze(0)
        txt_p = av.verbalize_batch(v_plus, gpt_tok, device)[0]
        txt_m = av.verbalize_batch(v_minus, gpt_tok, device)[0]
        row = {
            "feature_id": fid,
            "sae_ground_truth": true_desc,
            "anchor_slot": anchor_pos,
            "scale": scale,
            "baseline_mean_thought": base_pos_texts[anchor_pos],
            "av_plus_feature": txt_p,
            "av_minus_feature": txt_m,
        }
        sae_label_rows.append(row)
        print(f"  F{fid:<4} ({true_desc:<34}) | +F: {txt_p}")

    out = {
        "probe_a_fake_space_group": probe_a_rows,
        "probe_b_symbol_vs_numeric_swap": probe_b_rows,
        "probe_c_conflicting_lattice": probe_c_rows,
        "probe_d1_steered_thought_flip": {
            "gamma_120_n25": {
                "clean_pct": p_g_clean, "sae_f1304_pct": p_g_sae, "nla_delta_ar_pct": p_g_ar,
                "example_clean": av_g_clean[0], "example_sae": av_g_sae[0], "example_ar": av_g_ar[0],
            },
            "beta_oblique_n25": {
                "clean_pct": p_b_clean, "sae_f2143_pct": p_b_sae, "nla_delta_ar_pct": p_b_ar,
                "example_clean": av_b_clean[0], "example_sae": av_b_sae[0], "example_ar": av_b_ar[0],
            },
            "lattice_a_n30": {
                "ar_plus_shift_A": shift_av_ar_p, "ar_minus_shift_A": shift_av_ar_m, "sae_f2592_minus_shift_A": shift_av_sae_p,
                "example_clean": av_a0[0], "example_ar_plus": av_ap[0], "example_ar_minus": av_am[0],
            },
            "b_eq_a_n30": {
                "clean_pct": p_nb_clean, "sae_f1234_pct": p_nb_sae, "nla_delta_ar_pct": p_nb_ar,
                "example_clean": av_nb0[0], "example_sae": av_nb_sae[0], "example_ar": av_nb_ar[0],
            },
        },
        "probe_d2_sae_auto_labeling": sae_label_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_FILE.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Step 6 Corrupted-Run & SAE-Labeling results to {OUT_FILE}   (Total: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
