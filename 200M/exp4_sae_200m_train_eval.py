"""
Experiment 4: TopK Sparse Autoencoder (SAE) on CrystaLLM-200M (Layer 11, 75% depth).

Purpose:
    Extracts deterministic Layer 11 residual-stream activations (d_model = 1024) from
    1,600 real CIF crystals (1,200 train / 400 strictly held-out test) using
    CrystaLLM-large (200M, 16 layers), trains a 4x TopK SAE (4,096 features, k = 32,
    99.22% sparsity, AuxK dead-feature revival), and runs:
      1) Reconstruction quality (R^2, cosine similarity, alive features)
      2) Live Layer 11 splice fidelity (CE Loss Recovered %, Top-1 token agreement)
      3) Unsupervised concept discovery across all 4,096 features (9 CIF sections,
         crystal systems, chemical families, continuous physical correlations, real snippets)
      4) Three single-feature causal steering & ablation tests vs. random SAE features
         (gamma = 120 deg angle, lattice constant `a`, and cubic `b = a` symmetry)

Usage:
    python exp4_sae_200m_train_eval.py
    python exp4_sae_200m_train_eval.py --retrain
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from common_200m import DIR_200M, ROOT_DIR, SEED, VALID_FLOAT_RE, load_model
from crystallm import CIFTokenizer

# --- Configuration ---
DATA_PATH = ROOT_DIR / "eval_dropout_ablation" / "data" / "cifs_v1_test.pkl.gz"
SAE_CKPT_PATH = DIR_200M / "sae_200m_l11_top32.pt"
OUT_JSON = DIR_200M / "results_exp4_sae_200m.json"

TARGET_LAYER = 11     # Post-block 11 = 12/16 = 75% depth of 200M (16L)
D_MODEL = 1024
N_FEATURES = 4096     # 4x dictionary expansion
TOP_K = 32            # 32 / 4096 = 0.78% active (99.22% sparse)
N_TRAIN_CIFS = 1200
N_TEST_CIFS = 400
MAX_SEQ_LEN = 1024
N_LIVE_EVAL_CIFS = 120

EPOCHS = 14
BATCH_SIZE = 2048
LR = 5e-4
DEAD_STEPS_THRESH = 150
AUXK_COEF = 1.0 / 32.0
AUXK_K = 128

SECTION_NAMES = [
    "Formula Header",
    "Atomic Properties",
    "Space Group",
    "Cell Lengths (a,b,c)",
    "Cell Angles",
    "Volume / Z / Meta",
    "Symmetry Ops",
    "Site Header",
    "3D Atom Coords",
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
    """Maps International Tables space-group number (1-230) to crystal system."""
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
    """Strips comment lines and surrounding whitespace to match CrystaLLM format."""
    lines = []
    for line in cif.split("\n"):
        s = line.strip()
        if s and not s.startswith("#") and "pymatgen" not in s:
            lines.append(s)
    lines.append("\n")
    return "\n".join(lines)


def parse_crystal_metadata(cid: str, cleaned_cif: str) -> dict | None:
    """Extracts ground-truth structural and chemical labels directly from a CIF string."""
    def _float(tag: str) -> float | None:
        m = re.search(rf"^{tag}\s+([0-9.\-eE]+)", cleaned_cif, re.MULTILINE)
        return float(m.group(1)) if m else None

    def _str(tag: str) -> str | None:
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

    lines = cleaned_cif.split("\n")
    elements, enegs, radii, iradii = [], [], [], []
    in_atom_props = False
    for line in lines:
        s = line.strip()
        if s == "_atom_type_ionic_radius":
            in_atom_props = True
            continue
        if in_atom_props:
            if not s or s.startswith("_") or s.startswith("loop_"):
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
        "n_elements": len(el_set),
        "mean_eneg": float(np.mean(enegs)),
        "mean_radius": float(np.mean(radii)),
        "mean_ionic_radius": float(np.mean(iradii)),
        "is_oxide": "O" in el_set,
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


def label_token_sections(tokens: list[str]):
    """Labels each token with its CIF section (0..8) and locates key prediction positions."""
    sections = []
    cur = 0
    seen_occ = False
    pos_sg = pos_cell_a = pos_cell_b = pos_gamma = -1

    for i, tok in enumerate(tokens):
        if tok == "data_":
            cur = 0
        elif tok == "loop_":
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
            elif tok == "_cell_length_b" and i + 1 < len(tokens) and tokens[i + 1] == " ":
                pos_cell_b = i + 1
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
            seen_occ = True
        elif seen_occ and cur == 7 and tok == "\n":
            sections.append(cur)
            cur = 8
            continue
        sections.append(cur)

    return sections, pos_sg, pos_cell_a, pos_cell_b, pos_gamma


class TopKSAE(nn.Module):
    """Minimal TopK Sparse Autoencoder (Gao et al., 2024) with unit-norm decoder."""

    def __init__(self, d_in: int = D_MODEL, n_features: int = N_FEATURES, k: int = TOP_K):
        super().__init__()
        self.d_in = d_in
        self.n_features = n_features
        self.k = k

        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_dec = nn.Parameter(torch.empty(d_in, n_features))
        self.W_enc = nn.Parameter(torch.empty(n_features, d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_features))

        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        self.normalize_decoder_()
        with torch.no_grad():
            self.W_enc.copy_(self.W_dec.t())

    @torch.no_grad()
    def init_bias_from_mean_(self, mean_vec: torch.Tensor):
        self.b_dec.copy_(mean_vec.to(self.b_dec.device, dtype=self.b_dec.dtype))

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp(min=1e-8))

    @torch.no_grad()
    def remove_parallel_grad_(self):
        if self.W_dec.grad is not None:
            proj = (self.W_dec.grad * self.W_dec).sum(dim=0, keepdim=True)
            self.W_dec.grad.sub_(proj * self.W_dec)

    def encode(self, x: torch.Tensor):
        pre = F.relu(F.linear(x - self.b_dec, self.W_enc, self.b_enc))
        top_vals, top_idx = torch.topk(pre, self.k, dim=-1)
        f = torch.zeros_like(pre)
        f.scatter_(-1, top_idx, top_vals)
        return f, pre, top_idx

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return F.linear(f, self.W_dec, self.b_dec)

    def forward(self, x: torch.Tensor):
        f, pre, top_idx = self.encode(x)
        return self.decode(f), f, pre, top_idx


@torch.no_grad()
def extract_layer_activations(model, token_seqs: list[list[int]], target_layer: int, device: str, batch_size: int = 4):
    """Extracts float16 residual states after `transformer.h[target_layer]` using length bucketing."""
    n_total = sum(len(s) for s in token_seqs)
    d_model = model.config.n_embd
    out = torch.empty((n_total, d_model), dtype=torch.float16)

    offsets = []
    cursor = 0
    for s in token_seqs:
        offsets.append((cursor, cursor + len(s)))
        cursor += len(s)

    buckets: dict[int, list[int]] = {}
    for idx, s in enumerate(token_seqs):
        b_len = ((len(s) + 63) // 64) * 64
        buckets.setdefault(b_len, []).append(idx)

    done = 0
    t0 = time.time()
    for b_len in sorted(buckets.keys()):
        idxs = buckets[b_len]
        for start in range(0, len(idxs), batch_size):
            batch_idxs = idxs[start : start + batch_size]
            B = len(batch_idxs)
            x_ids = torch.zeros((B, b_len), dtype=torch.long, device=device)
            lens = []
            for bi, seq_i in enumerate(batch_idxs):
                s = token_seqs[seq_i]
                lens.append(len(s))
                x_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)

            pos = torch.arange(0, b_len, dtype=torch.long, device=device).unsqueeze(0)
            h = model.transformer.wte(x_ids) + model.transformer.wpe(pos)
            for l_idx in range(target_layer + 1):
                h = model.transformer.h[l_idx](h)

            h_cpu = h.half().cpu()
            for bi, seq_i in enumerate(batch_idxs):
                s_off, e_off = offsets[seq_i]
                out[s_off:e_off] = h_cpu[bi, : lens[bi]]

            done += B
            if done % 400 == 0 or done == len(token_seqs):
                print(f"    Extracted {done:4d}/{len(token_seqs)} CIFs   ({time.time() - t0:.1f}s)")

    return out, offsets


@torch.no_grad()
def evaluate_reconstruction(sae: TopKSAE, x_test_f16: torch.Tensor, device: str, batch_size: int = 4096) -> dict:
    """Computes test R^2, cosine similarity, L0, and alive features."""
    sae.eval()
    n = x_test_f16.shape[0]
    sum_sq_err = 0.0
    sum_x = torch.zeros(sae.d_in, dtype=torch.float64)
    sum_x2 = torch.zeros(sae.d_in, dtype=torch.float64)
    cos_sum = 0.0
    l0_sum = 0.0
    fire_counts = torch.zeros(sae.n_features, dtype=torch.long)

    for start in range(0, n, batch_size):
        xb = x_test_f16[start : start + batch_size].to(device=device, dtype=torch.float32)
        x_hat, f, _, _ = sae(xb)
        diff = xb - x_hat
        sum_sq_err += (diff * diff).sum().item()
        cos_sum += F.cosine_similarity(xb, x_hat, dim=-1).sum().item()
        l0_sum += (f > 0).float().sum().item()
        fire_counts += (f > 0).sum(dim=0).cpu()

        xb_cpu = xb.cpu().double()
        sum_x += xb_cpu.sum(dim=0)
        sum_x2 += (xb_cpu * xb_cpu).sum(dim=0)

    mean_x = sum_x / n
    total_var = (sum_x2.sum() - n * (mean_x * mean_x).sum()).item()
    r2 = 1.0 - (sum_sq_err / total_var)
    alive = int((fire_counts > 0).sum().item())
    return {
        "n_tokens": n,
        "mse": sum_sq_err / (n * sae.d_in),
        "r2_explained_var": r2,
        "mean_cosine_sim": cos_sum / n,
        "mean_l0": l0_sum / n,
        "alive_features": alive,
        "dead_features": sae.n_features - alive,
        "alive_fraction": alive / sae.n_features,
    }


@torch.no_grad()
def evaluate_live_fidelity(model, sae: TopKSAE, crystals: list[dict], target_layer: int, mean_vec: torch.Tensor, device: str) -> dict:
    """Splices SAE into Layer 11 of live 200M model and measures CE Loss Recovered (%)."""
    sae.eval()
    mean_dev = mean_vec.to(device=device, dtype=torch.float32).view(1, 1, -1)

    def run_mode(mode: str):
        loss_all = tok_all = acc_all = 0.0
        loss_st = tok_st = acc_st = 0.0
        preds_all, preds_st = [], []

        for rec in crystals:
            ids = torch.tensor([rec["token_ids"]], dtype=torch.long, device=device)
            tgts = torch.tensor(rec["target_ids"], dtype=torch.long, device=device)
            T = ids.shape[1]
            pos = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)

            h = model.transformer.wte(ids) + model.transformer.wpe(pos)
            for l_idx in range(len(model.transformer.h)):
                h = model.transformer.h[l_idx](h)
                if l_idx == target_layer:
                    if mode == "sae":
                        h_hat, _, _, _ = sae(h.view(-1, h.shape[-1]))
                        h = h_hat.view_as(h)
                    elif mode == "mean":
                        h = mean_dev.expand_as(h)
                    elif mode == "zero":
                        h = torch.zeros_like(h)

            logits = model.lm_head(model.transformer.ln_f(h))[0]
            losses = F.cross_entropy(logits, tgts, reduction="none")
            top1 = logits.argmax(dim=-1)

            loss_all += losses.sum().item()
            tok_all += T
            acc_all += (top1 == tgts).sum().item()
            preds_all.append(top1.cpu())

            sg_i = rec["pos_sg"]
            loss_st += losses[sg_i:].sum().item()
            tok_st += T - sg_i
            acc_st += (top1[sg_i:] == tgts[sg_i:]).sum().item()
            preds_st.append(top1[sg_i:].cpu())

        return {
            "nll_all": loss_all / tok_all,
            "acc_all": acc_all / tok_all,
            "nll_struct": loss_st / tok_st,
            "acc_struct": acc_st / tok_st,
            "preds_all": torch.cat(preds_all),
            "preds_struct": torch.cat(preds_st),
        }

    r_clean = run_mode("clean")
    r_sae = run_mode("sae")
    r_mean = run_mode("mean")
    r_zero = run_mode("zero")

    def rec_pct(lc, ls, lb):
        return 1.0 - (ls - lc) / max(lb - lc, 1e-12)

    return {
        "n_crystals": len(crystals),
        "clean_nll_all": r_clean["nll_all"],
        "sae_nll_all": r_sae["nll_all"],
        "mean_ablation_nll_all": r_mean["nll_all"],
        "zero_ablation_nll_all": r_zero["nll_all"],
        "clean_nll_struct": r_clean["nll_struct"],
        "sae_nll_struct": r_sae["nll_struct"],
        "mean_ablation_nll_struct": r_mean["nll_struct"],
        "loss_recovered_all": rec_pct(r_clean["nll_all"], r_sae["nll_all"], r_mean["nll_all"]),
        "loss_recovered_struct": rec_pct(r_clean["nll_struct"], r_sae["nll_struct"], r_mean["nll_struct"]),
        "top1_agreement_all": (r_clean["preds_all"] == r_sae["preds_all"]).float().mean().item(),
        "top1_agreement_struct": (r_clean["preds_struct"] == r_sae["preds_struct"]).float().mean().item(),
    }


@torch.no_grad()
def analyze_4096_features(
    sae: TopKSAE,
    test_acts_f16: torch.Tensor,
    test_records: list[dict],
    test_offsets: list[tuple[int, int]],
    tokenizer: CIFTokenizer,
    device: str,
) -> dict:
    """Evaluates section specialization, binary AUROCs, continuous correlations, and top snippets."""
    sae.eval()
    M = sae.n_features
    n_cifs = len(test_records)
    n_sec = len(SECTION_NAMES)

    sec_act_sum = np.zeros((M, n_sec), dtype=np.float64)
    sec_tok_counts = np.zeros(n_sec, dtype=np.int64)
    tok_fire_counts = np.zeros(M, dtype=np.int64)
    # Track top-1 token purity using dense [M, vocab_size] counts
    V = len(tokenizer.token_to_id)
    feat_tok_counts = np.zeros((M, V), dtype=np.int32)

    # Crystal-level summaries for concept scoring
    struct_mean = np.zeros((n_cifs, M), dtype=np.float32)
    at_cell_a = np.zeros((n_cifs, M), dtype=np.float32)
    at_cell_b = np.zeros((n_cifs, M), dtype=np.float32)
    at_gamma = np.zeros((n_cifs, M), dtype=np.float32)

    # Track top 3 highest-activating (val, cif_i, tok_i) per feature for real CIF snippet verification
    top_act_val = np.zeros((M, 3), dtype=np.float32)
    top_act_cif = np.full((M, 3), -1, dtype=np.int32)
    top_act_pos = np.full((M, 3), -1, dtype=np.int32)

    for ci, (rec, (s_off, e_off)) in enumerate(zip(test_records, test_offsets)):
        xb = test_acts_f16[s_off:e_off].to(device=device, dtype=torch.float32)
        _, f_vals, _, top_idx = sae(xb)  # sparse top-32
        f_top = torch.gather(f_vals, 1, top_idx).cpu().numpy()   # [T, k]
        i_top = top_idx.cpu().numpy()                            # [T, k]
        T = f_top.shape[0]

        secs = np.array(rec["sections"], dtype=np.int32)
        tids = np.array(rec["token_ids"], dtype=np.int32)
        for s_i in range(n_sec):
            sec_tok_counts[s_i] += int((secs == s_i).sum())

        # Accumulate section sums & token counts
        flat_f = i_top.reshape(-1)
        flat_v = f_top.reshape(-1)
        flat_s = np.repeat(secs, sae.k)
        flat_t = np.repeat(tids, sae.k)
        nz = flat_v > 0
        np.add.at(sec_act_sum, (flat_f[nz], flat_s[nz]), flat_v[nz])
        np.add.at(tok_fire_counts, flat_f[nz], 1)
        np.add.at(feat_tok_counts, (flat_f[nz], flat_t[nz]), 1)

        # Structural mean (from space_group onward)
        sg_i = rec["pos_sg"]
        st_f = i_top[sg_i:].reshape(-1)
        st_v = f_top[sg_i:].reshape(-1)
        st_nz = st_v > 0
        np.add.at(struct_mean[ci], st_f[st_nz], st_v[st_nz])
        struct_mean[ci] /= max(1, T - sg_i)

        # Exact prediction positions
        for arr, p_idx in ((at_cell_a, rec["pos_cell_a"]), (at_cell_b, rec["pos_cell_b"]), (at_gamma, rec["pos_gamma"])):
            if 0 <= p_idx < T:
                for fi, fv in zip(i_top[p_idx], f_top[p_idx]):
                    if fv > 0:
                        arr[ci, fi] = fv

        # Per-crystal max activation per feature for fast snippet tracking
        c_max_val: dict[int, tuple[float, int]] = {}
        for t_i in range(T):
            for fi, fv in zip(i_top[t_i], f_top[t_i]):
                if fv > 0 and (fi not in c_max_val or fv > c_max_val[fi][0]):
                    c_max_val[fi] = (float(fv), t_i)
        for fi, (fv, t_i) in c_max_val.items():
            if fv > top_act_val[fi, 2]:
                # Insert into sorted top-3
                vals = list(top_act_val[fi]) + [fv]
                cifs = list(top_act_cif[fi]) + [ci]
                poss = list(top_act_pos[fi]) + [t_i]
                order = np.argsort(vals)[::-1][:3]
                top_act_val[fi] = [vals[o] for o in order]
                top_act_cif[fi] = [cifs[o] for o in order]
                top_act_pos[fi] = [poss[o] for o in order]

    # Section allocation statistics
    total_act = sec_act_sum.sum(axis=1)
    active_mask = total_act > 0
    dom_sec = np.argmax(sec_act_sum, axis=1)
    sec_purity = np.divide(sec_act_sum.max(axis=1), np.maximum(total_act, 1e-12))

    tok_purity = np.divide(feat_tok_counts.max(axis=1), np.maximum(tok_fire_counts, 1))
    n_active = int(active_mask.sum())

    section_summary = []
    tot_tokens = int(sec_tok_counts.sum())
    for s_i, s_name in enumerate(SECTION_NAMES):
        in_sec = active_mask & (dom_sec == s_i)
        n_dom = int(in_sec.sum())
        n_pure70 = int((in_sec & (sec_purity >= 0.70)).sum())
        n_pure90 = int((in_sec & (sec_purity >= 0.90)).sum())
        section_summary.append({
            "section": s_name,
            "dominant_features": n_dom,
            "feature_share_pct": 100.0 * n_dom / max(1, n_active),
            "pure_70_count": n_pure70,
            "pure_90_count": n_pure90,
            "token_share_pct": 100.0 * sec_tok_counts[s_i] / max(1, tot_tokens),
        })

    # Helper to extract real CIF snippet around (ci, pos)
    def get_snippets(fid: int) -> list[dict]:
        snips = []
        for k_i in range(3):
            ci = int(top_act_cif[fid, k_i])
            pi = int(top_act_pos[fid, k_i])
            if ci < 0:
                continue
            rec = test_records[ci]
            tids = rec["token_ids"]
            lo = max(0, pi - 5)
            hi = min(len(tids), pi + 6)
            before = tokenizer.decode(tids[lo:pi]).replace("\n", "\\n")
            tok_s = tokenizer.decode([tids[pi]]).replace("\n", "\\n")
            after = tokenizer.decode(tids[pi + 1 : hi]).replace("\n", "\\n")
            snips.append({
                "formula": rec["formula"],
                "sg": rec["space_group"],
                "system": rec["crystal_system"],
                "act": round(float(top_act_val[fid, k_i]), 2),
                "context": f"{before}[[{tok_s}]]{after}",
            })
        return snips

    # --- Binary Concept AUROC Scan ---
    def best_auroc(mat: np.ndarray, y: np.ndarray, min_pos: int = 8) -> dict | None:
        pos = int(y.sum())
        if pos < min_pos or pos > len(y) - min_pos:
            return None
        # Fast pre-filter using mean difference across features that fire >= 5 times
        fired_cifs = (mat > 0).sum(axis=0)
        cand = np.where(fired_cifs >= 5)[0]
        if len(cand) == 0:
            return None
        p_mean = mat[y == 1][:, cand].mean(axis=0)
        n_mean = mat[y == 0][:, cand].mean(axis=0)
        p_std = mat[:, cand].std(axis=0) + 1e-8
        z = (p_mean - n_mean) / p_std
        top_cands = cand[np.argsort(z)[::-1][:40]]

        best_fid = -1
        best_auc = -1.0
        for fi in top_cands:
            auc = float(roc_auc_score(y, mat[:, fi]))
            if auc > best_auc:
                best_auc = auc
                best_fid = int(fi)
        return {
            "feature_id": best_fid,
            "auroc": best_auc,
            "n_pos": pos,
            "token_purity": float(tok_purity[best_fid]),
            "snippets": get_snippets(best_fid),
        }

    binary_concepts = []
    # 1. Crystallographic concepts
    cryst_defs = [
        ("gamma = 120 deg", np.array([r["is_gamma_120"] for r in test_records], dtype=int), at_gamma, "pos_gamma"),
        ("Cubic (a=b=c)", np.array([r["crystal_system"] == "Cubic" for r in test_records], dtype=int), at_cell_b, "pos_cell_b"),
        ("Cubic (struct)", np.array([r["crystal_system"] == "Cubic" for r in test_records], dtype=int), struct_mean, "struct"),
        ("Hexagonal", np.array([r["crystal_system"] == "Hexagonal" for r in test_records], dtype=int), struct_mean, "struct"),
        ("Trigonal", np.array([r["crystal_system"] == "Trigonal" for r in test_records], dtype=int), struct_mean, "struct"),
        ("Tetragonal", np.array([r["crystal_system"] == "Tetragonal" for r in test_records], dtype=int), struct_mean, "struct"),
        ("Orthorhombic", np.array([r["crystal_system"] == "Orthorhombic" for r in test_records], dtype=int), struct_mean, "struct"),
        ("Monoclinic", np.array([r["crystal_system"] == "Monoclinic" for r in test_records], dtype=int), struct_mean, "struct"),
        ("Non-orthogonal", np.array([r["is_non_orthogonal"] for r in test_records], dtype=int), struct_mean, "struct"),
    ]
    chem_defs = [
        ("Oxide (O)", np.array([r["is_oxide"] for r in test_records], dtype=int), struct_mean, "struct"),
        ("Halide (F/Cl/Br/I)", np.array([r["is_halide"] for r in test_records], dtype=int), struct_mean, "struct"),
        ("Chalcogenide (S/Se/Te)", np.array([r["is_chalcogenide"] for r in test_records], dtype=int), struct_mean, "struct"),
        ("Pnictide (N/P/As/Sb)", np.array([r["is_pnictide"] for r in test_records], dtype=int), struct_mean, "struct"),
        ("Alkali Metal", np.array([r["has_alkali"] for r in test_records], dtype=int), struct_mean, "struct"),
        ("Transition Metal", np.array([r["has_transition_metal"] for r in test_records], dtype=int), struct_mean, "struct"),
        ("Lanthanide", np.array([r["has_lanthanide"] for r in test_records], dtype=int), struct_mean, "struct"),
        ("Light Nonmetal (B/C/Si)", np.array([r["has_B_C_Si"] for r in test_records], dtype=int), struct_mean, "struct"),
    ]

    for group_name, defs in (("Crystallographic", cryst_defs), ("Chemical", chem_defs)):
        for cname, y_arr, mat, scope in defs:
            res = best_auroc(mat, y_arr)
            if res is not None:
                res["concept"] = cname
                res["group"] = group_name
                res["scope"] = scope
                binary_concepts.append(res)

    # --- Continuous Physical Correlation Scan (Pearson r) ---
    def best_corr(mat: np.ndarray, y: np.ndarray) -> dict:
        yc = y - y.mean()
        y_norm = np.sqrt((yc * yc).sum()) + 1e-12
        mc = mat - mat.mean(axis=0, keepdims=True)
        m_norm = np.sqrt((mc * mc).sum(axis=0)) + 1e-12
        r = (yc[:, None] * mc).sum(axis=0) / (y_norm * m_norm)
        # Require feature to fire on at least 15 test crystals
        r[(mat > 0).sum(axis=0) < 15] = 0.0
        best_fid = int(np.argmax(np.abs(r)))
        return {
            "feature_id": best_fid,
            "pearson_r": float(r[best_fid]),
            "abs_r": float(abs(r[best_fid])),
            "token_purity": float(tok_purity[best_fid]),
            "snippets": get_snippets(best_fid),
        }

    phys_defs = [
        ("Space Group No.", "sg_num", struct_mean, "struct"),
        ("Lattice Length a (A)", "a", at_cell_a, "pos_cell_a"),
        ("Cell Volume (A^3)", "volume", struct_mean, "struct"),
        ("Volume per Atom", "vol_per_atom", at_cell_a, "pos_cell_a"),
        ("Mean Atomic Radius", "mean_radius", at_cell_a, "pos_cell_a"),
        ("Mean Ionic Radius", "mean_ionic_radius", at_cell_a, "pos_cell_a"),
        ("Electronegativity", "mean_eneg", struct_mean, "struct"),
        ("Formula Units Z", "Z", struct_mean, "struct"),
        ("Element Count", "n_elements", struct_mean, "struct"),
    ]
    continuous_concepts = []
    for pname, key, mat, scope in phys_defs:
        y_arr = np.array([r[key] for r in test_records], dtype=np.float64)
        res = best_corr(mat, y_arr)
        res["property"] = pname
        res["scope"] = scope
        continuous_concepts.append(res)

    # Locate clean single-feature steering targets at exact prediction positions:
    # 1) gamma=120 deg at pos_gamma, 2) lattice `a` at pos_cell_a,
    # 3) b == a symmetry copying (Tetragonal/Cubic/Hexagonal/Trigonal where b==a) at pos_cell_b
    y_b_eq_a = np.array([abs(r["b"] - r["a"]) < 0.01 for r in test_records], dtype=int)
    y_tetrag = np.array([r["crystal_system"] == "Tetragonal" for r in test_records], dtype=int)
    best_b_eq_a = best_auroc(at_cell_b, y_tetrag)
    best_gamma_feat = best_auroc(at_gamma, np.array([r["is_gamma_120"] for r in test_records], dtype=int))
    best_a_feat = best_corr(at_cell_a, np.array([r["a"] for r in test_records], dtype=np.float64))

    return {
        "n_active_test": n_active,
        "section_specialists_70_pct": 100.0 * float((active_mask & (sec_purity >= 0.70)).sum()) / max(1, n_active),
        "section_specialists_90_pct": 100.0 * float((active_mask & (sec_purity >= 0.90)).sum()) / max(1, n_active),
        "single_token_detectors_80_pct": 100.0 * float((active_mask & (tok_purity >= 0.80)).sum()) / max(1, n_active),
        "contextual_features_lt50_pct": 100.0 * float((active_mask & (tok_purity < 0.50)).sum()) / max(1, n_active),
        "section_summary": section_summary,
        "binary_concepts": binary_concepts,
        "continuous_concepts": continuous_concepts,
        "steering_targets": {
            "gamma_120": best_gamma_feat,
            "lattice_a": best_a_feat,
            "b_eq_a_symmetry": best_b_eq_a,
        },
        "_pos_stats": {
            "gamma_p95_on": float(np.percentile(at_gamma[np.array([r["is_gamma_120"] for r in test_records], dtype=bool), best_gamma_feat["feature_id"]], 95)),
            "a_std": float(at_cell_a[:, best_a_feat["feature_id"]].std()),
            "a_p95": float(np.percentile(at_cell_a[:, best_a_feat["feature_id"]], 95)),
            "b_eq_a_p95_on": float(np.percentile(at_cell_b[y_tetrag == 1, best_b_eq_a["feature_id"]], 95)),
        },
    }


@torch.no_grad()
def forward_steer_l11(model, token_ids: list[int], pos_idx: int, delta_vec: torch.Tensor | None, device: str) -> torch.Tensor:
    """Runs prefix up to `pos_idx`, adds `delta_vec` at Layer 11 (last token), returns next-token logits."""
    ids = torch.tensor([token_ids[: pos_idx + 1]], dtype=torch.long, device=device)
    T = ids.shape[1]
    pos = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)
    h = model.transformer.wte(ids) + model.transformer.wpe(pos)
    for l_idx in range(len(model.transformer.h)):
        h = model.transformer.h[l_idx](h)
        if l_idx == TARGET_LAYER and delta_vec is not None:
            h = h.clone()
            h[0, -1] = h[0, -1] + delta_vec
    return model.lm_head(model.transformer.ln_f(h))[0, -1]


@torch.no_grad()
def forward_ablate_single_feature(model, sae: TopKSAE, token_ids: list[int], pos_idx: int, fid: int | None, device: str) -> torch.Tensor:
    """Splices SAE at Layer 11 (last token), optionally zeroing one feature `fid`."""
    ids = torch.tensor([token_ids[: pos_idx + 1]], dtype=torch.long, device=device)
    T = ids.shape[1]
    pos = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)
    h = model.transformer.wte(ids) + model.transformer.wpe(pos)
    for l_idx in range(len(model.transformer.h)):
        h = model.transformer.h[l_idx](h)
        if l_idx == TARGET_LAYER:
            x_last = h[0, -1:].clone()
            f, _, _ = sae.encode(x_last)
            if fid is not None:
                f = f.clone()
                f[0, fid] = 0.0
            h = h.clone()
            h[0, -1:] = sae.decode(f)
    return model.lm_head(model.transformer.ln_f(h))[0, -1]


@torch.no_grad()
def greedy_generate_number_steered(model, tokenizer: CIFTokenizer, token_ids: list[int], pos_idx: int, delta_vec: torch.Tensor | None, device: str, steps: int = 7) -> float | None:
    """Greedily generates `_cell_length_a` while steering Layer 11 at the initial `pos_idx` token."""
    curr = list(token_ids[: pos_idx + 1])
    for step in range(steps):
        ids = torch.tensor([curr], dtype=torch.long, device=device)
        T = ids.shape[1]
        pos = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)
        h = model.transformer.wte(ids) + model.transformer.wpe(pos)
        for l_idx in range(len(model.transformer.h)):
            h = model.transformer.h[l_idx](h)
            if l_idx == TARGET_LAYER and delta_vec is not None:
                h = h.clone()
                h[0, pos_idx] = h[0, pos_idx] + delta_vec
        logits = model.lm_head(model.transformer.ln_f(h))[0, -1]
        nxt = int(torch.argmax(logits))
        if nxt == tokenizer.token_to_id["\n"]:
            break
        curr.append(nxt)
    gen = tokenizer.decode(curr[pos_idx + 1 :]).strip()
    if re.match(r"^\d{1,2}\.\d{1,4}$", gen):
        v = float(gen)
        if 1.0 <= v <= 30.0:
            return v
    return None


def run_causal_checks(model, sae: TopKSAE, test_records: list[dict], analysis: dict, tokenizer: CIFTokenizer, device: str) -> dict:
    """Runs 3 live single-feature causal steering/ablation checks vs. 5 random SAE features."""
    rng = random.Random(SEED)
    W_dec = sae.W_dec.detach()  # [1024, 4096], unit norm columns
    targets = analysis["steering_targets"]
    pstats = analysis["_pos_stats"]

    fid_gamma = targets["gamma_120"]["feature_id"]
    fid_a = targets["lattice_a"]["feature_id"]
    sign_a = 1.0 if targets["lattice_a"]["pearson_r"] >= 0 else -1.0
    fid_b_eq_a = targets["b_eq_a_symmetry"]["feature_id"]

    # Pick 5 random control features excluding our 3 target features
    used = {fid_gamma, fid_a, fid_b_eq_a}
    rand_fids = []
    while len(rand_fids) < 5:
        rf = rng.randrange(sae.n_features)
        if rf not in used:
            rand_fids.append(rf)
            used.add(rf)

    # --- Test 1: Gamma = 120 deg Angle Steering & Ablation ---
    id_1 = tokenizer.encode(["1"])[0]
    id_9 = tokenizer.encode(["9"])[0]
    cifs_90 = [r for r in test_records if abs(r["gamma"] - 90.0) < 0.5][:25]
    cifs_120 = [r for r in test_records if r["is_gamma_120"]][:25]
    # Scale to ~3x 95th percentile natural activation (~120 in 200M) to overcome -69 baseline logit gap
    strength_gamma = max(120.0, 3.0 * pstats["gamma_p95_on"])

    clean_p1_90, steer_p1_90, rand_p1_90 = [], [], []
    for rec in cifs_90:
        p_c = F.softmax(forward_steer_l11(model, rec["token_ids"], rec["pos_gamma"], None, device), dim=-1)[id_1].item() * 100.0
        p_s = F.softmax(forward_steer_l11(model, rec["token_ids"], rec["pos_gamma"], strength_gamma * W_dec[:, fid_gamma], device), dim=-1)[id_1].item() * 100.0
        p_r = np.mean([
            F.softmax(forward_steer_l11(model, rec["token_ids"], rec["pos_gamma"], strength_gamma * W_dec[:, rf], device), dim=-1)[id_1].item() * 100.0
            for rf in rand_fids
        ])
        clean_p1_90.append(p_c)
        steer_p1_90.append(p_s)
        rand_p1_90.append(float(p_r))

    sae_p1_120, abl_p1_120, rand_abl_120 = [], [], []
    for rec in cifs_120:
        p_base = F.softmax(forward_ablate_single_feature(model, sae, rec["token_ids"], rec["pos_gamma"], None, device), dim=-1)[id_1].item() * 100.0
        p_abl = F.softmax(forward_ablate_single_feature(model, sae, rec["token_ids"], rec["pos_gamma"], fid_gamma, device), dim=-1)[id_1].item() * 100.0
        p_r = np.mean([
            F.softmax(forward_ablate_single_feature(model, sae, rec["token_ids"], rec["pos_gamma"], rf, device), dim=-1)[id_1].item() * 100.0
            for rf in rand_fids
        ])
        sae_p1_120.append(p_base)
        abl_p1_120.append(p_abl)
        rand_abl_120.append(float(p_r))

    # --- Test 2: Lattice Constant `a` Continuous Steering ---
    cifs_a = [r for r in test_records if 3.0 <= r["a"] <= 9.0][:30]
    strength_a = max(18.0, 2.5 * max(pstats["a_p95"], pstats["a_std"]))
    delta_plus_list, delta_minus_list, delta_rand_list = [], [], []
    for rec in cifs_a:
        v0 = greedy_generate_number_steered(model, tokenizer, rec["token_ids"], rec["pos_cell_a"], None, device)
        vp = greedy_generate_number_steered(model, tokenizer, rec["token_ids"], rec["pos_cell_a"], (sign_a * strength_a) * W_dec[:, fid_a], device)
        vm = greedy_generate_number_steered(model, tokenizer, rec["token_ids"], rec["pos_cell_a"], (-sign_a * strength_a) * W_dec[:, fid_a], device)
        if v0 is not None and vp is not None:
            delta_plus_list.append(vp - v0)
        if v0 is not None and vm is not None:
            delta_minus_list.append(vm - v0)
        r_shifts = []
        for rf in rand_fids[:3]:
            vr = greedy_generate_number_steered(model, tokenizer, rec["token_ids"], rec["pos_cell_a"], strength_a * W_dec[:, rf], device)
            if v0 is not None and vr is not None:
                r_shifts.append(vr - v0)
        if r_shifts:
            delta_rand_list.append(float(np.mean(r_shifts)))

    # --- Test 3: Symmetry `b = a` Copying Steering on Orthorhombic/Monoclinic (b != a) Crystals ---
    cifs_non_beq = [
        r for r in test_records
        if r["crystal_system"] in ("Orthorhombic", "Monoclinic")
        and int(r["a"]) != int(r["b"])
        and 1 <= int(r["a"]) <= 9
        and 1 <= int(r["b"]) <= 9
        and r["pos_cell_b"] > 0
    ][:30]
    strength_b_eq_a = max(80.0, 2.0 * pstats["b_eq_a_p95_on"])

    clean_pa, steer_pa, rand_pa = [], [], []
    for rec in cifs_non_beq:
        id_a_dig = tokenizer.encode([str(int(rec["a"]))])[0]
        p_c = F.softmax(forward_steer_l11(model, rec["token_ids"], rec["pos_cell_b"], None, device), dim=-1)[id_a_dig].item() * 100.0
        p_s = F.softmax(forward_steer_l11(model, rec["token_ids"], rec["pos_cell_b"], strength_b_eq_a * W_dec[:, fid_b_eq_a], device), dim=-1)[id_a_dig].item() * 100.0
        p_r = np.mean([
            F.softmax(forward_steer_l11(model, rec["token_ids"], rec["pos_cell_b"], strength_b_eq_a * W_dec[:, rf], device), dim=-1)[id_a_dig].item() * 100.0
            for rf in rand_fids
        ])
        clean_pa.append(p_c)
        steer_pa.append(p_s)
        rand_pa.append(float(p_r))

    return {
        "random_control_fids": rand_fids,
        "test1_gamma_120": {
            "feature_id": fid_gamma,
            "strength": round(strength_gamma, 2),
            "n_90_cifs": len(cifs_90),
            "n_120_cifs": len(cifs_120),
            "steer_on_90_clean_p120_pct": float(np.mean(clean_p1_90)),
            "steer_on_90_feature_p120_pct": float(np.mean(steer_p1_90)),
            "steer_on_90_random_p120_pct": float(np.mean(rand_p1_90)),
            "ablate_on_120_base_p120_pct": float(np.mean(sae_p1_120)),
            "ablate_on_120_feature_p120_pct": float(np.mean(abl_p1_120)),
            "ablate_on_120_random_p120_pct": float(np.mean(rand_abl_120)),
        },
        "test2_lattice_a": {
            "feature_id": fid_a,
            "pearson_r": targets["lattice_a"]["pearson_r"],
            "strength": round(strength_a, 2),
            "n_cifs": len(cifs_a),
            "mean_shift_plus_A": float(np.mean(delta_plus_list)) if delta_plus_list else 0.0,
            "mean_shift_minus_A": float(np.mean(delta_minus_list)) if delta_minus_list else 0.0,
            "mean_shift_random_A": float(np.mean(delta_rand_list)) if delta_rand_list else 0.0,
            "n_valid_plus": len(delta_plus_list),
            "n_valid_minus": len(delta_minus_list),
        },
        "test3_b_eq_a_copying": {
            "feature_id": fid_b_eq_a,
            "auroc": targets["b_eq_a_symmetry"]["auroc"],
            "strength": round(strength_b_eq_a, 2),
            "n_cifs": len(cifs_non_beq),
            "clean_p_copy_a_pct": float(np.mean(clean_pa)) if clean_pa else 0.0,
            "steer_feature_p_copy_a_pct": float(np.mean(steer_pa)) if steer_pa else 0.0,
            "steer_random_p_copy_a_pct": float(np.mean(rand_pa)) if rand_pa else 0.0,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Train & evaluate Layer-11 TopK SAE on CrystaLLM-200M.")
    parser.add_argument("--retrain", action="store_true", help="Force retraining SAE even if checkpoint exists.")
    args = parser.parse_args()

    t_all = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    model, gptconf, device = load_model("large")
    tokenizer = CIFTokenizer()
    assert gptconf.n_layer == 16 and gptconf.n_embd == D_MODEL

    print("\n" + "=" * 86)
    print(f"EXPERIMENT 4: TopK SAE ON CRYSTALLM-200M   Layer {TARGET_LAYER} (75% depth)   device = {device}")
    print("=" * 86)

    # 1. Sample 1,200 train + 400 held-out test CIFs from official test dataset
    print(f"\n[1/5] Loading and filtering real CIFs from {DATA_PATH.name}...")
    with gzip.open(DATA_PATH, "rb") as f:
        raw = pickle.load(f)
    rng = random.Random(SEED)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    train_seqs: list[list[int]] = []
    test_seqs: list[list[int]] = []
    test_records: list[dict] = []

    for idx in indices:
        if len(train_seqs) >= N_TRAIN_CIFS and len(test_seqs) >= N_TEST_CIFS:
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
        secs, p_sg, p_a, p_b, p_g = label_token_sections(in_tokens)
        if p_sg < 0 or p_a < 0 or p_b < 0 or p_g < 0:
            continue

        if len(train_seqs) < N_TRAIN_CIFS:
            train_seqs.append(in_ids)
        else:
            meta["token_ids"] = in_ids
            meta["target_ids"] = ids[1:]
            meta["sections"] = secs
            meta["pos_sg"] = p_sg
            meta["pos_cell_a"] = p_a
            meta["pos_cell_b"] = p_b
            meta["pos_gamma"] = p_g
            test_seqs.append(in_ids)
            test_records.append(meta)

    print(f"  Selected {len(train_seqs)} train CIFs ({sum(len(s) for s in train_seqs):,} tokens) "
          f"and {len(test_seqs)} test CIFs ({sum(len(s) for s in test_seqs):,} tokens).")

    # 2. Extract Layer 11 activations
    print(f"\n[2/5] Extracting Layer {TARGET_LAYER} activations from CrystaLLM-200M...")
    test_acts, test_offsets = extract_layer_activations(model, test_seqs, TARGET_LAYER, device)

    if SAE_CKPT_PATH.exists() and not args.retrain:
        print(f"  Loading cached 200M SAE from {SAE_CKPT_PATH}...")
        ckpt = torch.load(SAE_CKPT_PATH, map_location=device, weights_only=False)
        sae = TopKSAE(D_MODEL, N_FEATURES, TOP_K).to(device)
        sae.load_state_dict(ckpt["state_dict"])
        mean_vec = ckpt["mean_vec"]
        train_history = ckpt["history"]
    else:
        train_acts, _ = extract_layer_activations(model, train_seqs, TARGET_LAYER, device)
        n_train = train_acts.shape[0]
        mean_vec = torch.zeros(D_MODEL, dtype=torch.float64)
        for st in range(0, n_train, 65536):
            mean_vec += train_acts[st : st + 65536].double().sum(dim=0)
        mean_vec = (mean_vec / n_train).float()

        print(f"\n[3/5] Training TopK SAE ({D_MODEL} -> {N_FEATURES}, k={TOP_K}, {EPOCHS} epochs)...")
        sae = TopKSAE(D_MODEL, N_FEATURES, TOP_K).to(device)
        sae.init_bias_from_mean_(mean_vec)

        opt = torch.optim.Adam(sae.parameters(), lr=LR)
        steps_per_ep = n_train // BATCH_SIZE
        total_steps = EPOCHS * steps_per_ep
        warmup = min(150, total_steps // 10)

        def lr_fn(step: int) -> float:
            if step < warmup:
                return float(step + 1) / max(1, warmup)
            prog = (step - warmup) / max(1, total_steps - warmup)
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        steps_since_fired = torch.zeros(N_FEATURES, dtype=torch.long, device=device)
        train_history = []

        for ep in range(1, EPOCHS + 1):
            sae.train()
            perm = torch.randperm(n_train)
            ep_mse = 0.0
            nb = 0
            for st in range(0, n_train - BATCH_SIZE + 1, BATCH_SIZE):
                xb = train_acts[perm[st : st + BATCH_SIZE]].to(device=device, dtype=torch.float32)
                x_hat, f, pre, _ = sae(xb)
                err = xb - x_hat
                mse = (err * err).mean()

                with torch.no_grad():
                    fired = (f > 0).any(dim=0)
                    steps_since_fired = torch.where(fired, torch.zeros_like(steps_since_fired), steps_since_fired + 1)

                dead_mask = steps_since_fired > DEAD_STEPS_THRESH
                n_dead = int(dead_mask.sum().item())
                if n_dead > 0:
                    k_aux = min(AUXK_K, n_dead)
                    aux_v, aux_i = torch.topk(pre * dead_mask.float(), k_aux, dim=-1)
                    f_aux = torch.zeros_like(pre)
                    f_aux.scatter_(-1, aux_i, aux_v)
                    e_hat = F.linear(f_aux, sae.W_dec)
                    aux_loss = ((err.detach() - e_hat) ** 2).mean()
                else:
                    aux_loss = torch.zeros((), device=device)

                loss = mse + AUXK_COEF * aux_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                sae.remove_parallel_grad_()
                opt.step()
                sae.normalize_decoder_()
                sched.step()
                ep_mse += mse.item()
                nb += 1

            ev = evaluate_reconstruction(sae, test_acts, device)
            row = {
                "epoch": ep,
                "train_mse": ep_mse / max(1, nb),
                "test_r2": ev["r2_explained_var"],
                "test_cos": ev["mean_cosine_sim"],
                "alive": ev["alive_features"],
            }
            train_history.append(row)
            print(
                f"  Epoch {ep:2d}/{EPOCHS}   train_mse={row['train_mse']:.4f}   "
                f"test_R2={row['test_r2']*100:5.2f}%   cos={row['test_cos']:.4f}   alive={row['alive']}/{N_FEATURES}"
            )

        torch.save({
            "config": {"target_layer": TARGET_LAYER, "d_in": D_MODEL, "n_features": N_FEATURES, "k": TOP_K},
            "state_dict": {k: v.detach().cpu() for k, v in sae.state_dict().items()},
            "mean_vec": mean_vec.cpu(),
            "history": train_history,
        }, SAE_CKPT_PATH)
        del train_acts

    # 3. Reconstruction + Live Splice Fidelity
    recon = evaluate_reconstruction(sae, test_acts, device)
    print(f"\n[4/5] Live Layer {TARGET_LAYER} Splice Fidelity on {N_LIVE_EVAL_CIFS} held-out crystals...")
    fidelity = evaluate_live_fidelity(model, sae, test_records[:N_LIVE_EVAL_CIFS], TARGET_LAYER, mean_vec, device)
    print(
        f"  Test R^2 = {recon['r2_explained_var']*100:.2f}%     Cosine = {recon['mean_cosine_sim']:.4f}     "
        f"Alive = {recon['alive_features']}/{N_FEATURES}"
    )
    print(
        f"  Live NLL (all):  Clean={fidelity['clean_nll_all']:.4f}   SAE={fidelity['sae_nll_all']:.4f}   "
        f"MeanAbl={fidelity['mean_ablation_nll_all']:.4f}   "
        f"Loss Recovered={fidelity['loss_recovered_all']*100:.2f}%   Top1 Agree={fidelity['top1_agreement_all']*100:.2f}%"
    )

    # 4. Feature Discovery across all 4,096 features
    print("\n[5/5] Analyzing all 4,096 features & running single-feature causal steering...")
    analysis = analyze_4096_features(sae, test_acts, test_records, test_offsets, tokenizer, device)

    print("\n  Top Binary Concepts (AUROC on 400 unseen crystals):")
    for c in sorted(analysis["binary_concepts"], key=lambda x: x["auroc"], reverse=True)[:10]:
        print(f"    F{c['feature_id']:<5d}   {c['concept']:<24}   AUROC = {c['auroc']:.3f}   ({c['scope']})")

    print("\n  Top Continuous Physical Properties (Pearson r on 400 unseen crystals):")
    for c in sorted(analysis["continuous_concepts"], key=lambda x: x["abs_r"], reverse=True)[:8]:
        print(f"    F{c['feature_id']:<5d}   {c['property']:<24}   r = {c['pearson_r']:+.3f}   ({c['scope']})")

    # 5. Live Single-Feature Causal Steering & Ablation
    causal = run_causal_checks(model, sae, test_records, analysis, tokenizer, device)

    t1 = causal["test1_gamma_120"]
    t2 = causal["test2_lattice_a"]
    t3 = causal["test3_b_eq_a_copying"]
    print("\n  Live Causal Steering & Ablation Results (200M Layer 11):")
    print(
        f"    1) Gamma=120 (F{t1['feature_id']}):   "
        f"Steer on 90 deg P('120'): {t1['steer_on_90_clean_p120_pct']:.1f}% -> {t1['steer_on_90_feature_p120_pct']:.1f}% "
        f"(random: {t1['steer_on_90_random_p120_pct']:.1f}%)   |   "
        f"Ablate on 120 deg: {t1['ablate_on_120_base_p120_pct']:.1f}% -> {t1['ablate_on_120_feature_p120_pct']:.1f}% "
        f"(random: {t1['ablate_on_120_random_p120_pct']:.1f}%)"
    )
    print(
        f"    2) Lattice a (F{t2['feature_id']}):   "
        f"+steer = {t2['mean_shift_plus_A']:+.3f} A     -steer = {t2['mean_shift_minus_A']:+.3f} A     "
        f"random = {t2['mean_shift_random_A']:+.3f} A"
    )
    print(
        f"    3) Symmetry b=a (F{t3['feature_id']}):   "
        f"Orthorhombic/Monoclinic P(copy a): {t3['clean_p_copy_a_pct']:.1f}% -> {t3['steer_feature_p_copy_a_pct']:.1f}% "
        f"(random: {t3['steer_random_p_copy_a_pct']:.1f}%)"
    )

    # Strip private helper key before saving JSON
    analysis_clean = {k: v for k, v in analysis.items() if not k.startswith("_")}
    payload = {
        "model": {"name": "crystallm_v1_large", "params_M": 201.74, "n_layer": 16, "d_model": D_MODEL},
        "sae_config": {
            "target_layer": TARGET_LAYER,
            "depth_pct": 100.0 * (TARGET_LAYER + 1) / 16.0,
            "n_features": N_FEATURES,
            "expansion": N_FEATURES // D_MODEL,
            "top_k": TOP_K,
            "sparsity_pct": 100.0 * (1.0 - TOP_K / N_FEATURES),
            "n_train_cifs": len(train_seqs),
            "n_test_cifs": len(test_seqs),
            "n_train_tokens": sum(len(s) for s in train_seqs),
            "n_test_tokens": sum(len(s) for s in test_seqs),
        },
        "train_history": train_history,
        "reconstruction": recon,
        "live_fidelity": fidelity,
        "analysis": analysis_clean,
        "causal_checks": causal,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved all 200M SAE metrics to {OUT_JSON}   (Total elapsed: {time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
