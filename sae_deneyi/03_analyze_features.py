"""Step 3: Analyze what the 2,048 learned TopK SAE features represent on 600 held-out crystals.

Everything here is evaluated strictly on the 600 test crystals (202,083 tokens) that
were NEVER seen during SAE training.

Analyses (all simple, standard, and easy to verify):
  1. CIF Section Specialization: which of the 9 CIF sections each feature fires in.
  2. Token-level vs. Abstract Crystal-level classification.
  3. Crystallographic & Chemical Concept Discovery (AUROC on 600 held-out crystals):
     - 6 Crystal Systems (all with n >= 15)
     - Frequent Space Groups (all with n >= 15)
     - Angle Regimes (gamma = 120 deg, non-orthogonal cells)
     - 9 Chemical Families (evaluated both structurally AND at pos_sg before any structure)
  4. Continuous Physical Properties (Pearson r & Spearman rho at pos_cell_a and struct_mean):
     - a, log(volume), vol_per_atom, mean_eneg, mean_radius, mean_ionic_radius, Z, n_sites
  5. Human-readable top-activation CIF context snippets for the best discovered features.
"""
import json
import math
import os
import sys
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

SAE_DIR = os.path.dirname(os.path.abspath(__file__))
CRYSTALLM_ROOT = os.path.abspath(os.path.join(SAE_DIR, "..", ".."))
if CRYSTALLM_ROOT not in sys.path:
    sys.path.insert(0, CRYSTALLM_ROOT)

from crystallm import CIFTokenizer

CACHE_DIR = os.path.join(SAE_DIR, "cache")
RESULTS_DIR = os.path.join(SAE_DIR, "results")

# Reuse exact TopKSAE class from 02_train_sae.py
sys.path.insert(0, SAE_DIR)
from importlib import import_module
TopKSAE = import_module("02_train_sae").TopKSAE


@torch.no_grad()
def encode_all_test_tokens(sae: TopKSAE, test_acts_f16: torch.Tensor, device: str, batch_size: int = 4096):
    """Return sparse top-k indices (N, k) and values (N, k) on CPU to keep memory tiny."""
    sae.eval()
    n = test_acts_f16.shape[0]
    k = sae.k
    all_idx = torch.empty((n, k), dtype=torch.int32)
    all_val = torch.empty((n, k), dtype=torch.float32)

    for start in range(0, n, batch_size):
        xb = test_acts_f16[start : start + batch_size].to(device=device, dtype=torch.float32)
        _, pre, top_idx = sae.encode(xb)
        top_vals = torch.gather(pre, -1, top_idx)
        all_idx[start : start + xb.shape[0]] = top_idx.cpu().to(torch.int32)
        all_val[start : start + xb.shape[0]] = top_vals.cpu()
    return all_idx.numpy(), all_val.numpy()


def build_pooled_matrices(
    top_idx: np.ndarray,
    top_val: np.ndarray,
    crystals: List[Dict],
    n_features: int,
):
    """Build 4 clean crystal-level feature matrices (600, 2048):
      - struct_mean : mean activation across structural tokens (from pos_sg onward)
      - all_mean    : mean activation across all tokens in the crystal
      - at_sg       : activation at exact space-group prediction position (pos_sg)
      - at_cell_a   : activation at exact _cell_length_a prediction position (pos_cell_a)
      - at_gamma    : activation at exact _cell_angle_gamma prediction position (pos_gamma)
    """
    n_c = len(crystals)
    struct_mean = np.zeros((n_c, n_features), dtype=np.float32)
    all_mean = np.zeros((n_c, n_features), dtype=np.float32)
    at_sg = np.zeros((n_c, n_features), dtype=np.float32)
    at_cell_a = np.zeros((n_c, n_features), dtype=np.float32)
    at_gamma = np.zeros((n_c, n_features), dtype=np.float32)

    for i, rec in enumerate(crystals):
        s0, e0 = rec["offset_start"], rec["offset_end"]
        pos_sg = rec["pos_sg"]
        pos_a = rec["pos_cell_a"]
        pos_g = rec["pos_gamma"]

        # All tokens mean
        idxs = top_idx[s0:e0]
        vals = top_val[s0:e0]
        np.add.at(all_mean[i], idxs.ravel(), vals.ravel())
        all_mean[i] /= max(1, e0 - s0)

        # Structural tokens mean (pos_sg .. end)
        st_s = s0 + pos_sg
        st_idxs = top_idx[st_s:e0]
        st_vals = top_val[st_s:e0]
        np.add.at(struct_mean[i], st_idxs.ravel(), st_vals.ravel())
        struct_mean[i] /= max(1, e0 - st_s)

        # Exact prediction positions
        at_sg[i, top_idx[s0 + pos_sg]] = top_val[s0 + pos_sg]
        at_cell_a[i, top_idx[s0 + pos_a]] = top_val[s0 + pos_a]
        at_gamma[i, top_idx[s0 + pos_g]] = top_val[s0 + pos_g]

    return struct_mean, all_mean, at_sg, at_cell_a, at_gamma


def get_feature_context_examples(
    feat_id: int,
    top_idx: np.ndarray,
    top_val: np.ndarray,
    crystals: List[Dict],
    id_to_tok: Dict[int, str],
    section_names: List[str],
    n_examples: int = 6,
) -> Dict:
    """Inspect where a single SAE feature activates most strongly across the 600 test crystals."""
    # Find all token positions where feat_id is in top-k with value > 0
    mask = (top_idx == feat_id) & (top_val > 0)
    tok_pos, k_pos = np.where(mask)
    if len(tok_pos) == 0:
        return {"n_fires": 0, "top_tokens": [], "examples": []}

    acts = top_val[tok_pos, k_pos]
    # Build crystal lookup via searchsorted on offset_end
    ends = np.array([r["offset_end"] for r in crystals], dtype=np.int64)
    c_ids = np.searchsorted(ends, tok_pos, side="right")

    # Token string distribution across all firings
    tok_counter = Counter()
    sec_counter = Counter()
    for gp, ci, a_val in zip(tok_pos, c_ids, acts):
        rec = crystals[ci]
        lp = int(gp - rec["offset_start"])
        t_str = id_to_tok.get(rec["token_ids"][lp], "?")
        tok_counter[t_str] += float(a_val)
        sec_counter[section_names[rec["sections"][lp]]] += float(a_val)

    tot_act = float(acts.sum())
    top_tokens = [(t, round(v / tot_act, 3)) for t, v in tok_counter.most_common(6)]
    top_sections = [(s, round(v / tot_act, 3)) for s, v in sec_counter.most_common(3)]

    # Top diverse crystal examples (max 1 per crystal so we see generalization across crystals!)
    order = np.argsort(-acts)
    seen_c = set()
    examples = []
    for o in order:
        ci = int(c_ids[o])
        if ci in seen_c:
            continue
        seen_c.add(ci)
        rec = crystals[ci]
        gp = int(tok_pos[o])
        lp = int(gp - rec["offset_start"])
        lo = max(0, lp - 8)
        hi = min(len(rec["token_ids"]), lp + 7)
        toks = [id_to_tok.get(tid, "?") for tid in rec["token_ids"][lo:hi]]
        # Mark the exact firing token with [[...]]
        rel = lp - lo
        toks[rel] = f"[[{toks[rel]}]]"
        snippet = "".join(toks).replace("\n", " ↵ ")
        examples.append({
            "formula": rec["formula"],
            "space_group": rec["space_group"],
            "crystal_system": rec["crystal_system"],
            "a": round(rec["a"], 3),
            "gamma": round(rec["gamma"], 1),
            "section": section_names[rec["sections"][lp]],
            "activation": round(float(acts[o]), 3),
            "snippet": snippet,
        })
        if len(examples) >= n_examples:
            break

    return {
        "n_fires": int(len(tok_pos)),
        "fire_rate_pct": round(len(tok_pos) / top_idx.shape[0] * 100.0, 3),
        "n_unique_crystals": int(len(set(c_ids.tolist()))),
        "max_act": round(float(acts.max()), 3),
        "top_tokens": top_tokens,
        "top_sections": top_sections,
        "examples": examples,
    }


def best_auroc_features(mat: np.ndarray, y_bin: np.ndarray, top_n: int = 3) -> List[Dict]:
    """Find top single SAE features by AUROC for a binary crystal label."""
    if y_bin.sum() < 15 or (len(y_bin) - y_bin.sum()) < 15:
        return []
    pos_mask = y_bin == 1
    neg_mask = y_bin == 0
    # Fast filter: only score features that fire on at least 5 crystals
    active_counts = (mat > 0).sum(axis=0)
    cand = np.where(active_counts >= 5)[0]
    scored = []
    for j in cand:
        col = mat[:, j]
        auc = roc_auc_score(y_bin, col)
        # Keep positive detectors (higher activation => concept present)
        if auc >= 0.5:
            scored.append((
                float(auc),
                int(j),
                float(col[pos_mask].mean()),
                float(col[neg_mask].mean()),
                float((col[pos_mask] > 0).mean()),
                float((col[neg_mask] > 0).mean()),
            ))
    scored.sort(key=lambda x: -x[0])
    out = []
    for auc, j, mp, mn, fp, fn in scored[:top_n]:
        out.append({
            "feature_id": j,
            "auroc": round(auc, 4),
            "mean_pos": round(mp, 4),
            "mean_neg": round(mn, 4),
            "fire_frac_pos": round(fp, 3),
            "fire_frac_neg": round(fn, 3),
        })
    return out


def best_corr_features(mat: np.ndarray, y_cont: np.ndarray, top_n: int = 3) -> List[Dict]:
    """Find top single SAE features by |Pearson r| for a continuous physical property."""
    active_counts = (mat > 0).sum(axis=0)
    cand = np.where(active_counts >= 15)[0]
    y_c = y_cont - y_cont.mean()
    y_norm = np.linalg.norm(y_c) + 1e-12

    X = mat[:, cand]
    X_c = X - X.mean(axis=0, keepdims=True)
    X_norm = np.linalg.norm(X_c, axis=0) + 1e-12
    rs = (X_c.T @ y_c) / (X_norm * y_norm)

    order = np.argsort(-np.abs(rs))[:top_n]
    out = []
    for o in order:
        j = int(cand[o])
        col = mat[:, j]
        r_val, r_p = pearsonr(col, y_cont)
        rho_val, rho_p = spearmanr(col, y_cont)
        out.append({
            "feature_id": j,
            "pearson_r": round(float(r_val), 4),
            "pearson_p": float(r_p),
            "spearman_rho": round(float(rho_val), 4),
            "n_active_crystals": int((col > 0).sum()),
        })
    return out


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = CIFTokenizer()
    id_to_tok = tok.id_to_token

    ckpt = torch.load(os.path.join(RESULTS_DIR, "sae_l5_top16.pt"), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    sae = TopKSAE(d_in=cfg["d_in"], n_features=cfg["n_features"], k=cfg["k"]).to(device)
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    test_acts = torch.load(os.path.join(CACHE_DIR, "test_acts_l5.pt"), weights_only=True)
    with open(os.path.join(CACHE_DIR, "test_meta.json")) as f:
        meta = json.load(f)
    crystals = meta["crystals"]
    section_names = meta["section_names"]
    n_features = cfg["n_features"]

    print(f"Encoding {test_acts.shape[0]:,} held-out test tokens across {len(crystals)} crystals...")
    top_idx, top_val = encode_all_test_tokens(sae, test_acts, device)

    # ------------------------------------------------------------------
    # 1. CIF Section Specialization & Token Purity across all 2,048 features
    # ------------------------------------------------------------------
    n_sec = len(section_names)
    sec_of_tok = np.concatenate([np.array(r["sections"], dtype=np.int32) for r in crystals])
    tid_of_tok = np.concatenate([np.array(r["token_ids"], dtype=np.int32) for r in crystals])
    assert len(sec_of_tok) == top_idx.shape[0]

    feat_sec_mass = np.zeros((n_features, n_sec), dtype=np.float64)
    feat_fire_count = np.zeros(n_features, dtype=np.int64)
    # Vectorized accumulation over k=16 slots
    for slot in range(top_idx.shape[1]):
        fids = top_idx[:, slot]
        vals = top_val[:, slot]
        pos = vals > 0
        np.add.at(feat_sec_mass, (fids[pos], sec_of_tok[pos]), vals[pos])
        np.add.at(feat_fire_count, fids[pos], 1)

    tot_mass = feat_sec_mass.sum(axis=1)
    alive_mask = tot_mass > 0
    sec_fracs = np.divide(feat_sec_mass, tot_mass[:, None], out=np.zeros_like(feat_sec_mass), where=tot_mass[:, None] > 0)
    dom_sec = sec_fracs.argmax(axis=1)
    sec_purity = sec_fracs.max(axis=1)

    # Also compute single-token purity (to distinguish literal token detectors vs broader features)
    n_vocab = max(id_to_tok.keys()) + 1
    feat_tok_mass = np.zeros((n_features, n_vocab), dtype=np.float64)
    for slot in range(top_idx.shape[1]):
        fids = top_idx[:, slot]
        vals = top_val[:, slot]
        pos = vals > 0
        np.add.at(feat_tok_mass, (fids[pos], tid_of_tok[pos]), vals[pos])
    tok_purity = np.divide(feat_tok_mass.max(axis=1), tot_mass, out=np.zeros(n_features), where=tot_mass > 0)

    section_summary = {}
    for s_idx, s_name in enumerate(section_names):
        m = alive_mask & (dom_sec == s_idx)
        section_summary[s_name] = {
            "n_dominant_features": int(m.sum()),
            "n_purity_ge_70": int((m & (sec_purity >= 0.70)).sum()),
            "n_purity_ge_90": int((m & (sec_purity >= 0.90)).sum()),
            "token_share_pct": round(float((sec_of_tok == s_idx).mean() * 100.0), 2),
        }

    print("\n=== 1. CIF SECTION SPECIALIZATION (2,048 Features on 202,083 Held-Out Tokens) ===")
    print(f"  Alive features: {int(alive_mask.sum())}/{n_features}")
    print(f"  Section purity >= 70%: {int((alive_mask & (sec_purity >= 0.70)).sum())} ({(alive_mask & (sec_purity >= 0.70)).mean()*100:.1f}%)")
    print(f"  Section purity >= 90%: {int((alive_mask & (sec_purity >= 0.90)).sum())} ({(alive_mask & (sec_purity >= 0.90)).mean()*100:.1f}%)")
    print(f"  Single-token purity >= 80% (literal token detectors): {int((alive_mask & (tok_purity >= 0.80)).sum())} ({(alive_mask & (tok_purity >= 0.80)).mean()*100:.1f}%)")
    print(f"  Multi-token contextual features (tok_purity < 50%):   {int((alive_mask & (tok_purity < 0.50)).sum())} ({(alive_mask & (tok_purity < 0.50)).mean()*100:.1f}%)")
    for s_name, d in section_summary.items():
        print(f"    {s_name:18s}: {d['n_dominant_features']:4d} features (purity>=70%: {d['n_purity_ge_70']:4d}, >=90%: {d['n_purity_ge_90']:4d}) | token share: {d['token_share_pct']:5.1f}%")

    # ------------------------------------------------------------------
    # 2. Build Crystal-Level Feature Matrices & Discover Concepts
    # ------------------------------------------------------------------
    struct_mean, all_mean, at_sg, at_cell_a, at_gamma = build_pooled_matrices(
        top_idx, top_val, crystals, n_features
    )

    # 2A. Crystal Systems (all with n >= 15)
    cs_results = {}
    print("\n=== 2A. CRYSTAL SYSTEM DETECTORS (600 Held-Out Crystals, struct_mean) ===")
    for cs in ["Cubic", "Orthorhombic", "Tetragonal", "Monoclinic", "Trigonal", "Hexagonal", "Triclinic"]:
        y = np.array([1 if r["crystal_system"] == cs else 0 for r in crystals], dtype=np.int32)
        n_pos = int(y.sum())
        if n_pos < 15:
            print(f"  {cs:14s}: skipped (n={n_pos} < 15)")
            continue
        top_struct = best_auroc_features(struct_mean, y, top_n=3)
        top_a = best_auroc_features(at_cell_a, y, top_n=2)
        cs_results[cs] = {"n_pos": n_pos, "struct_mean_top": top_struct, "at_cell_a_top": top_a}
        b = top_struct[0]
        ba = top_a[0] if top_a else None
        extra = f" | at_cell_a: F{ba['feature_id']} AUROC={ba['auroc']:.3f}" if ba else ""
        print(f"  {cs:14s} (n={n_pos:3d}): F{b['feature_id']:4d} AUROC={b['auroc']:.4f} (fires {b['fire_frac_pos']*100:.0f}% pos vs {b['fire_frac_neg']*100:.0f}% neg){extra}")

    # 2B. Frequent Space Groups (n >= 15)
    sg_counts = Counter(r["space_group"] for r in crystals)
    sg_results = {}
    print("\n=== 2B. SPACE GROUP DETECTORS (n >= 15 in 600 Test Crystals) ===")
    for sg, cnt in sg_counts.most_common():
        if cnt < 15:
            break
        y = np.array([1 if r["space_group"] == sg else 0 for r in crystals], dtype=np.int32)
        top_struct = best_auroc_features(struct_mean, y, top_n=2)
        sg_results[sg] = {"n_pos": cnt, "struct_mean_top": top_struct}
        b = top_struct[0]
        print(f"  {sg:12s} (n={cnt:3d}): F{b['feature_id']:4d} AUROC={b['auroc']:.4f} (fires {b['fire_frac_pos']*100:.0f}% pos vs {b['fire_frac_neg']*100:.0f}% neg)")

    # 2C. Geometric Angle Regimes (gamma=120 and non-orthogonal)
    geom_results = {}
    print("\n=== 2C. ANGLE / GEOMETRY REGIME DETECTORS ===")
    for key, label in [("is_gamma_120", "gamma == 120 deg"), ("is_non_orthogonal", "Non-orthogonal cell")]:
        y = np.array([1 if r[key] else 0 for r in crystals], dtype=np.int32)
        top_struct = best_auroc_features(struct_mean, y, top_n=3)
        top_gam = best_auroc_features(at_gamma, y, top_n=3)
        geom_results[key] = {"n_pos": int(y.sum()), "struct_mean_top": top_struct, "at_gamma_top": top_gam}
        b = top_struct[0]
        bg = top_gam[0] if top_gam else None
        extra = f" | at_gamma: F{bg['feature_id']} AUROC={bg['auroc']:.4f}" if bg else ""
        print(f"  {label:22s} (n={int(y.sum()):3d}): struct F{b['feature_id']:4d} AUROC={b['auroc']:.4f}{extra}")

    # 2D. Chemical Families (checked at all_mean, struct_mean, AND at_sg BEFORE space group!)
    chem_keys = [
        ("is_oxide", "Oxides (O)"),
        ("is_halide", "Halides (F/Cl/Br/I)"),
        ("is_chalcogenide", "Chalcogenides (S/Se/Te)"),
        ("is_pnictide", "Pnictides (N/P/As/Sb/Bi)"),
        ("has_alkali", "Alkali (Li/Na/K/Rb/Cs)"),
        ("has_alkaline_earth", "Alkaline Earth (Mg/Ca/Sr/Ba)"),
        ("has_transition_metal", "Transition Metals"),
        ("has_lanthanide", "Lanthanides (La-Lu)"),
        ("has_B_C_Si", "Light Nonmetals (B/C/Si)"),
    ]
    chem_results = {}
    print("\n=== 2D. CHEMICAL FAMILY DETECTORS (struct_mean & at_sg BEFORE structure!) ===")
    for key, label in chem_keys:
        y = np.array([1 if r[key] else 0 for r in crystals], dtype=np.int32)
        n_pos = int(y.sum())
        if n_pos < 15:
            continue
        top_all = best_auroc_features(all_mean, y, top_n=3)
        top_struct = best_auroc_features(struct_mean, y, top_n=3)
        top_sg = best_auroc_features(at_sg, y, top_n=3)
        chem_results[key] = {
            "label": label,
            "n_pos": n_pos,
            "all_mean_top": top_all,
            "struct_mean_top": top_struct,
            "at_sg_top": top_sg,
        }
        bs = top_struct[0]
        bg = top_sg[0] if top_sg else None
        extra = f" | at_sg: F{bg['feature_id']} AUROC={bg['auroc']:.4f}" if bg else ""
        print(f"  {label:28s} (n={n_pos:3d}): struct F{bs['feature_id']:4d} AUROC={bs['auroc']:.4f}{extra}")

    # 2E. Continuous Physical Properties (at pos_cell_a AND struct_mean)
    cont_props = {
        "a": np.array([r["a"] for r in crystals], dtype=np.float64),
        "log_volume": np.array([math.log(max(r["volume"], 1e-6)) for r in crystals], dtype=np.float64),
        "vol_per_atom": np.array([r["vol_per_atom"] for r in crystals], dtype=np.float64),
        "mean_eneg": np.array([r["mean_eneg"] for r in crystals], dtype=np.float64),
        "mean_radius": np.array([r["mean_radius"] for r in crystals], dtype=np.float64),
        "mean_ionic_radius": np.array([r["mean_ionic_radius"] for r in crystals], dtype=np.float64),
        "sg_num": np.array([r["sg_num"] for r in crystals], dtype=np.float64),
        "Z": np.array([r["Z"] for r in crystals], dtype=np.float64),
        "n_sites": np.array([r["n_sites"] for r in crystals], dtype=np.float64),
        "n_elements": np.array([r["n_elements"] for r in crystals], dtype=np.float64),
    }
    cont_results = {}
    print("\n=== 2E. CONTINUOUS PHYSICAL PROPERTIES (Single Best SAE Feature) ===")
    for pname, y in cont_props.items():
        top_a = best_corr_features(at_cell_a, y, top_n=3)
        top_st = best_corr_features(struct_mean, y, top_n=3)
        cont_results[pname] = {"at_cell_a_top": top_a, "struct_mean_top": top_st}
        ba = top_a[0]
        bs = top_st[0]
        print(
            f"  {pname:18s} | at_cell_a: F{ba['feature_id']:4d} r={ba['pearson_r']:+.3f} (rho={ba['spearman_rho']:+.3f}) | "
            f"struct_mean: F{bs['feature_id']:4d} r={bs['pearson_r']:+.3f} (rho={bs['spearman_rho']:+.3f})"
        )

    # ------------------------------------------------------------------
    # 3. Collect Human-Readable Context Snippets for Top Discovered Features
    # ------------------------------------------------------------------
    showcase_fids = set()
    for d in cs_results.values():
        showcase_fids.add(d["struct_mean_top"][0]["feature_id"])
        if d["at_cell_a_top"]:
            showcase_fids.add(d["at_cell_a_top"][0]["feature_id"])
    for d in list(sg_results.values())[:6]:
        showcase_fids.add(d["struct_mean_top"][0]["feature_id"])
    for d in geom_results.values():
        showcase_fids.add(d["struct_mean_top"][0]["feature_id"])
        if d["at_gamma_top"]:
            showcase_fids.add(d["at_gamma_top"][0]["feature_id"])
    for d in chem_results.values():
        showcase_fids.add(d["struct_mean_top"][0]["feature_id"])
        if d["at_sg_top"]:
            showcase_fids.add(d["at_sg_top"][0]["feature_id"])
    for pname in ["a", "log_volume", "mean_eneg", "mean_radius", "vol_per_atom", "sg_num"]:
        showcase_fids.add(cont_results[pname]["at_cell_a_top"][0]["feature_id"])
        showcase_fids.add(cont_results[pname]["struct_mean_top"][0]["feature_id"])

    # Also grab 1 top specialized feature from atom_site_coords and sym_ops to inspect 3D geometry/symmetry
    for target_sec in ["atom_site_coords", "sym_ops", "cell_angles"]:
        s_idx = section_names.index(target_sec)
        cands = np.where(alive_mask & (dom_sec == s_idx) & (sec_purity >= 0.90) & (feat_fire_count >= 100) & (tok_purity < 0.75))[0]
        if len(cands) > 0:
            best_c = cands[np.argsort(-feat_fire_count[cands])[:3]]
            for fid in best_c:
                showcase_fids.add(int(fid))

    feature_profiles = {}
    for fid in sorted(showcase_fids):
        prof = get_feature_context_examples(fid, top_idx, top_val, crystals, id_to_tok, section_names, n_examples=5)
        prof["section_purity"] = round(float(sec_purity[fid]), 3)
        prof["dominant_section"] = section_names[int(dom_sec[fid])]
        prof["token_purity"] = round(float(tok_purity[fid]), 3)
        feature_profiles[str(fid)] = prof

    # ------------------------------------------------------------------
    # 4. Save Full Structured Results
    # ------------------------------------------------------------------
    out_path = os.path.join(RESULTS_DIR, "feature_analysis.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "summary": {
                    "n_test_crystals": len(crystals),
                    "n_test_tokens": int(top_idx.shape[0]),
                    "n_features": n_features,
                    "n_alive": int(alive_mask.sum()),
                    "n_sec_purity_ge_70": int((alive_mask & (sec_purity >= 0.70)).sum()),
                    "n_sec_purity_ge_90": int((alive_mask & (sec_purity >= 0.90)).sum()),
                    "n_tok_purity_ge_80": int((alive_mask & (tok_purity >= 0.80)).sum()),
                    "n_contextual_tok_lt_50": int((alive_mask & (tok_purity < 0.50)).sum()),
                    "median_fire_rate_pct": round(float(np.median(feat_fire_count[alive_mask] / top_idx.shape[0] * 100.0)), 4),
                },
                "section_summary": section_summary,
                "crystal_systems": cs_results,
                "space_groups": sg_results,
                "geometry_regimes": geom_results,
                "chemical_families": chem_results,
                "continuous_properties": cont_results,
                "feature_profiles": feature_profiles,
            },
            f,
            indent=2,
        )
    print(f"\nSaved complete feature analysis ({len(feature_profiles)} detailed profiles) to {out_path}")


if __name__ == "__main__":
    main()
