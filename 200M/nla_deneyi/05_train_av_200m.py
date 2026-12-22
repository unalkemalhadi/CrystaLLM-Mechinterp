"""Step 5: Train 200M Layer-11 Mini-AV (Activation Verbalizer: h_11 -> Plain English).

Architecture (Anthropic NLA Activation Verbalizer adapted cleanly for CrystaLLM-200M):
  - Input : ONLY a single 1024-dim Layer-11 residual vector `h_11` (ZERO CIF tokens!).
  - Bridge: LayerNorm(1024) + 2-layer residual MLP -> K=8 soft concept tokens [B, 8, 768].
  - LM    : Pretrained GPT-2 (124M, frozen base weights) + pure-PyTorch LoRA (r=16) on all
            12 attention/projection blocks (`c_attn`, `c_proj`) for fast, leak-free SFT in
            pure float32 on Apple Silicon MPS.
  - Data  : Exact same leak-free 2,400 train (2,160 fit / 240 val) and 400 SAE-matched held-out
            test crystals (0 reduced-formula overlap!) from `cache/nla_200m_l11_data.pt`.

Evaluations run automatically after training:
  1. Factual Accuracy & Hallucination Audit on all 400 unseen test crystals x 5 slots (2,000 texts):
     slot, crystal system, space group, b=a rule, gamma=120, beta oblique, chemical family,
     and parsed continuous lattice `a` (MAE & Pearson r) — vs Position-Mean & Random Null controls!
  2. Full Anthropic NLA Round-Trip Loop (`h_11 -> AV -> English z -> AR -> h_hat_11 -> Live 200M`):
     measures Within-Position R^2, Live 200M Loss Recovered %, and Top-1 Agreement through a pure
     ~25-word English text bottleneck!
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

NLA_DIR = Path(__file__).resolve().parent
DIR_200M = NLA_DIR.parent
if str(DIR_200M) not in sys.path:
    sys.path.insert(0, str(DIR_200M))

from common_200m import SEED, load_model
from exp4_sae_200m_train_eval import D_MODEL, TARGET_LAYER
from nla_captions import POSITIONS, chemical_families, make_caption, symmetry_b_eq_a

# Load Phase-1 AR helpers cleanly for full NLA round-trip evaluation
spec = importlib.util.spec_from_file_location("train_ar", str(NLA_DIR / "02_train_ar_200m.py"))
train_ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_ar)

CACHE_FILE = NLA_DIR / "cache" / "nla_200m_l11_data.pt"
RESULTS_DIR = NLA_DIR / "results"
AR_CKPT_FILE = RESULTS_DIR / "ar_200m_l11.pt"
AV_CKPT_FILE = RESULTS_DIR / "av_200m_l11.pt"
OUT_METRICS_FILE = RESULTS_DIR / "step5_av_metrics.json"
OUT_SAMPLES_FILE = RESULTS_DIR / "step5_av_test_generations.json"

LM_NAME = "gpt2"
N_PREFIX_TOKENS = 8
LORA_RANK = 16
LORA_ALPHA = 32.0
N_VAL_CIFS = 240
EPOCHS = 8
BATCH_SIZE = 32
MAX_GEN_TOKENS = 56
PROMPT_PREFIX = "Crystal thought: "


class Conv1DWithLoRA(nn.Module):
    """Wraps HuggingFace GPT-2 Conv1D (in_features -> out_features) with a frozen base + LoRA."""

    def __init__(self, base_conv1d: nn.Module, r: int = LORA_RANK, alpha: float = LORA_ALPHA, dropout: float = 0.05):
        super().__init__()
        self.base = base_conv1d
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base_conv1d.weight.shape  # GPT-2 Conv1D stores weight as [in, out]
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(in_f, r))
        self.lora_B = nn.Parameter(torch.zeros(r, out_f))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.drop(x) @ self.lora_A) @ self.lora_B
        return out + self.scale * delta


class ActivationAdapter(nn.Module):
    """Maps a single 1024-dim Layer-11 activation vector to K=8 GPT-2 soft prefix embeddings."""

    def __init__(self, d_in: int = D_MODEL, d_lm: int = 768, n_tokens: int = N_PREFIX_TOKENS):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_lm = d_lm
        self.in_norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, 1024)
        self.norm1 = nn.LayerNorm(1024)
        self.fc2 = nn.Linear(1024, n_tokens * d_lm)
        self.out_norm = nn.LayerNorm(d_lm)
        self.out_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(h)
        x = x + F.gelu(self.norm1(self.fc1(x)))
        toks = self.fc2(x).view(-1, self.n_tokens, self.d_lm)
        return self.out_norm(toks) * self.out_scale


class MiniAVModel(nn.Module):
    """Activation Verbalizer: maps h_11 [B, 1024] -> natural English explanation."""

    def __init__(self, lm_name: str = LM_NAME, n_prefix: int = N_PREFIX_TOKENS, lora_r: int = LORA_RANK):
        super().__init__()
        self.lm = AutoModelForCausalLM.from_pretrained(lm_name)
        for p in self.lm.parameters():
            p.requires_grad = False
        # Attach LoRA to every transformer block's attention + MLP output projections
        for blk in self.lm.transformer.h:
            blk.attn.c_attn = Conv1DWithLoRA(blk.attn.c_attn, r=lora_r)
            blk.attn.c_proj = Conv1DWithLoRA(blk.attn.c_proj, r=lora_r)
            blk.mlp.c_proj = Conv1DWithLoRA(blk.mlp.c_proj, r=lora_r)

        d_lm = self.lm.config.n_embd
        self.adapter = ActivationAdapter(d_in=D_MODEL, d_lm=d_lm, n_tokens=n_prefix)
        self.n_prefix = n_prefix

    def forward(self, h_vec: torch.Tensor, text_ids: torch.Tensor, text_mask: torch.Tensor, labels: torch.Tensor):
        B = h_vec.shape[0]
        prefix_embeds = self.adapter(h_vec)  # [B, K, d_lm]
        tok_embeds = self.lm.transformer.wte(text_ids)  # [B, L, d_lm]
        inputs_embeds = torch.cat([prefix_embeds, tok_embeds], dim=1)

        # Causal attention never attends right -> no 4D attention_mask needed for right-padded targets!
        hidden = self.lm.transformer(inputs_embeds=inputs_embeds, use_cache=False).last_hidden_state
        # Only compute 50k-vocab logits on positions predicting text tokens (from last prefix token onward)
        shift_hidden = hidden[:, self.n_prefix - 1 : -1, :]  # predicts text_ids[:, 0..L-1]
        shift_logits = self.lm.lm_head(shift_hidden)         # [B, L, V]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        return loss, shift_logits

    @torch.no_grad()
    def verbalize_batch(
        self,
        h_vecs: torch.Tensor,
        tok,
        device: str,
        max_new_tokens: int = MAX_GEN_TOKENS,
        batch_size: int = 64,
    ) -> list[str]:
        """Greedily decodes English explanations from raw Layer-11 vectors (ZERO CIF context)."""
        self.eval()
        prompt_ids = tok.encode(PROMPT_PREFIX, add_special_tokens=False)
        prompt_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        eos_id = tok.eos_token_id
        results: list[str] = []

        for st in range(0, h_vecs.shape[0], batch_size):
            hb = h_vecs[st : st + batch_size].to(device=device, dtype=torch.float32)
            B = hb.shape[0]
            pref_e = self.adapter(hb)  # [B, K, d_lm]
            pr_e = self.lm.transformer.wte(prompt_t.unsqueeze(0).expand(B, -1))
            inputs_embeds = torch.cat([pref_e, pr_e], dim=1)

            # First step with KV cache
            out = self.lm(inputs_embeds=inputs_embeds, use_cache=True)
            past = out.past_key_values
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1)  # [B]
            generated = [nxt.cpu().tolist()]
            finished = (nxt == eos_id)

            for _ in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                step_e = self.lm.transformer.wte(nxt.unsqueeze(1))
                out = self.lm(inputs_embeds=step_e, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1)
                generated.append(nxt.cpu().tolist())
                finished = finished | (nxt == eos_id)

            # Transpose [steps, B] -> [B, steps] and decode up to EOS
            gen_arr = np.array(generated, dtype=np.int64).T
            for bi in range(B):
                seq = []
                for tid in gen_arr[bi].tolist():
                    if tid == eos_id:
                        break
                    seq.append(tid)
                results.append(tok.decode(seq, skip_special_tokens=True).strip())

        return results

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Saves ONLY trainable adapter + LoRA weights (~25 MB instead of 500 MB!)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if "adapter." in k or "lora_" in k}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected, f"Unexpected keys in AV state dict: {unexpected}"


def parse_av_text(txt: str) -> dict:
    """Parses structured physical claims directly from AV's freely generated English sentence."""
    out: dict = {
        "slot": None,
        "crystal_system": None,
        "space_group": None,
        "b_eq_a": None,
        "gamma_120": None,
        "beta_oblique": None,
        "a_val": None,
        "b_val": None,
        "is_oxide": "oxide" in txt.lower(),
        "is_halide": "halide" in txt.lower(),
        "has_tm": "transition metal" in txt.lower(),
        "has_alkali": "alkali metal" in txt.lower(),
    }
    slot_map = {
        "space_group": "pos_sg",
        "cell_length_a": "pos_cell_a",
        "cell_length_b": "pos_cell_b",
        "cell_angle_beta": "pos_beta",
        "cell_angle_gamma": "pos_gamma",
    }
    m_slot = re.search(r"Position:\s*(\w+)", txt)
    if m_slot and m_slot.group(1) in slot_map:
        out["slot"] = slot_map[m_slot.group(1)]

    for cs in ("Cubic", "Tetragonal", "Orthorhombic", "Hexagonal", "Trigonal", "Monoclinic", "Triclinic"):
        if re.search(rf"\b{cs}\b", txt):
            out["crystal_system"] = cs
            break

    m_sg = re.search(r"crystal\s*\(([^)]+)\)", txt)
    if m_sg:
        out["space_group"] = m_sg.group(1).strip()

    if "b equals a" in txt:
        out["b_eq_a"] = True
    elif "b differs from a" in txt or "b different from a" in txt:
        out["b_eq_a"] = False

    if "gamma = 120" in txt or "120.0 deg" in txt:
        out["gamma_120"] = True
    elif "gamma = 90" in txt or "orthogonal angle gamma = 90" in txt:
        out["gamma_120"] = False

    if "oblique monoclinic angle beta" in txt:
        out["beta_oblique"] = True
    elif "orthogonal angle beta = 90" in txt:
        out["beta_oblique"] = False

    m_a = re.search(r"\ba\s*=\s*([0-9]+\.[0-9]+)\s*A", txt)
    if m_a:
        try:
            out["a_val"] = float(m_a.group(1))
        except ValueError:
            pass

    m_b = re.search(r"\bb\s*=\s*([0-9]+\.[0-9]+)\s*A", txt)
    if m_b:
        try:
            out["b_val"] = float(m_b.group(1))
        except ValueError:
            pass
    return out


def audit_av_generations(texts: list[str], test_records: list[dict], pos_ids: np.ndarray) -> dict:
    """Computes strict factual accuracy & hallucination rates across all 2,000 test generations."""
    slot_ok, sys_ok, sg_ok = [], [], []
    gamma_tp = gamma_fp = gamma_fn = gamma_tn = 0
    beta_tp = beta_fp = beta_fn = beta_tn = 0
    beq_ok = []
    a_true_all, a_pred_all = [], []
    a_true_pa, a_pred_pa = [], []
    ox_tp = ox_fp = ox_fn = ox_tn = 0
    hal_tp = hal_fp = hal_fn = hal_tn = 0

    for idx, txt in enumerate(texts):
        ci = idx // len(POSITIONS)
        pi = int(pos_ids[idx])
        pname = POSITIONS[pi]
        rec = test_records[ci]
        p = parse_av_text(txt)

        slot_ok.append(1.0 if p["slot"] == pname else 0.0)
        sys_ok.append(1.0 if p["crystal_system"] == rec["crystal_system"] else 0.0)
        sg_ok.append(1.0 if p["space_group"] == rec["space_group"] else 0.0)

        if pname == "pos_gamma":
            gt = bool(rec["is_gamma_120"])
            pr = bool(p["gamma_120"])
            if gt and pr: gamma_tp += 1
            elif (not gt) and pr: gamma_fp += 1
            elif gt and (not pr): gamma_fn += 1
            else: gamma_tn += 1

        if pname == "pos_beta":
            gt = abs(rec["beta"] - 90.0) > 0.5
            pr = bool(p["beta_oblique"])
            if gt and pr: beta_tp += 1
            elif (not gt) and pr: beta_fp += 1
            elif gt and (not pr): beta_fn += 1
            else: beta_tn += 1

        if pname == "pos_cell_b" and p["b_eq_a"] is not None:
            beq_ok.append(1.0 if p["b_eq_a"] == symmetry_b_eq_a(rec) else 0.0)

        if p["a_val"] is not None:
            a_true_all.append(float(rec["a"]))
            a_pred_all.append(p["a_val"])
            if pname == "pos_cell_a":
                a_true_pa.append(float(rec["a"]))
                a_pred_pa.append(p["a_val"])

        if pname in ("pos_sg", "pos_cell_a", "pos_cell_b"):
            gt_o, pr_o = bool(rec["is_oxide"]), bool(p["is_oxide"])
            if gt_o and pr_o: ox_tp += 1
            elif (not gt_o) and pr_o: ox_fp += 1
            elif gt_o and (not pr_o): ox_fn += 1
            else: ox_tn += 1

            gt_h, pr_h = bool(rec["is_halide"]), bool(p["is_halide"])
            if gt_h and pr_h: hal_tp += 1
            elif (not gt_h) and pr_h: hal_fp += 1
            elif gt_h and (not pr_h): hal_fn += 1
            else: hal_tn += 1

    def _prf(tp, fp, fn, tn):
        acc = (tp + tn) / max(1, tp + fp + fn + tn)
        prec = tp / max(1, tp + fp)
        rec_v = tp / max(1, tp + fn)
        f1 = 2 * prec * rec_v / max(1e-8, prec + rec_v)
        return {"acc": acc, "precision": prec, "recall": rec_v, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}

    def _reg(yt, yp):
        if len(yt) < 5:
            return {"n_parsed": len(yt), "mae_A": None, "pearson_r": None}
        a_t, a_p = np.array(yt), np.array(yp)
        r = float(np.corrcoef(a_t, a_p)[0, 1]) if np.std(a_p) > 1e-6 else 0.0
        return {"n_parsed": len(yt), "mae_A": float(np.mean(np.abs(a_t - a_p))), "pearson_r": r}

    # Per-slot crystal-system accuracy (note: at pos_sg model has NOT seen SG yet!)
    per_slot_sys = {}
    for pi, pname in enumerate(POSITIONS):
        vals = [sys_ok[i] for i in range(len(sys_ok)) if int(pos_ids[i]) == pi]
        per_slot_sys[pname] = float(np.mean(vals))

    return {
        "n_generations": len(texts),
        "slot_acc": float(np.mean(slot_ok)),
        "crystal_system_acc_all": float(np.mean(sys_ok)),
        "crystal_system_acc_post_sg": float(np.mean([sys_ok[i] for i in range(len(sys_ok)) if int(pos_ids[i]) > 0])),
        "crystal_system_acc_per_slot": per_slot_sys,
        "exact_space_group_acc_post_sg": float(np.mean([sg_ok[i] for i in range(len(sg_ok)) if int(pos_ids[i]) > 0])),
        "b_eq_a_rule_acc_at_pos_b": float(np.mean(beq_ok)) if beq_ok else 0.0,
        "gamma_120_at_pos_gamma": _prf(gamma_tp, gamma_fp, gamma_fn, gamma_tn),
        "beta_oblique_at_pos_beta": _prf(beta_tp, beta_fp, beta_fn, beta_tn),
        "lattice_a_all_slots": _reg(a_true_all, a_pred_all),
        "lattice_a_at_pos_cell_a": _reg(a_true_pa, a_pred_pa),
        "oxide_chem_family": _prf(ox_tp, ox_fp, ox_fn, ox_tn),
        "halide_chem_family": _prf(hal_tp, hal_fp, hal_fn, hal_tn),
    }


def prepare_token_tensors(texts: list[str], tok):
    """Builds padded [N, L] input_ids, attention_mask, and label tensors (loss only on target)."""
    prompt_ids = tok.encode(PROMPT_PREFIX, add_special_tokens=False)
    n_pr = len(prompt_ids)
    eos_id = tok.eos_token_id
    pad_id = tok.eos_token_id

    seqs = [prompt_ids + tok.encode(t, add_special_tokens=False) + [eos_id] for t in texts]
    max_len = max(len(s) for s in seqs)

    N = len(seqs)
    input_ids = torch.full((N, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((N, max_len), dtype=torch.long)
    labels = torch.full((N, max_len), -100, dtype=torch.long)

    for i, s in enumerate(seqs):
        L = len(s)
        input_ids[i, :L] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, n_pr:L] = torch.tensor(s[n_pr:], dtype=torch.long)

    return input_ids, attn_mask, labels


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print(f"NLA STEP 5: TRAIN 200M LAYER-{TARGET_LAYER} MINI-AV (h_11 -> PLAIN ENGLISH)   device={device}")
    print("=" * 88)

    data = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
    train_acts: torch.Tensor = data["train_acts"]   # [2400, 5, 1024]
    test_acts: torch.Tensor = data["test_acts"]     # [400, 5, 1024]
    train_meta: list[dict] = data["train_meta"]
    test_records: list[dict] = data["test_records"]

    n_fit = len(train_meta) - N_VAL_CIFS
    fit_meta, val_meta = train_meta[:n_fit], train_meta[n_fit:]
    fit_acts, val_acts = train_acts[:n_fit], train_acts[n_fit:]
    pos_means = fit_acts.mean(dim=0)  # [5, 1024]

    fit_texts = [make_caption(m, p, style=0) for m in fit_meta for p in POSITIONS]
    fit_h = fit_acts.reshape(-1, D_MODEL)

    val_texts = [make_caption(m, p, style=0) for m in val_meta for p in POSITIONS]
    val_h = val_acts.reshape(-1, D_MODEL)

    test_texts_gt = [make_caption(r, p, style=0) for r in test_records for p in POSITIONS]
    test_h = test_acts.reshape(-1, D_MODEL)
    test_pos = np.array([pi for _ in range(len(test_records)) for pi in range(len(POSITIONS))], dtype=np.int64)

    gpt_tok = AutoTokenizer.from_pretrained(LM_NAME)
    gpt_tok.pad_token = gpt_tok.eos_token

    fit_ids, fit_mask, fit_lbl = prepare_token_tensors(fit_texts, gpt_tok)
    val_ids, val_mask, val_lbl = prepare_token_tensors(val_texts, gpt_tok)

    print(f"  Fit examples : {len(fit_texts):,} ({n_fit} CIFs x 5 slots, max_tok={fit_ids.shape[1]})")
    print(f"  Val examples : {len(val_texts):,} ({N_VAL_CIFS} CIFs x 5 slots)")
    print(f"  Test examples: {len(test_texts_gt):,} ({len(test_records)} held-out SAE-matched CIFs x 5 slots)")

    av = MiniAVModel(LM_NAME, n_prefix=N_PREFIX_TOKENS, lora_r=LORA_RANK).to(device)
    n_train_params = sum(p.numel() for p in av.parameters() if p.requires_grad)
    print(f"  AV trainable params: {n_train_params / 1e6:.2f}M (8-token MLP adapter + GPT-2 LoRA r={LORA_RANK})")

    adapter_params = list(av.adapter.parameters())
    lora_params = [p for n, p in av.named_parameters() if p.requires_grad and "lora_" in n]
    opt = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": 1.2e-3, "weight_decay": 1e-2},
            {"params": lora_params, "lr": 4e-4, "weight_decay": 1e-2},
        ]
    )
    n_fit_ex = fit_h.shape[0]
    total_steps = EPOCHS * math.ceil(n_fit_ex / BATCH_SIZE)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    print(f"\n[1/4] Training Mini-AV ({EPOCHS} epochs, batch_size={BATCH_SIZE}, pure float32)...")
    best_val_loss = float("inf")
    best_sd = None
    history = []

    for ep in range(1, EPOCHS + 1):
        av.train()
        perm = torch.randperm(n_fit_ex)
        tr_loss = 0.0
        nb = 0
        t_ep = time.time()
        for st in range(0, n_fit_ex, BATCH_SIZE):
            idx = perm[st : st + BATCH_SIZE]
            b_mask = fit_mask[idx]
            cur_len = min(fit_ids.shape[1], ((int(b_mask.sum(dim=1).max().item()) + 15) // 16) * 16)
            loss, _ = av(
                fit_h[idx].to(device),
                fit_ids[idx, :cur_len].to(device),
                b_mask[:, :cur_len].to(device),
                fit_lbl[idx, :cur_len].to(device),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(av.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += loss.item()
            nb += 1
            if ep == 1 and nb in (20, 100, 200):
                print(f"      [ep1 step {nb}/{math.ceil(n_fit_ex/BATCH_SIZE)}] loss={tr_loss/nb:.4f} ({time.time()-t_ep:.1f}s)", flush=True)

        av.eval()
        va_losses = []
        with torch.no_grad():
            for st in range(0, val_h.shape[0], BATCH_SIZE):
                b_mask = val_mask[st : st + BATCH_SIZE]
                cur_len = int(b_mask.sum(dim=1).max().item())
                vl, _ = av(
                    val_h[st : st + BATCH_SIZE].to(device),
                    val_ids[st : st + BATCH_SIZE, :cur_len].to(device),
                    b_mask[:, :cur_len].to(device),
                    val_lbl[st : st + BATCH_SIZE, :cur_len].to(device),
                )
                va_losses.append(vl.item())
        va_loss = float(np.mean(va_losses))
        history.append({"epoch": ep, "train_loss": tr_loss / nb, "val_loss": va_loss})
        print(f"    Epoch {ep:2d}/{EPOCHS}   train_ce={tr_loss/nb:.4f}   val_ce={va_loss:.4f}   ({time.time()-t_ep:.1f}s)", flush=True)
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_sd = av.trainable_state_dict()
        if device == "mps":
            torch.mps.empty_cache()

    av.load_trainable_state_dict({k: v.to(device) for k, v in best_sd.items()})
    av.eval()
    torch.save(
        {
            "lm_name": LM_NAME,
            "n_prefix": N_PREFIX_TOKENS,
            "lora_rank": LORA_RANK,
            "target_layer": TARGET_LAYER,
            "d_model": D_MODEL,
            "trainable_state_dict": best_sd,
            "history": history,
            "best_val_loss": best_val_loss,
        },
        AV_CKPT_FILE,
    )
    print(f"  Saved Mini-AV weights to {AV_CKPT_FILE.name} ({AV_CKPT_FILE.stat().st_size / 1e6:.1f} MB)")

    # ------------------------------------------------------------------
    # 2. Generate English thoughts on 400 unseen crystals + Null Controls
    # ------------------------------------------------------------------
    print("\n[2/4] Verbalizing all 2,000 unseen test Layer-11 activations (+ Random & PosMean controls)...")
    t_g = time.time()
    av_test_texts = av.verbalize_batch(test_h, gpt_tok, device, batch_size=64)

    # Null control 1: Position-Mean vector (crystal-blind!)
    posmean_h = pos_means[torch.from_numpy(test_pos)]
    av_posmean_texts = av.verbalize_batch(posmean_h, gpt_tok, device, batch_size=64)

    # Null control 2: Norm-matched random Gaussian vectors
    g_rng = torch.Generator().manual_seed(SEED + 777)
    rand_h = torch.randn(test_h.shape, generator=g_rng)
    rand_h = F.normalize(rand_h, p=2, dim=-1) * test_h.norm(dim=-1, keepdim=True)
    av_rand_texts = av.verbalize_batch(rand_h, gpt_tok, device, batch_size=64)
    print(f"  Generated 6,000 English explanations in {time.time() - t_g:.1f}s")

    audit_real = audit_av_generations(av_test_texts, test_records, test_pos)
    audit_posmean = audit_av_generations(av_posmean_texts, test_records, test_pos)
    audit_rand = audit_av_generations(av_rand_texts, test_records, test_pos)

    print("\n  Factual Audit on 400 Unseen Crystals (ZERO CIF tokens shown to AV):")
    print(f"    Slot accuracy             : Real = {audit_real['slot_acc']*100:5.1f}%  | PosMean = {audit_posmean['slot_acc']*100:5.1f}%  | Random = {audit_rand['slot_acc']*100:5.1f}%")
    print(f"    Crystal system (post-SG)  : Real = {audit_real['crystal_system_acc_post_sg']*100:5.1f}%  | PosMean = {audit_posmean['crystal_system_acc_post_sg']*100:5.1f}%  | Random = {audit_rand['crystal_system_acc_post_sg']*100:5.1f}%")
    print(f"    Exact space group (post)  : Real = {audit_real['exact_space_group_acc_post_sg']*100:5.1f}%  | PosMean = {audit_posmean['exact_space_group_acc_post_sg']*100:5.1f}%  | Random = {audit_rand['exact_space_group_acc_post_sg']*100:5.1f}%")
    print(f"    b = a symmetry rule (posb): Real = {audit_real['b_eq_a_rule_acc_at_pos_b']*100:5.1f}%  | PosMean = {audit_posmean['b_eq_a_rule_acc_at_pos_b']*100:5.1f}%  | Random = {audit_rand['b_eq_a_rule_acc_at_pos_b']*100:5.1f}%")
    print(f"    gamma = 120 deg F1 / Acc  : Real = {audit_real['gamma_120_at_pos_gamma']['f1']*100:5.1f}% / {audit_real['gamma_120_at_pos_gamma']['acc']*100:5.1f}%  | PosMean Acc = {audit_posmean['gamma_120_at_pos_gamma']['acc']*100:5.1f}%")
    print(f"    beta oblique F1 / Acc     : Real = {audit_real['beta_oblique_at_pos_beta']['f1']*100:5.1f}% / {audit_real['beta_oblique_at_pos_beta']['acc']*100:5.1f}%  | PosMean Acc = {audit_posmean['beta_oblique_at_pos_beta']['acc']*100:5.1f}%")
    la_r = audit_real["lattice_a_at_pos_cell_a"]
    print(f"    Parsed lattice `a` (pos_a): MAE = {la_r['mae_A']:.3f} A, Pearson r = {la_r['pearson_r']:+.3f} (parsed {la_r['n_parsed']}/400)")
    print(f"    Oxide / Halide F1         : Oxide = {audit_real['oxide_chem_family']['f1']*100:5.1f}%  | Halide = {audit_real['halide_chem_family']['f1']*100:5.1f}%")

    # Free AV before loading AR + 200M CrystaLLM
    del av
    if device == "mps":
        torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # 3. Full Anthropic NLA Round-Trip: h_11 -> AV -> English -> AR -> h_hat_11
    # ------------------------------------------------------------------
    print("\n[3/4] Running Full NLA Round-Trip (h_11 -> AV -> English -> AR -> h_hat_11)...")
    ar_ckpt = torch.load(AR_CKPT_FILE, map_location="cpu", weights_only=False)
    ar_tok = AutoTokenizer.from_pretrained(ar_ckpt["encoder_name"])
    ar_model = train_ar.TextARModel(ar_ckpt["encoder_name"], unfreeze_top_k=ar_ckpt["unfreeze_top_k"], d_out=D_MODEL).to(device)
    ar_model.load_state_dict({k: v.to(device) for k, v in ar_ckpt["ar_finetuned_state_dict"].items()})
    ar_model.eval()

    rt_pred_real = train_ar.predict_ar_texts(ar_model, ar_tok, av_test_texts, device)
    rt_pred_rand = train_ar.predict_ar_texts(ar_model, ar_tok, av_rand_texts, device)

    rt_recon_real = train_ar.compute_recon_metrics(test_h, rt_pred_real, test_pos, pos_means)
    rt_recon_rand = train_ar.compute_recon_metrics(test_h, rt_pred_rand, test_pos, pos_means)
    print(
        f"  Round-Trip Recon (AV->AR) : global R^2 = {rt_recon_real['r2_global']*100:.2f}%, "
        f"within-pos R^2 = {rt_recon_real['mean_within_pos_r2']*100:.2f}%, cos = {rt_recon_real['cosine_global']:.3f}"
    )
    print(
        f"  Round-Trip Random Control : global R^2 = {rt_recon_rand['r2_global']*100:.2f}%, "
        f"within-pos R^2 = {rt_recon_rand['mean_within_pos_r2']*100:.2f}%"
    )
    del ar_model
    if device == "mps":
        torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # 4. Live 200M Splice Fidelity of the Full Text-Bottleneck Autoencoder!
    # ------------------------------------------------------------------
    print("\n[4/4] Evaluating Live CrystaLLM-200M Fidelity through Full NLA Text Bottleneck (400 crystals)...")
    cryst_model, _, cryst_dev = load_model("large")
    n_te = len(test_records)
    live_rt = train_ar.evaluate_live_splice_fidelity(
        cryst_model, test_records, rt_pred_real.view(n_te, len(POSITIONS), D_MODEL), pos_means, cryst_dev
    )
    live_rt_rand = train_ar.evaluate_live_splice_fidelity(
        cryst_model, test_records, rt_pred_rand.view(n_te, len(POSITIONS), D_MODEL), pos_means, cryst_dev
    )
    print(
        f"  Full NLA (h11->AV->Text->AR->200M) | NLL: clean={live_rt['clean_nll_all']:.3f}, NLA={live_rt['ar_nll_all']:.3f}, "
        f"PosMean={live_rt['pos_mean_nll_all']:.3f} | Within-Pos LossRec={live_rt['within_pos_loss_recovered_all']*100:5.1f}% | "
        f"Top-1={live_rt['ar_top1_agree_all']*100:5.1f}% (PosMean {live_rt['pos_mean_top1_agree_all']*100:4.1f}%)"
    )
    print(
        f"  Random Vector -> AV -> AR -> 200M  | NLL={live_rt_rand['ar_nll_all']:.3f} | "
        f"Within-Pos LossRec={live_rt_rand['within_pos_loss_recovered_all']*100:5.1f}% | "
        f"Top-1={live_rt_rand['ar_top1_agree_all']*100:5.1f}%"
    )

    # Save sample generations for human inspection
    sample_rows = []
    for ci in range(15):
        rec = test_records[ci]
        for pi, pname in enumerate(POSITIONS):
            idx = ci * len(POSITIONS) + pi
            sample_rows.append(
                {
                    "cid": rec["cid"],
                    "formula": rec["formula"],
                    "position": pname,
                    "ground_truth_text": test_texts_gt[idx],
                    "av_generated_text": av_test_texts[idx],
                }
            )
    OUT_SAMPLES_FILE.write_text(json.dumps(sample_rows, indent=2))

    payload = {
        "lm_name": LM_NAME,
        "n_prefix_tokens": N_PREFIX_TOKENS,
        "lora_rank": LORA_RANK,
        "trainable_params_M": round(n_train_params / 1e6, 3),
        "target_layer": TARGET_LAYER,
        "history": history,
        "best_val_loss": best_val_loss,
        "factual_audit_real": audit_real,
        "factual_audit_posmean_control": audit_posmean,
        "factual_audit_random_control": audit_rand,
        "roundtrip_reconstruction_real": rt_recon_real,
        "roundtrip_reconstruction_random": rt_recon_rand,
        "live_roundtrip_fidelity_real": live_rt,
        "live_roundtrip_fidelity_random": live_rt_rand,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_METRICS_FILE.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Step 5 Mini-AV metrics to {OUT_METRICS_FILE}   (Total: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
