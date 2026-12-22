"""Step 2: Train Text-to-Activation Reconstructor (NLA-AR) on CrystaLLM-200M Layer 11.

Compares 4 models on the exact same leak-free 2,400 train / 400 test crystals (5 decision positions):
  1. AR-Finetuned : all-MiniLM-L6-v2 (top 2 layers unfrozen) + 2-layer residual MLP head -> 1024-d
  2. AR-Frozen    : all-MiniLM-L6-v2 (100% frozen) + same MLP head -> 1024-d
  3. TF-IDF Ridge : Bag-of-words n-gram baseline (no pretrained LM) -> 1024-d
  4. Shuffled AR  : Within-position text-shuffled control (measures zero-signal floor)

Anti-cheating / honesty metrics reported for BOTH in-template captions AND strictly unseen paraphrases:
  - Global R^2 AND strict Within-Position R^2 (variance explained BEYOND the position mean!)
  - Mean cosine similarity (raw & mean-centered within position)
  - Live CrystaLLM-200M Layer-11 splice fidelity: NLL, Within-Position Loss Recovered %, and
    Top-1 token agreement with clean 200M predictions across all 400 held-out test crystals.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from transformers import AutoModel, AutoTokenizer

NLA_DIR = Path(__file__).resolve().parent
DIR_200M = NLA_DIR.parent
if str(DIR_200M) not in sys.path:
    sys.path.insert(0, str(DIR_200M))

from common_200m import SEED, load_model
from exp4_sae_200m_train_eval import D_MODEL, TARGET_LAYER
from nla_captions import POSITIONS, make_caption, make_unseen_paraphrase

CACHE_FILE = NLA_DIR / "cache" / "nla_200m_l11_data.pt"
RESULTS_DIR = NLA_DIR / "results"
AR_CKPT_FILE = RESULTS_DIR / "ar_200m_l11.pt"
METRICS_FILE = RESULTS_DIR / "step2_ar_metrics.json"

ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
N_VAL_CIFS = 240  # 10% of 2,400 train CIFs held out for model selection (never touch 400 test CIFs!)
MAX_TEXT_LEN = 96


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return F.normalize(summed / denom, p=2, dim=-1)


class MLPHead(nn.Module):
    """Compact residual MLP mapping 384-d text embeddings to 1024-d Layer-11 residual vectors."""

    def __init__(self, d_in: int = 384, d_hidden: int = 1024, d_out: int = D_MODEL, dropout: float = 0.05):
        super().__init__()
        self.proj_in = nn.Linear(d_in, d_hidden)
        self.norm1 = nn.LayerNorm(d_hidden)
        self.fc1 = nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.skip = nn.Linear(d_in, d_out)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.proj_in(emb)))
        h = h + self.drop(F.gelu(self.fc1(h)))
        return self.fc2(h) + self.skip(emb)


class TextARModel(nn.Module):
    """End-to-end Activation Reconstructor (MiniLM encoder + residual MLP head)."""

    def __init__(self, encoder_name: str = ENCODER_NAME, unfreeze_top_k: int = 2, d_out: int = D_MODEL):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        d_in = self.encoder.config.hidden_size
        self.head = MLPHead(d_in=d_in, d_hidden=1024, d_out=d_out)

        # Freeze all encoder weights first, then unfreeze top-k transformer layers
        for p in self.encoder.parameters():
            p.requires_grad = False
        if unfreeze_top_k > 0:
            layers = self.encoder.encoder.layer
            for layer in layers[-unfreeze_top_k:]:
                for p in layer.parameters():
                    p.requires_grad = True

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return mean_pool(out.last_hidden_state, attention_mask)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        emb = self.encode_text(input_ids, attention_mask)
        return self.head(emb)


@torch.no_grad()
def predict_ar_texts(
    ar_model: TextARModel,
    hf_tok,
    texts: list[str],
    device: str,
    batch_size: int = 256,
) -> torch.Tensor:
    """Predicts [N, 1024] float32 Layer-11 activations from a list of English descriptions."""
    ar_model.eval()
    preds = []
    for st in range(0, len(texts), batch_size):
        enc = hf_tok(
            texts[st : st + batch_size],
            padding=True,
            truncation=True,
            max_length=MAX_TEXT_LEN,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        preds.append(ar_model(ids, mask).cpu())
    return torch.cat(preds, dim=0)


@torch.no_grad()
def encode_frozen_texts(encoder: AutoModel, hf_tok, texts: list[str], device: str, batch_size: int = 256) -> torch.Tensor:
    encoder.eval()
    embs = []
    for st in range(0, len(texts), batch_size):
        enc = hf_tok(
            texts[st : st + batch_size],
            padding=True,
            truncation=True,
            max_length=MAX_TEXT_LEN,
            return_tensors="pt",
        )
        out = encoder(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
        embs.append(mean_pool(out.last_hidden_state, enc["attention_mask"].to(device)).cpu())
    return torch.cat(embs, dim=0)


def compute_recon_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, pos_ids: np.ndarray, pos_means: torch.Tensor) -> dict:
    """Computes global R^2, strict within-position R^2 (beyond position mean), and cosines."""
    yt = y_true.double()
    yp = y_pred.double()

    mse_global = ((yt - yp) ** 2).mean().item()
    var_global = ((yt - yt.mean(dim=0, keepdim=True)) ** 2).mean().item()
    r2_global = 1.0 - mse_global / max(var_global, 1e-12)
    cos_global = F.cosine_similarity(yt, yp, dim=-1).mean().item()

    per_pos = {}
    within_r2_vals = []
    within_cos_vals = []
    for pi, pname in enumerate(POSITIONS):
        m = pos_ids == pi
        t_p = yt[m]
        p_p = yp[m]
        mu = pos_means[pi].double().unsqueeze(0)

        mse_p = ((t_p - p_p) ** 2).mean().item()
        var_p = ((t_p - t_p.mean(dim=0, keepdim=True)) ** 2).mean().item()
        r2_p = 1.0 - mse_p / max(var_p, 1e-12)
        cos_raw_p = F.cosine_similarity(t_p, p_p, dim=-1).mean().item()
        cos_cent_p = F.cosine_similarity(t_p - mu, p_p - mu, dim=-1).mean().item()

        per_pos[pname] = {
            "mse": mse_p,
            "within_r2": r2_p,
            "cosine_raw": cos_raw_p,
            "cosine_centered": cos_cent_p,
        }
        within_r2_vals.append(r2_p)
        within_cos_vals.append(cos_cent_p)

    return {
        "mse_global": mse_global,
        "r2_global": r2_global,
        "cosine_global": cos_global,
        "mean_within_pos_r2": float(np.mean(within_r2_vals)),
        "mean_within_pos_cos_centered": float(np.mean(within_cos_vals)),
        "per_position": per_pos,
    }


@torch.no_grad()
def evaluate_live_splice_fidelity(
    model,
    test_records: list[dict],
    pred_acts_5pos: torch.Tensor,
    pos_means: torch.Tensor,
    device: str,
) -> dict:
    """Replaces Layer-11 vector at each of the 5 decision slots with AR(z) in live 200M model.

    Computes Clean NLL, AR(z) NLL, Position-Mean-Ablation NLL, Within-Position Loss Recovered %,
    and Top-1 token agreement with Clean 200M across all 400 held-out test crystals.
    """
    n_cifs = len(test_records)
    assert pred_acts_5pos.shape == (n_cifs, len(POSITIONS), D_MODEL)

    pos_clean_nll = [[] for _ in POSITIONS]
    pos_ar_nll = [[] for _ in POSITIONS]
    pos_mean_nll = [[] for _ in POSITIONS]
    pos_ar_top1 = [[] for _ in POSITIONS]
    pos_mean_top1 = [[] for _ in POSITIONS]
    pos_means_dev = pos_means.to(device=device, dtype=torch.float32)

    for ci, rec in enumerate(test_records):
        max_p = max(rec[p] for p in POSITIONS) + 1
        x_ids = torch.tensor([rec["token_ids"][:max_p]], dtype=torch.long, device=device)
        T = x_ids.shape[1]
        pos_idx_t = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)

        # Forward 0..TARGET_LAYER once per crystal
        h11 = model.transformer.wte(x_ids) + model.transformer.wpe(pos_idx_t)
        for l_idx in range(TARGET_LAYER + 1):
            h11 = model.transformer.h[l_idx](h11)

        # Batch 3 variants together: [clean, AR-spliced-at-5-slots, PosMean-spliced-at-5-slots]
        # Wait: replacing slot i might affect downstream slot j > i via causal attention in L12..15!
        # To isolate EACH slot strictly without cascading errors from earlier slots, splice 1 slot per batch item:
        # Batch = [clean] + [5 AR single-slot splices] + [5 PosMean single-slot splices] = 11 rows!
        h_batch = h11.repeat(1 + 2 * len(POSITIONS), 1, 1)
        ar_vecs = pred_acts_5pos[ci].to(device=device, dtype=torch.float32)

        for pi, pname in enumerate(POSITIONS):
            slot = rec[pname]
            h_batch[1 + pi, slot] = ar_vecs[pi]
            h_batch[1 + len(POSITIONS) + pi, slot] = pos_means_dev[pi]

        # Run layers 12..15 + ln_f once in a single batched pass
        h = h_batch
        for l_idx in range(TARGET_LAYER + 1, len(model.transformer.h)):
            h = model.transformer.h[l_idx](h)
        h = model.transformer.ln_f(h)

        for pi, pname in enumerate(POSITIONS):
            slot = rec[pname]
            tgt = int(rec["next_tok_ids"][pname])

            lg_clean = model.lm_head(h[0, slot])
            lg_ar = model.lm_head(h[1 + pi, slot])
            lg_mean = model.lm_head(h[1 + len(POSITIONS) + pi, slot])

            nll_c = -F.log_softmax(lg_clean, dim=-1)[tgt].item()
            nll_a = -F.log_softmax(lg_ar, dim=-1)[tgt].item()
            nll_m = -F.log_softmax(lg_mean, dim=-1)[tgt].item()

            top_c = int(torch.argmax(lg_clean))
            top_a = int(torch.argmax(lg_ar))
            top_m = int(torch.argmax(lg_mean))

            pos_clean_nll[pi].append(nll_c)
            pos_ar_nll[pi].append(nll_a)
            pos_mean_nll[pi].append(nll_m)
            pos_ar_top1[pi].append(1.0 if top_a == top_c else 0.0)
            pos_mean_top1[pi].append(1.0 if top_m == top_c else 0.0)

        if device == "mps" and (ci + 1) % 100 == 0:
            torch.mps.empty_cache()

    per_pos = {}
    all_c, all_a, all_m, all_t1_a, all_t1_m = [], [], [], [], []
    for pi, pname in enumerate(POSITIONS):
        mc = float(np.mean(pos_clean_nll[pi]))
        ma = float(np.mean(pos_ar_nll[pi]))
        mm = float(np.mean(pos_mean_nll[pi]))
        recov = (mm - ma) / max(mm - mc, 1e-8)
        t1a = float(np.mean(pos_ar_top1[pi]))
        t1m = float(np.mean(pos_mean_top1[pi]))
        per_pos[pname] = {
            "clean_nll": mc,
            "ar_nll": ma,
            "pos_mean_nll": mm,
            "within_pos_loss_recovered": recov,
            "ar_top1_agree": t1a,
            "pos_mean_top1_agree": t1m,
        }
        all_c.extend(pos_clean_nll[pi])
        all_a.extend(pos_ar_nll[pi])
        all_m.extend(pos_mean_nll[pi])
        all_t1_a.extend(pos_ar_top1[pi])
        all_t1_m.extend(pos_mean_top1[pi])

    mc_all = float(np.mean(all_c))
    ma_all = float(np.mean(all_a))
    mm_all = float(np.mean(all_m))
    return {
        "n_crystals": n_cifs,
        "clean_nll_all": mc_all,
        "ar_nll_all": ma_all,
        "pos_mean_nll_all": mm_all,
        "within_pos_loss_recovered_all": (mm_all - ma_all) / max(mm_all - mc_all, 1e-8),
        "ar_top1_agree_all": float(np.mean(all_t1_a)),
        "pos_mean_top1_agree_all": float(np.mean(all_t1_m)),
        "per_position": per_pos,
    }


def train_mlp_on_embeddings(
    emb_tr: torch.Tensor,
    y_tr: torch.Tensor,
    emb_va: torch.Tensor,
    y_va: torch.Tensor,
    device: str,
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = SEED,
) -> tuple[MLPHead, float]:
    torch.manual_seed(seed)
    head = MLPHead(d_in=emb_tr.shape[1], d_hidden=1024, d_out=y_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_sd = None
    n = emb_tr.shape[0]

    for _ in range(epochs):
        head.train()
        perm = torch.randperm(n)
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            xb = emb_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            pred = head(xb)
            loss = ((pred - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            va_pred = head(emb_va.to(device))
            va_mse = ((va_pred - y_va.to(device)) ** 2).mean().item()
        if va_mse < best_val:
            best_val = va_mse
            best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    head.eval()
    return head, best_val


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 86)
    print(f"NLA STEP 2: TRAIN 200M LAYER-{TARGET_LAYER} ACTIVATION RECONSTRUCTOR (AR)   device={device}")
    print("=" * 86)

    data = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
    train_acts: torch.Tensor = data["train_acts"]   # [2400, 5, 1024]
    test_acts: torch.Tensor = data["test_acts"]     # [400, 5, 1024]
    train_meta: list[dict] = data["train_meta"]
    test_records: list[dict] = data["test_records"]

    n_train_total = len(train_meta)
    n_fit = n_train_total - N_VAL_CIFS
    fit_meta, val_meta = train_meta[:n_fit], train_meta[n_fit:]
    fit_acts, val_acts = train_acts[:n_fit], train_acts[n_fit:]

    # Position means computed STRICTLY on fit split
    pos_means = fit_acts.mean(dim=0)  # [5, 1024]

    # Build multi-style training pairs (5 styles per crystal x 5 positions)
    rng = random.Random(SEED)
    fit_texts, fit_y_list, fit_pos_list = [], [], []
    for ci, meta in enumerate(fit_meta):
        for pi, pname in enumerate(POSITIONS):
            y_vec = fit_acts[ci, pi]
            for st in range(5):
                fit_texts.append(make_caption(meta, pname, style=st, rng=rng))
                fit_y_list.append(y_vec)
                fit_pos_list.append(pi)
    fit_y = torch.stack(fit_y_list, dim=0)
    fit_pos = np.array(fit_pos_list, dtype=np.int64)

    # Val pairs (style 0)
    val_texts, val_y_list, val_pos_list = [], [], []
    for ci, meta in enumerate(val_meta):
        for pi, pname in enumerate(POSITIONS):
            val_texts.append(make_caption(meta, pname, style=0))
            val_y_list.append(val_acts[ci, pi])
            val_pos_list.append(pi)
    val_y = torch.stack(val_y_list, dim=0)

    # Test pairs: BOTH in-template (style 0) AND strictly unseen paraphrase!
    test_texts_in, test_texts_para, test_y_list, test_pos_list = [], [], [], []
    for ci, rec in enumerate(test_records):
        for pi, pname in enumerate(POSITIONS):
            test_texts_in.append(make_caption(rec, pname, style=0))
            test_texts_para.append(make_unseen_paraphrase(rec, pname))
            test_y_list.append(test_acts[ci, pi])
            test_pos_list.append(pi)
    test_y = torch.stack(test_y_list, dim=0)
    test_pos = np.array(test_pos_list, dtype=np.int64)

    print(f"  Fit pairs : {len(fit_texts):,} ({n_fit} CIFs x 5 pos x 5 caption styles)")
    print(f"  Val pairs : {len(val_texts):,} ({N_VAL_CIFS} CIFs x 5 pos)")
    print(f"  Test pairs: {len(test_texts_in):,} ({len(test_records)} held-out CIFs x 5 pos) [in-template + unseen paraphrase]")

    hf_tok = AutoTokenizer.from_pretrained(ENCODER_NAME)

    # ------------------------------------------------------------------
    # 1. Baseline: TF-IDF + Ridge (No Pretrained LM)
    # ------------------------------------------------------------------
    print("\n[1/4] Training Baseline: TF-IDF + Ridge (no pretrained LM)...")
    t_s = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, lowercase=True)
    X_tr_tf = vec.fit_transform(fit_texts)
    X_te_in_tf = vec.transform(test_texts_in)
    X_te_pa_tf = vec.transform(test_texts_para)
    ridge = Ridge(alpha=10.0, random_state=SEED)
    ridge.fit(X_tr_tf, fit_y.numpy())
    pred_tfidf_in = torch.from_numpy(ridge.predict(X_te_in_tf)).float()
    pred_tfidf_pa = torch.from_numpy(ridge.predict(X_te_pa_tf)).float()
    m_tfidf_in = compute_recon_metrics(test_y, pred_tfidf_in, test_pos, pos_means)
    m_tfidf_pa = compute_recon_metrics(test_y, pred_tfidf_pa, test_pos, pos_means)
    print(
        f"  TF-IDF Ridge ({time.time()-t_s:.1f}s) | "
        f"In-template: global R^2={m_tfidf_in['r2_global']*100:.2f}%, within-pos R^2={m_tfidf_in['mean_within_pos_r2']*100:.2f}% | "
        f"Unseen para: global R^2={m_tfidf_pa['r2_global']*100:.2f}%, within-pos R^2={m_tfidf_pa['mean_within_pos_r2']*100:.2f}%"
    )

    # ------------------------------------------------------------------
    # 2. Frozen MiniLM + MLP Head  AND  Within-Position Shuffled Control
    # ------------------------------------------------------------------
    print("\n[2/4] Encoding with frozen all-MiniLM-L6-v2 & training AR-Frozen + Shuffled Control...")
    t_s = time.time()
    frozen_enc = AutoModel.from_pretrained(ENCODER_NAME).to(device).eval()
    emb_fit = encode_frozen_texts(frozen_enc, hf_tok, fit_texts, device)
    emb_val = encode_frozen_texts(frozen_enc, hf_tok, val_texts, device)
    emb_te_in = encode_frozen_texts(frozen_enc, hf_tok, test_texts_in, device)
    emb_te_pa = encode_frozen_texts(frozen_enc, hf_tok, test_texts_para, device)

    head_frozen, va_mse_frozen = train_mlp_on_embeddings(emb_fit, fit_y, emb_val, val_y, device, epochs=35)
    with torch.no_grad():
        pred_froz_in = head_frozen(emb_te_in.to(device)).cpu()
        pred_froz_pa = head_frozen(emb_te_pa.to(device)).cpu()
    m_froz_in = compute_recon_metrics(test_y, pred_froz_in, test_pos, pos_means)
    m_froz_pa = compute_recon_metrics(test_y, pred_froz_pa, test_pos, pos_means)
    print(
        f"  AR-Frozen    ({time.time()-t_s:.1f}s) | "
        f"In-template: global R^2={m_froz_in['r2_global']*100:.2f}%, within-pos R^2={m_froz_in['mean_within_pos_r2']*100:.2f}% | "
        f"Unseen para: global R^2={m_froz_pa['r2_global']*100:.2f}%, within-pos R^2={m_froz_pa['mean_within_pos_r2']*100:.2f}%"
    )

    # Within-position shuffled control: permute targets ONLY inside each position
    y_shuf = fit_y.clone()
    shuf_gen = np.random.default_rng(SEED + 99)
    for pi in range(len(POSITIONS)):
        idx_p = np.where(fit_pos == pi)[0]
        perm_p = shuf_gen.permutation(idx_p)
        y_shuf[idx_p] = fit_y[perm_p]
    head_shuf, _ = train_mlp_on_embeddings(emb_fit, y_shuf, emb_val, val_y, device, epochs=20, seed=SEED + 99)
    with torch.no_grad():
        pred_shuf_in = head_shuf(emb_te_in.to(device)).cpu()
        pred_shuf_pa = head_shuf(emb_te_pa.to(device)).cpu()
    m_shuf_in = compute_recon_metrics(test_y, pred_shuf_in, test_pos, pos_means)
    m_shuf_pa = compute_recon_metrics(test_y, pred_shuf_pa, test_pos, pos_means)
    print(
        f"  Shuffled AR          | "
        f"In-template: global R^2={m_shuf_in['r2_global']*100:.2f}%, within-pos R^2={m_shuf_in['mean_within_pos_r2']*100:.2f}% | "
        f"Unseen para: global R^2={m_shuf_pa['r2_global']*100:.2f}%, within-pos R^2={m_shuf_pa['mean_within_pos_r2']*100:.2f}%"
    )
    del frozen_enc
    if device == "mps":
        torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # 3. Main Model: AR-Finetuned (MiniLM top-2 layers unfrozen + MLP Head)
    # ------------------------------------------------------------------
    print("\n[3/4] Training AR-Finetuned (MiniLM top-2 layers unfrozen + residual MLP head)...")
    t_s = time.time()
    ar_model = TextARModel(ENCODER_NAME, unfreeze_top_k=2, d_out=D_MODEL).to(device)
    # Warm-start MLP head from trained frozen head for faster, smoother convergence
    ar_model.head.load_state_dict({k: v.to(device) for k, v in head_frozen.state_dict().items()})

    # Pre-tokenize all fit & val strings once
    enc_fit = hf_tok(fit_texts, padding=True, truncation=True, max_length=MAX_TEXT_LEN, return_tensors="pt")
    fit_ids_all = enc_fit["input_ids"]
    fit_mask_all = enc_fit["attention_mask"]

    enc_val = hf_tok(val_texts, padding=True, truncation=True, max_length=MAX_TEXT_LEN, return_tensors="pt")
    val_ids_all = enc_val["input_ids"]
    val_mask_all = enc_val["attention_mask"]

    enc_params = [p for p in ar_model.encoder.parameters() if p.requires_grad]
    head_params = list(ar_model.head.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 6e-5, "weight_decay": 1e-2},
            {"params": head_params, "lr": 4e-4, "weight_decay": 1e-2},
        ]
    )
    epochs_ft = 10
    bs_ft = 256
    n_fit_pairs = fit_ids_all.shape[0]
    total_steps = epochs_ft * math.ceil(n_fit_pairs / bs_ft)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    best_va_mse = float("inf")
    best_ar_sd = None
    ft_history = []

    for ep in range(1, epochs_ft + 1):
        ar_model.train()
        perm = torch.randperm(n_fit_pairs)
        tr_loss = 0.0
        nb = 0
        for st in range(0, n_fit_pairs, bs_ft):
            idx = perm[st : st + bs_ft]
            ids_b = fit_ids_all[idx].to(device)
            msk_b = fit_mask_all[idx].to(device)
            yb = fit_y[idx].to(device)
            pred = ar_model(ids_b, msk_b)
            loss = ((pred - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ar_model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += loss.item()
            nb += 1

        ar_model.eval()
        va_preds = []
        with torch.no_grad():
            for st in range(0, val_ids_all.shape[0], 256):
                vp = ar_model(val_ids_all[st : st + 256].to(device), val_mask_all[st : st + 256].to(device))
                va_preds.append(vp.cpu())
        va_pred_all = torch.cat(va_preds, dim=0)
        va_mse = ((va_pred_all - val_y) ** 2).mean().item()
        ft_history.append({"epoch": ep, "train_mse": tr_loss / nb, "val_mse": va_mse})
        print(f"    Epoch {ep:2d}/{epochs_ft}   train_mse={tr_loss/nb:.4f}   val_mse={va_mse:.4f}")
        if va_mse < best_va_mse:
            best_va_mse = va_mse
            best_ar_sd = {k: v.detach().cpu().clone() for k, v in ar_model.state_dict().items()}

    ar_model.load_state_dict({k: v.to(device) for k, v in best_ar_sd.items()})
    ar_model.eval()

    pred_ft_in = predict_ar_texts(ar_model, hf_tok, test_texts_in, device)
    pred_ft_pa = predict_ar_texts(ar_model, hf_tok, test_texts_para, device)
    m_ft_in = compute_recon_metrics(test_y, pred_ft_in, test_pos, pos_means)
    m_ft_pa = compute_recon_metrics(test_y, pred_ft_pa, test_pos, pos_means)
    print(
        f"  AR-Finetuned ({time.time()-t_s:.1f}s) | "
        f"In-template: global R^2={m_ft_in['r2_global']*100:.2f}%, within-pos R^2={m_ft_in['mean_within_pos_r2']*100:.2f}% | "
        f"Unseen para: global R^2={m_ft_pa['r2_global']*100:.2f}%, within-pos R^2={m_ft_pa['mean_within_pos_r2']*100:.2f}%"
    )

    # Save checkpoints (both AR-Finetuned and AR-Frozen head + pos_means)
    torch.save(
        {
            "encoder_name": ENCODER_NAME,
            "unfreeze_top_k": 2,
            "d_model": D_MODEL,
            "target_layer": TARGET_LAYER,
            "positions": POSITIONS,
            "pos_means": pos_means.cpu(),
            "ar_finetuned_state_dict": best_ar_sd,
            "ar_frozen_head_state_dict": {k: v.detach().cpu() for k, v in head_frozen.state_dict().items()},
            "ar_shuffled_head_state_dict": {k: v.detach().cpu() for k, v in head_shuf.state_dict().items()},
            "ft_history": ft_history,
        },
        AR_CKPT_FILE,
    )
    print(f"  Saved AR checkpoints to {AR_CKPT_FILE.name}")

    # Free AR GPU memory before loading 200M CrystaLLM for live splice evaluation
    del ar_model, head_frozen, head_shuf
    if device == "mps":
        torch.mps.empty_cache()

    # ------------------------------------------------------------------
    # 4. Live CrystaLLM-200M Layer-11 Splice Fidelity (All 400 Test CIFs)
    # ------------------------------------------------------------------
    print("\n[4/4] Evaluating Live CrystaLLM-200M Layer-11 Splice Fidelity (400 held-out crystals)...")
    cryst_model, _, cryst_dev = load_model("large")
    n_te = len(test_records)
    n_p = len(POSITIONS)

    live_ft_in = evaluate_live_splice_fidelity(cryst_model, test_records, pred_ft_in.view(n_te, n_p, D_MODEL), pos_means, cryst_dev)
    live_ft_pa = evaluate_live_splice_fidelity(cryst_model, test_records, pred_ft_pa.view(n_te, n_p, D_MODEL), pos_means, cryst_dev)
    live_fr_in = evaluate_live_splice_fidelity(cryst_model, test_records, pred_froz_in.view(n_te, n_p, D_MODEL), pos_means, cryst_dev)
    live_fr_pa = evaluate_live_splice_fidelity(cryst_model, test_records, pred_froz_pa.view(n_te, n_p, D_MODEL), pos_means, cryst_dev)
    live_tf_in = evaluate_live_splice_fidelity(cryst_model, test_records, pred_tfidf_in.view(n_te, n_p, D_MODEL), pos_means, cryst_dev)
    live_tf_pa = evaluate_live_splice_fidelity(cryst_model, test_records, pred_tfidf_pa.view(n_te, n_p, D_MODEL), pos_means, cryst_dev)
    live_sh_in = evaluate_live_splice_fidelity(cryst_model, test_records, pred_shuf_in.view(n_te, n_p, D_MODEL), pos_means, cryst_dev)

    print("\n  Live Layer-11 Splice Summary (400 unseen crystals x 5 decision slots):")
    for lbl, lv in [
        ("AR-Finetuned (in-template) ", live_ft_in),
        ("AR-Finetuned (unseen para) ", live_ft_pa),
        ("AR-Frozen    (in-template) ", live_fr_in),
        ("AR-Frozen    (unseen para) ", live_fr_pa),
        ("TF-IDF Ridge (in-template) ", live_tf_in),
        ("TF-IDF Ridge (unseen para) ", live_tf_pa),
        ("Shuffled AR  (control)     ", live_sh_in),
    ]:
        print(
            f"    {lbl} | NLL: clean={lv['clean_nll_all']:.3f}, AR={lv['ar_nll_all']:.3f}, "
            f"PosMean={lv['pos_mean_nll_all']:.3f} | "
            f"Within-Pos LossRec={lv['within_pos_loss_recovered_all']*100:5.1f}% | "
            f"Top-1={lv['ar_top1_agree_all']*100:5.1f}% (PosMean {lv['pos_mean_top1_agree_all']*100:4.1f}%)"
        )

    out = {
        "encoder_name": ENCODER_NAME,
        "target_layer": TARGET_LAYER,
        "n_fit_cifs": n_fit,
        "n_val_cifs": N_VAL_CIFS,
        "n_test_cifs": n_te,
        "ft_history": ft_history,
        "reconstruction": {
            "ar_finetuned_in_template": m_ft_in,
            "ar_finetuned_unseen_paraphrase": m_ft_pa,
            "ar_frozen_in_template": m_froz_in,
            "ar_frozen_unseen_paraphrase": m_froz_pa,
            "tfidf_ridge_in_template": m_tfidf_in,
            "tfidf_ridge_unseen_paraphrase": m_tfidf_pa,
            "shuffled_ar_in_template": m_shuf_in,
            "shuffled_ar_unseen_paraphrase": m_shuf_pa,
        },
        "live_splice_fidelity": {
            "ar_finetuned_in_template": live_ft_in,
            "ar_finetuned_unseen_paraphrase": live_ft_pa,
            "ar_frozen_in_template": live_fr_in,
            "ar_frozen_unseen_paraphrase": live_fr_pa,
            "tfidf_ridge_in_template": live_tf_in,
            "tfidf_ridge_unseen_paraphrase": live_tf_pa,
            "shuffled_ar_in_template": live_sh_in,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    METRICS_FILE.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Step 2 AR metrics to {METRICS_FILE}   (Total: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
