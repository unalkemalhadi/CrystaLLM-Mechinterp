"""Step 2: Train a simple TopK Sparse Autoencoder (SAE) on Layer 5 activations
and test how faithfully it preserves live CrystaLLM predictions.

Architecture (TopK SAE, Gao et al. 2024):
  Input : x in R^512 (Layer 5 residual stream)
  Encode: f = TopK(ReLU(W_enc (x - b_dec) + b_enc), k=16)   in R^2048
  Decode: x_hat = W_dec f + b_dec                            in R^512
  Loss  : MSE(x_hat, x)  (+ standard lightweight AuxK dead-feature term)

Evaluated strictly on the 600 held-out test crystals (never seen in SAE training):
  1. Reconstruction R^2 (explained variance) & cosine similarity
  2. Sparsity (L0 <= 16 / 2048 = 0.78% active) & alive feature fraction
  3. Live model CE Loss Recovered (%) when Layer 5 output is replaced with SAE(x)
"""
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAE_DIR = os.path.dirname(os.path.abspath(__file__))
CRYSTALLM_ROOT = os.path.abspath(os.path.join(SAE_DIR, "..", ".."))
if CRYSTALLM_ROOT not in sys.path:
    sys.path.insert(0, CRYSTALLM_ROOT)

from crystallm import GPT, GPTConfig

CACHE_DIR = os.path.join(SAE_DIR, "cache")
RESULTS_DIR = os.path.join(SAE_DIR, "results")
CKPT_PATH = os.path.join(CRYSTALLM_ROOT, "crystallm_v1_small", "ckpt.pt")

# Simple, clean SAE hyperparameters
D_MODEL = 512
N_FEATURES = 2048   # 4x expansion of d_model=512
TOP_K = 16          # exactly 16 active features per token (99.22% sparse)
EPOCHS = 15
BATCH_SIZE = 2048
LR = 5e-4
DEAD_STEPS_THRESH = 150
AUXK_COEF = 1.0 / 32.0
AUXK_K = 128
SEED = 42
N_LIVE_EVAL_CIFS = 200


class TopKSAE(nn.Module):
    """Minimal, self-contained TopK Sparse Autoencoder."""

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
        x_c = x - self.b_dec
        pre = F.relu(F.linear(x_c, self.W_enc, self.b_enc))
        top_vals, top_idx = torch.topk(pre, self.k, dim=-1)
        f = torch.zeros_like(pre)
        f.scatter_(-1, top_idx, top_vals)
        return f, pre, top_idx

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return F.linear(f, self.W_dec, self.b_dec)

    def forward(self, x: torch.Tensor):
        f, pre, top_idx = self.encode(x)
        x_hat = self.decode(f)
        return x_hat, f, pre, top_idx


@torch.no_grad()
def evaluate_reconstruction(sae: TopKSAE, x_test_f16: torch.Tensor, device: str, batch_size: int = 4096) -> Dict:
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
        l0_sum += (f > 0).float().sum(dim=-1).sum().item()
        fire_counts += (f > 0).sum(dim=0).cpu()

        xb_cpu = xb.cpu().double()
        sum_x += xb_cpu.sum(dim=0)
        sum_x2 += (xb_cpu * xb_cpu).sum(dim=0)

    mse = sum_sq_err / (n * sae.d_in)
    mean_x = sum_x / n
    total_var = (sum_x2.sum() - n * (mean_x * mean_x).sum()).item()
    r2 = 1.0 - (sum_sq_err / total_var)
    alive = int((fire_counts > 0).sum().item())
    dead = sae.n_features - alive
    return {
        "n_tokens": n,
        "mse": mse,
        "r2_explained_var": r2,
        "mean_cosine_sim": cos_sum / n,
        "mean_l0": l0_sum / n,
        "alive_features": alive,
        "dead_features": dead,
        "alive_fraction": alive / sae.n_features,
    }


def load_crystallm_small(device: str) -> GPT:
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
    return model


@torch.no_grad()
def evaluate_live_model_fidelity(
    model: GPT,
    sae: TopKSAE,
    crystals: List[Dict],
    target_layer: int,
    mean_vec: torch.Tensor,
    device: str,
) -> Dict:
    """Splice SAE into Layer 5 of live CrystaLLM and measure CE Loss Recovered (%)."""
    sae.eval()
    mean_vec_dev = mean_vec.to(device=device, dtype=torch.float32).view(1, 1, -1)

    def run_pass(mode: str):
        tot_loss_all = 0.0
        tot_tok_all = 0
        tot_acc_all = 0
        tot_loss_st = 0.0
        tot_tok_st = 0
        tot_acc_st = 0
        preds_all = []
        preds_st = []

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
                        h_flat = h.view(-1, h.shape[-1])
                        h_hat, _, _, _ = sae(h_flat)
                        h = h_hat.view_as(h)
                    elif mode == "mean":
                        h = mean_vec_dev.expand_as(h)
                    elif mode == "zero":
                        h = torch.zeros_like(h)

            h = model.transformer.ln_f(h)
            logits = model.lm_head(h)[0]  # (T, V)
            losses = F.cross_entropy(logits, tgts, reduction="none")
            top1 = logits.argmax(dim=-1)

            tot_loss_all += losses.sum().item()
            tot_tok_all += T
            tot_acc_all += (top1 == tgts).sum().item()
            preds_all.append(top1.cpu())

            sg_start = rec["pos_sg"]
            tot_loss_st += losses[sg_start:].sum().item()
            tot_tok_st += (T - sg_start)
            tot_acc_st += (top1[sg_start:] == tgts[sg_start:]).sum().item()
            preds_st.append(top1[sg_start:].cpu())

        return {
            "nll_all": tot_loss_all / tot_tok_all,
            "ppl_all": math.exp(tot_loss_all / tot_tok_all),
            "acc_all": tot_acc_all / tot_tok_all,
            "nll_struct": tot_loss_st / tot_tok_st,
            "ppl_struct": math.exp(tot_loss_st / tot_tok_st),
            "acc_struct": tot_acc_st / tot_tok_st,
            "preds_all": torch.cat(preds_all),
            "preds_struct": torch.cat(preds_st),
        }

    print(f"\nRunning live Layer {target_layer} splice fidelity check on {len(crystals)} held-out crystals...")
    t0 = time.time()
    r_clean = run_pass("clean")
    r_sae = run_pass("sae")
    r_mean = run_pass("mean")
    r_zero = run_pass("zero")

    agree_all = (r_clean["preds_all"] == r_sae["preds_all"]).float().mean().item()
    agree_st = (r_clean["preds_struct"] == r_sae["preds_struct"]).float().mean().item()

    def loss_rec(l_clean, l_sae, l_base):
        return 1.0 - (l_sae - l_clean) / max(l_base - l_clean, 1e-12)

    out = {
        "n_crystals": len(crystals),
        "elapsed_sec": round(time.time() - t0, 1),
        "clean": {k: v for k, v in r_clean.items() if not k.startswith("preds_")},
        "sae": {k: v for k, v in r_sae.items() if not k.startswith("preds_")},
        "mean_ablation": {k: v for k, v in r_mean.items() if not k.startswith("preds_")},
        "zero_ablation": {k: v for k, v in r_zero.items() if not k.startswith("preds_")},
        "loss_recovered_vs_mean_all": loss_rec(r_clean["nll_all"], r_sae["nll_all"], r_mean["nll_all"]),
        "loss_recovered_vs_zero_all": loss_rec(r_clean["nll_all"], r_sae["nll_all"], r_zero["nll_all"]),
        "loss_recovered_vs_mean_struct": loss_rec(r_clean["nll_struct"], r_sae["nll_struct"], r_mean["nll_struct"]),
        "loss_recovered_vs_zero_struct": loss_rec(r_clean["nll_struct"], r_sae["nll_struct"], r_zero["nll_struct"]),
        "top1_agreement_all": agree_all,
        "top1_agreement_struct": agree_st,
    }
    return out


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_acts = torch.load(os.path.join(CACHE_DIR, "train_acts_l5.pt"), weights_only=True)
    test_acts = torch.load(os.path.join(CACHE_DIR, "test_acts_l5.pt"), weights_only=True)
    with open(os.path.join(CACHE_DIR, "test_meta.json")) as f:
        meta = json.load(f)

    n_train = train_acts.shape[0]
    print(f"Loaded train_acts={tuple(train_acts.shape)}, test_acts={tuple(test_acts.shape)} on {device}")

    # Compute exact dataset mean in float32 chunks
    mean_vec = torch.zeros(D_MODEL, dtype=torch.float64)
    for start in range(0, n_train, 65536):
        mean_vec += train_acts[start : start + 65536].double().sum(dim=0)
    mean_vec = (mean_vec / n_train).float()

    sae = TopKSAE(d_in=D_MODEL, n_features=N_FEATURES, k=TOP_K).to(device)
    sae.init_bias_from_mean_(mean_vec)

    optimizer = torch.optim.Adam(sae.parameters(), lr=LR)
    steps_per_epoch = n_train // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = 200

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    steps_since_fired = torch.zeros(N_FEATURES, dtype=torch.long, device=device)

    history = []
    global_step = 0
    t0 = time.time()

    print(f"\nTraining TopK SAE: d={D_MODEL} -> M={N_FEATURES} (4x), k={TOP_K} ({TOP_K/N_FEATURES*100:.2f}% active), {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        sae.train()
        perm = torch.randperm(n_train)
        ep_mse_sum = 0.0
        ep_aux_sum = 0.0
        n_batches = 0

        for start in range(0, n_train - BATCH_SIZE + 1, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            xb = train_acts[idx].to(device=device, dtype=torch.float32)

            x_hat, f, pre, _ = sae(xb)
            err = xb - x_hat
            mse_loss = (err * err).mean()

            # Track feature firing for dead-feature prevention (AuxK)
            with torch.no_grad():
                fired = (f > 0).any(dim=0)
                steps_since_fired = torch.where(fired, torch.zeros_like(steps_since_fired), steps_since_fired + 1)

            dead_mask = steps_since_fired > DEAD_STEPS_THRESH
            n_dead = int(dead_mask.sum().item())
            if n_dead > 0:
                k_aux = min(AUXK_K, n_dead)
                dead_pre = pre * dead_mask.float()
                aux_vals, aux_idx = torch.topk(dead_pre, k_aux, dim=-1)
                f_aux = torch.zeros_like(pre)
                f_aux.scatter_(-1, aux_idx, aux_vals)
                e_hat = F.linear(f_aux, sae.W_dec)  # reconstruct residual error without b_dec
                aux_loss = ((err.detach() - e_hat) ** 2).mean()
            else:
                aux_loss = torch.zeros((), device=device)

            loss = mse_loss + AUXK_COEF * aux_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            sae.remove_parallel_grad_()
            optimizer.step()
            sae.normalize_decoder_()
            scheduler.step()

            ep_mse_sum += mse_loss.item()
            ep_aux_sum += aux_loss.item()
            n_batches += 1
            global_step += 1

        test_eval = evaluate_reconstruction(sae, test_acts, device)
        row = {
            "epoch": epoch,
            "train_mse": ep_mse_sum / n_batches,
            "train_aux_mse": ep_aux_sum / n_batches,
            "test_mse": test_eval["mse"],
            "test_r2": test_eval["r2_explained_var"],
            "test_cos": test_eval["mean_cosine_sim"],
            "test_l0": test_eval["mean_l0"],
            "alive_features": test_eval["alive_features"],
            "dead_features": test_eval["dead_features"],
            "elapsed_sec": round(time.time() - t0, 1),
        }
        history.append(row)
        print(
            f"  Epoch {epoch:2d}/{EPOCHS} | train_mse={row['train_mse']:.5f} | "
            f"test_R2={row['test_r2']*100:.2f}% | cos={row['test_cos']:.4f} | "
            f"L0={row['test_l0']:.1f} | alive={row['alive_features']}/{N_FEATURES} | {row['elapsed_sec']}s"
        )

    final_recon = evaluate_reconstruction(sae, test_acts, device)

    # Save trained SAE checkpoint
    ckpt_out = os.path.join(RESULTS_DIR, "sae_l5_top16.pt")
    torch.save(
        {
            "config": {
                "d_in": D_MODEL,
                "n_features": N_FEATURES,
                "k": TOP_K,
                "target_layer": meta["target_layer"],
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
            },
            "state_dict": {k: v.cpu() for k, v in sae.state_dict().items()},
            "train_mean": mean_vec.cpu(),
        },
        ckpt_out,
    )
    print(f"\nSaved SAE checkpoint to {ckpt_out}")

    # Live model fidelity test on 200 held-out crystals
    model = load_crystallm_small(device)
    live_eval = evaluate_live_model_fidelity(
        model, sae, meta["crystals"][:N_LIVE_EVAL_CIFS], meta["target_layer"], mean_vec, device
    )

    print("\n=== LIVE MODEL FIDELITY (200 Held-Out Crystals, Layer 5 Spliced) ===")
    print(f"  Clean NLL (all / struct) : {live_eval['clean']['nll_all']:.4f} / {live_eval['clean']['nll_struct']:.4f} (Acc: {live_eval['clean']['acc_all']*100:.2f}% / {live_eval['clean']['acc_struct']*100:.2f}%)")
    print(f"  SAE   NLL (all / struct) : {live_eval['sae']['nll_all']:.4f} / {live_eval['sae']['nll_struct']:.4f} (Acc: {live_eval['sae']['acc_all']*100:.2f}% / {live_eval['sae']['acc_struct']*100:.2f}%)")
    print(f"  Mean  NLL (all / struct) : {live_eval['mean_ablation']['nll_all']:.4f} / {live_eval['mean_ablation']['nll_struct']:.4f}")
    print(f"  Zero  NLL (all / struct) : {live_eval['zero_ablation']['nll_all']:.4f} / {live_eval['zero_ablation']['nll_struct']:.4f}")
    print(f"  Loss Recovered vs Mean   : {live_eval['loss_recovered_vs_mean_all']*100:.2f}% (all) | {live_eval['loss_recovered_vs_mean_struct']*100:.2f}% (struct)")
    print(f"  Loss Recovered vs Zero   : {live_eval['loss_recovered_vs_zero_all']*100:.2f}% (all) | {live_eval['loss_recovered_vs_zero_struct']*100:.2f}% (struct)")
    print(f"  Top-1 Token Agreement    : {live_eval['top1_agreement_all']*100:.2f}% (all) | {live_eval['top1_agreement_struct']*100:.2f}% (struct)")

    metrics_path = os.path.join(RESULTS_DIR, "train_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "config": {
                    "d_in": D_MODEL,
                    "n_features": N_FEATURES,
                    "k": TOP_K,
                    "target_layer": meta["target_layer"],
                    "epochs": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "lr": LR,
                    "n_train_cifs": meta["n_train_cifs"],
                    "n_test_cifs": meta["n_test_cifs"],
                    "n_train_tokens": meta["n_train_tokens"],
                    "n_test_tokens": meta["n_test_tokens"],
                },
                "history": history,
                "final_reconstruction": final_recon,
                "live_model_fidelity": live_eval,
            },
            f,
            indent=2,
        )
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
