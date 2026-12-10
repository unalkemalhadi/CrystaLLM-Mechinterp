"""Hızlı ve Tam Doğru KV-Önbellekli SDCA-Path Motoru (Exact KV-Cached Suffix SDCA-Path).
Müdahale yalnızca son token pozisyonuna (-1) uygulandığından, sonraki tüm katmanlarda
0..T-2 pozisyonlarının K ve V tensörleri değişmez (invariant). Bu sayede her (l, h, g)
müdahalesi yalnızca T_q=1 uzunluğunda (tek token) son ek (suffix) hesaplamasıyla yürütülür.
"""
import numpy as np
import torch
import torch.nn.functional as F
from crystallm._model import gelu
from sdca_motor import ALANLAR


@torch.no_grad()
def hizli_batched_sdca_path(model, tok, cfg, device, ids, maskeler, pos_ids, neg_ids,
                            gruplar=None, collect_last_mlp=True, compute_mean_ablation=False):
    """
    25M (8 katman, 8 head) ve 200M (16 katman, 16 head) modellerinde tam SDCA + son-MLP
    nöron yolu atfını (SDCA-Path) birebir doğrulukla hesaplar.
    """
    B, T = ids.shape
    L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
    HS = C // H
    blocks = model.transformer.h
    last_l = L - 1
    idx_b = torch.arange(B)
    pos_cpu = torch.as_tensor(pos_ids, dtype=torch.long)
    neg_cpu = torch.as_tensor(neg_ids, dtype=torch.long)

    W_U = model.lm_head.weight.detach().cpu()  # [V, C]
    yon = W_U[pos_cpu] - W_U[neg_cpu]          # [B, C]
    ln_w = model.transformer.ln_f.weight.detach().cpu()  # [C]
    W_proj_last = blocks[last_l].mlp.c_proj.weight.detach().cpu()  # [C, 4*C]
    col_centered = W_proj_last - W_proj_last.mean(dim=0, keepdim=True)
    mlp_dim = W_proj_last.shape[1]

    # 1. Tek Baseline Forward Pass ile tüm önbellekleri topla
    x_in = {}          # [L][B, 1, C] on device
    k_prefix = {}      # [L][B, H, T-1, HS] on device
    v_prefix = {}      # [L][B, H, T-1, HS] on device
    att_last = {}      # [L][B, H, T] on CPU
    v_all = {}         # [L][B, H, T, HS] on CPU
    z_full_cpu = {}    # [L][B, H, HS] on CPU
    z_full_dev = {}    # [L][B, H, HS] on device
    head_out_cache = {}
    resid_final_cache = {}
    last_mlp_act_cache = {}
    hooks = []

    def make_block_pre(l):
        def f(mod, inp):
            x_in[l] = inp[0][:, -1:, :].detach().clone()  # [B, 1, C] on device
        return f

    def make_attn_pre(l):
        def f(mod, inp):
            x = inp[0]
            q, k, v = mod.c_attn(x).split(C, dim=2)
            q = q.view(B, T, H, HS).transpose(1, 2)
            k = k.view(B, T, H, HS).transpose(1, 2)
            v = v.view(B, T, H, HS).transpose(1, 2)
            k_prefix[l] = k[:, :, :-1, :].detach().clone()
            v_prefix[l] = v[:, :, :-1, :].detach().clone()
            att = (q @ k.transpose(-2, -1)) / (HS ** 0.5)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            att = F.softmax(att.masked_fill(mask, float("-inf")), dim=-1)
            att_last[l] = att[:, :, -1, :].detach().cpu()
            v_all[l] = v.detach().cpu()
        return f

    def make_cproj_pre(l):
        def f(mod, inp):
            z_d = inp[0][:, -1, :].detach().view(B, H, HS).clone()
            z_full_dev[l] = z_d
            z_c = z_d.cpu()
            z_full_cpu[l] = z_c
            W = mod.weight.detach().cpu()
            outs = [z_c[:, h, :] @ W[:, h * HS:(h + 1) * HS].T for h in range(H)]
            head_out_cache[l] = torch.stack(outs, dim=1)
        return f

    for l, blok in enumerate(blocks):
        hooks.append(blok.register_forward_pre_hook(make_block_pre(l)))
        hooks.append(blok.attn.register_forward_pre_hook(make_attn_pre(l)))
        hooks.append(blok.attn.c_proj.register_forward_pre_hook(make_cproj_pre(l)))
    hooks.append(model.transformer.ln_f.register_forward_pre_hook(
        lambda m, i: resid_final_cache.__setitem__(0, i[0][:, -1, :].detach().cpu())))
    hooks.append(blocks[last_l].mlp.c_proj.register_forward_pre_hook(
        lambda m, i: last_mlp_act_cache.__setitem__(0, i[0][:, -1, :].detach().cpu())))

    base_logits, _ = model(ids)
    for hk in hooks:
        hk.remove()

    base_lg = base_logits[:, -1, :].detach().cpu()
    base_metric = (base_lg[idx_b, pos_cpu] - base_lg[idx_b, neg_cpu]).numpy()
    rf = resid_final_cache[0]
    std = (rf.var(dim=-1, unbiased=False, keepdim=True) + 1e-5).sqrt()

    head_dla = np.zeros((B, L, H), dtype=np.float32)
    att_field = np.zeros((B, L, H, len(ALANLAR)), dtype=np.float32)
    vnorm_field = np.zeros((B, L, H, len(ALANLAR)), dtype=np.float32)
    z_alan = {g: {} for g in ALANLAR}
    max_hata = 0.0

    for l in range(L):
        ho = head_out_cache[l]
        ho_n = (ho - ho.mean(dim=-1, keepdim=True)) / std.unsqueeze(1) * ln_w.view(1, 1, C)
        head_dla[:, l, :] = torch.einsum("bhc,bc->bh", ho_n, yon).numpy()
        W_proj_l = blocks[l].attn.c_proj.weight.detach().cpu()  # [C, C]

        toplam_z = torch.zeros(B, H, HS)
        for gi, g in enumerate(ALANLAR):
            m = maskeler[g].float().view(1, 1, T)
            att_g = att_last[l] * m
            att_field[:, l, :, gi] = att_g.sum(dim=-1).numpy()
            z_g = torch.einsum("bht,bhtd->bhd", att_g, v_all[l])
            # Kobayashi et al. (EMNLP 2020) norm: ||z_g @ W_O_h^T||_2
            for h_i in range(H):
                W_oh = W_proj_l[:, h_i * HS:(h_i + 1) * HS]
                vnorm_field[:, l, h_i, gi] = (z_g[:, h_i, :] @ W_oh.T).norm(dim=-1).numpy()
            z_alan[g][l] = z_g.to(device)
            toplam_z += z_g
        max_hata = max(max_hata, (toplam_z - z_full_cpu[l]).abs().max().item())

    assert max_hata < 1e-4, f"Additivity hatası! max_hata={max_hata}"

    # Geçici büyük CPU tensörlerini temizle (k_prefix / v_prefix cihazda kalır)
    del v_all, att_last, head_out_cache

    last_mlp_act_base = last_mlp_act_cache[0]  # [B, 4*C]
    weighted_yon = (yon * ln_w.unsqueeze(0)) / std
    unit_dla = weighted_yon @ col_centered      # [B, 4*C]
    base_neuron_dla = last_mlp_act_base * unit_dla

    # 2. Tam Doğru Tek-Token Son Ek Değerlendirici (Suffix Evaluator)
    def suffix_eval(start_l, z_mod_l):
        """start_l katmanında z_mod_l [B, H, HS] enjekte edip L-1 sonuna kadar T_q=1 yürütür."""
        x = x_in[start_l] + blocks[start_l].attn.c_proj(z_mod_l.reshape(B, 1, C))
        act_last = None
        if start_l == last_l:
            h_mlp = gelu(blocks[last_l].mlp.c_fc(blocks[last_l].ln_2(x)))
            if collect_last_mlp:
                act_last = h_mlp[:, 0, :].detach().cpu()
            x = x + blocks[last_l].mlp.c_proj(h_mlp)
        else:
            x = x + blocks[start_l].mlp(blocks[start_l].ln_2(x))

        for m in range(start_l + 1, L):
            hn = blocks[m].ln_1(x)
            q1, k1, v1 = blocks[m].attn.c_attn(hn).split(C, dim=2)
            q1 = q1.view(B, 1, H, HS).transpose(1, 2)  # [B, H, 1, HS]
            k1 = k1.view(B, 1, H, HS).transpose(1, 2)
            v1 = v1.view(B, 1, H, HS).transpose(1, 2)
            k_cat = torch.cat([k_prefix[m], k1], dim=2)
            v_cat = torch.cat([v_prefix[m], v1], dim=2)
            att1 = F.softmax((q1 @ k_cat.transpose(-2, -1)) / (HS ** 0.5), dim=-1)
            y1 = (att1 @ v_cat).transpose(1, 2).reshape(B, 1, C)
            x = x + blocks[m].attn.c_proj(y1)
            if m == last_l:
                h_mlp = gelu(blocks[last_l].mlp.c_fc(blocks[last_l].ln_2(x)))
                if collect_last_mlp:
                    act_last = h_mlp[:, 0, :].detach().cpu()
                x = x + blocks[last_l].mlp.c_proj(h_mlp)
            else:
                x = x + blocks[m].mlp(blocks[m].ln_2(x))

        lg = model.lm_head(model.transformer.ln_f(x))[:, 0, :].detach().cpu()
        met = (lg[idx_b, pos_cpu] - lg[idx_b, neg_cpu]).numpy()
        return met, act_last

    # 3. Yerleşik Doğrulama (Full Forward Pass ile Hızlı Son Ek Karşılaştırması)
    fast_verify_err = 0.0
    for l_chk in sorted({0, L // 2, last_l}):
        z_chk = z_full_dev[l_chk].clone()
        z_chk[:, 0, :] = z_chk[:, 0, :] - z_alan["cell_a"][l_chk][:, 0, :]
        m_fast, _ = suffix_eval(l_chk, z_chk)

        def full_chk_hook(mod, inp, sv=z_alan["cell_a"][l_chk][:, 0, :]):
            x = inp[0].clone()
            xh = x.view(B, T, H, HS)
            xh[:, -1, 0, :] = xh[:, -1, 0, :] - sv
            return (xh.view(B, T, C),)

        hk = blocks[l_chk].attn.c_proj.register_forward_pre_hook(full_chk_hook)
        lg_full, _ = model(ids)
        hk.remove()
        lg_fc = lg_full[:, -1, :].detach().cpu()
        m_full = (lg_fc[idx_b, pos_cpu] - lg_fc[idx_b, neg_cpu]).numpy()
        fast_verify_err = max(fast_verify_err, float(np.max(np.abs(m_fast - m_full))))

    assert fast_verify_err < 1e-3, f"Hızlı suffix doğrulaması başarısız! err={fast_verify_err}"

    # 4. Tüm Head'ler için Zero-Ablation (ve isteğe bağlı Mean-Ablation)
    delta_za = np.zeros((B, L, H), dtype=np.float32)
    delta_ma = np.zeros((B, L, H), dtype=np.float32) if compute_mean_ablation else None
    for l in range(L):
        z_mean_l = z_full_dev[l].mean(dim=0, keepdim=True) if compute_mean_ablation else None
        for h in range(H):
            z_mod = z_full_dev[l].clone()
            z_mod[:, h, :] = 0.0
            abl_m, _ = suffix_eval(l, z_mod)
            delta_za[:, l, h] = base_metric - abl_m
            if compute_mean_ablation:
                z_mod_m = z_full_dev[l].clone()
                z_mod_m[:, h, :] = z_mean_l[:, h, :]
                abl_mm, _ = suffix_eval(l, z_mod_m)
                delta_ma[:, l, h] = base_metric - abl_mm

    # 5. Tüm (L, H, Alan) SDCA + Son-MLP Path Taraması
    delta_out = np.zeros((B, L, H, len(ALANLAR)), dtype=np.float32)
    delta_mlp_sum = np.zeros((B, L, H, len(ALANLAR)), dtype=np.float32)
    gruplar = gruplar or {"all": np.ones(B, dtype=bool)}
    group_neurons = (
        {gk: np.zeros((L, H, len(ALANLAR), mlp_dim), dtype=np.float32) for gk in gruplar}
        if collect_last_mlp else {}
    )

    for l in range(L):
        for h in range(H):
            for gi, g in enumerate(ALANLAR):
                z_mod = z_full_dev[l].clone()
                z_mod[:, h, :] = z_mod[:, h, :] - z_alan[g][l][:, h, :]
                abl_m, act_last = suffix_eval(l, z_mod)
                delta_out[:, l, h, gi] = base_metric - abl_m

                if collect_last_mlp:
                    d_neur = ((last_mlp_act_base - act_last) * unit_dla).numpy()
                    delta_mlp_sum[:, l, h, gi] = d_neur.sum(axis=-1)
                    for gk, gm in gruplar.items():
                        if np.any(gm):
                            group_neurons[gk][l, h, gi] = d_neur[gm].mean(axis=0)

    return {
        "base_metric": base_metric,
        "base_neuron_dla": base_neuron_dla.numpy(),
        "delta_out": delta_out,
        "delta_za": delta_za,
        "delta_mlp_sum": delta_mlp_sum,
        "group_neurons": group_neurons,
        "att_field": att_field,
        "vnorm_field": vnorm_field,
        "head_dla": head_dla,
        "delta_ma": delta_ma,
        "z_alan": {g: {l: v.cpu() for l, v in d.items()} for g, d in z_alan.items()},
        "z_full": z_full_cpu,
        "max_hata": max_hata,
        "fast_verify_err": fast_verify_err,
    }
