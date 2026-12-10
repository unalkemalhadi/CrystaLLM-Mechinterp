"""SDCA-Path Motoru: Batched Source-Decomposed Causal Attribution (SDCA) ve
Downstream MLP7 Nöron Yolu Atfı (SDCA-Path) için ortak yardımcı modül.
"""
import numpy as np
import torch
import torch.nn.functional as F

ALANLAR = ["formula", "props", "sg", "cell_a", "cell_b", "cell_c"]


def alan_maskeleri(tok, ids_row):
    """Tek bir token dizisini (1D list/tensor) 6 ayrık anlamsal CIF alanına böler."""
    t = ids_row.tolist() if torch.is_tensor(ids_row) else list(ids_row)
    T = len(t)
    t2i = tok.token_to_id
    i_loop = t.index(t2i["loop_"])
    i_sg = t.index(t2i["_symmetry_space_group_name_H-M"])
    i_a = t.index(t2i["_cell_length_a"])
    i_b = t.index(t2i["_cell_length_b"])
    i_c = t.index(t2i["_cell_length_c"])
    sinirlar = [
        ("formula", 0, i_loop),
        ("props", i_loop, i_sg),
        ("sg", i_sg, i_a),
        ("cell_a", i_a, i_b),
        ("cell_b", i_b, i_c),
        ("cell_c", i_c, T),
    ]
    maskeler = {}
    toplam = np.zeros(T, dtype=int)
    for ad, s, e in sinirlar:
        m = torch.zeros(T, dtype=torch.bool)
        m[s:e] = True
        maskeler[ad] = m
        toplam += m.numpy()
    assert np.all(toplam == 1), "Alan maskeleri ayrık ve tam kapsayıcı olmalı!"
    return maskeler


def ciftler_hazirla(tok, prompt_fn, ciftler, device):
    """Verilen (A, B) çiftleri için aynı uzunluklu K1 ve K2 tensörlerini hazırlar."""
    k1_list = [tok.encode(tok.tokenize_cif(prompt_fn(f"{A}.1357", f"{B}.2468"))) for A, B in ciftler]
    assert len({len(x) for x in k1_list}) == 1, "K1 uzunlukları eşit değil!"
    ids_k1 = torch.tensor(k1_list, dtype=torch.long, device=device)
    m_k1 = alan_maskeleri(tok, ids_k1[0].cpu())
    for i in range(1, len(k1_list)):
        mi = alan_maskeleri(tok, ids_k1[i].cpu())
        for g in ALANLAR:
            assert torch.equal(m_k1[g], mi[g]), f"Örnek {i} K1 alan sınırları farklı!"
    return ids_k1, m_k1


def batched_sdca_path(model, tok, cfg, device, ids, maskeler, pos_ids, neg_ids,
                      gruplar=None, collect_mlp7=True):
    """
    Tüm (B, T) batch için:
      - 64 head x 6 kaynak alanı SDCA müdahaleleri -> delta_out [B, L, H, 6]
      - 64 head tam sıfırlama ablasyonu -> delta_za [B, L, H]
      - Attention alan payları -> att_field [B, L, H, 6]
      - Head DLA -> head_dla [B, L, H]
      - MLP7 nöron bazlı yol atfı -> delta_mlp7_sum [B, L, H, 6], group_mlp7_neurons {grup: [L, H, 6, 2048]}
    """
    B, T = ids.shape
    L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
    HS = C // H
    idx_b = torch.arange(B)
    pos_cpu = torch.as_tensor(pos_ids, dtype=torch.long)
    neg_cpu = torch.as_tensor(neg_ids, dtype=torch.long)

    W_U = model.lm_head.weight.detach().cpu()  # [V, C]
    yon = W_U[pos_cpu] - W_U[neg_cpu]          # [B, C]
    ln_w = model.transformer.ln_f.weight.detach().cpu()  # [C]
    W_proj_mlp7 = model.transformer.h[7].mlp.c_proj.weight.detach().cpu()  # [C, 2048]
    col_centered = W_proj_mlp7 - W_proj_mlp7.mean(dim=0, keepdim=True)     # [C, 2048]

    # 1. Baseline yakalama
    att_cache, v_cache, z_full_cache = {}, {}, {}
    head_out_cache = {}
    resid_final_cache = {}
    mlp7_act_cache = {}
    hooks = []

    def make_attn_pre(l):
        def f(mod, inp):
            x = inp[0]
            q, k, v = mod.c_attn(x).split(C, dim=2)
            q = q.view(B, T, H, HS).transpose(1, 2)
            k = k.view(B, T, H, HS).transpose(1, 2)
            v = v.view(B, T, H, HS).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / (HS ** 0.5)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            att = F.softmax(att.masked_fill(mask, float("-inf")), dim=-1)
            att_cache[l] = att[:, :, -1, :].detach().cpu()  # [B, H, T]
            v_cache[l] = v.detach().cpu()                    # [B, H, T, HS]
        return f

    def make_cproj_pre(l):
        def f(mod, inp):
            z = inp[0][:, -1, :].detach().cpu().view(B, H, HS)  # [B, H, HS]
            z_full_cache[l] = z
            W = mod.weight.detach().cpu()  # [C, C]
            outs = [z[:, h, :] @ W[:, h * HS:(h + 1) * HS].T for h in range(H)]
            head_out_cache[l] = torch.stack(outs, dim=1)  # [B, H, C]
        return f

    for l, blok in enumerate(model.transformer.h):
        hooks.append(blok.attn.register_forward_pre_hook(make_attn_pre(l)))
        hooks.append(blok.attn.c_proj.register_forward_pre_hook(make_cproj_pre(l)))
    hooks.append(model.transformer.ln_f.register_forward_pre_hook(
        lambda m, i: resid_final_cache.__setitem__(0, i[0][:, -1, :].detach().cpu())))
    hooks.append(model.transformer.h[7].mlp.c_proj.register_forward_pre_hook(
        lambda m, i: mlp7_act_cache.__setitem__(0, i[0][:, -1, :].detach().cpu())))

    with torch.no_grad():
        base_logits, _ = model(ids)
    for hk in hooks:
        hk.remove()

    base_lg = base_logits[:, -1, :].detach().cpu()
    base_metric = (base_lg[idx_b, pos_cpu] - base_lg[idx_b, neg_cpu]).numpy()  # [B]
    rf = resid_final_cache[0]  # [B, C]
    std = (rf.var(dim=-1, unbiased=False, keepdim=True) + 1e-5).sqrt()  # [B, 1]

    # Head DLA & Attention field shares
    head_dla = np.zeros((B, L, H), dtype=np.float32)
    att_field = np.zeros((B, L, H, len(ALANLAR)), dtype=np.float32)
    z_alan = {g: {} for g in ALANLAR}
    max_hata = 0.0

    for l in range(L):
        # Head DLA
        ho = head_out_cache[l]  # [B, H, C]
        ho_n = (ho - ho.mean(dim=-1, keepdim=True)) / std.unsqueeze(1) * ln_w.view(1, 1, C)
        head_dla[:, l, :] = torch.einsum("bhc,bc->bh", ho_n, yon).numpy()

        toplam_z = torch.zeros(B, H, HS)
        for gi, g in enumerate(ALANLAR):
            m = maskeler[g].float().view(1, 1, T)  # [1, 1, T]
            att_g = att_cache[l] * m                # [B, H, T]
            att_field[:, l, :, gi] = att_g.sum(dim=-1).numpy()
            z_g = torch.einsum("bht,bhtd->bhd", att_g, v_cache[l])  # [B, H, HS]
            z_alan[g][l] = z_g.to(device)
            toplam_z += z_g
        hata = (toplam_z - z_full_cache[l]).abs().max().item()
        max_hata = max(max_hata, hata)

    assert max_hata < 1e-4, f"Batched additivity hatası! max_hata={max_hata}"

    # Per-sample MLP7 unit DLA [B, 2048] ve baseline neuron DLA [B, 2048]
    mlp7_act_base = mlp7_act_cache[0]  # [B, 2048]
    # (ln_w / std)[:, None] * col_centered -> her b için farklı std
    # unit_dla[b, n] = ((ln_w * yon[b]) / std[b]) @ col_centered[:, n]
    weighted_yon = (yon * ln_w.unsqueeze(0)) / std  # [B, C]
    unit_dla = weighted_yon @ col_centered          # [B, 2048]
    base_neuron_dla = mlp7_act_base * unit_dla      # [B, 2048]

    # 2. Tüm 64 head için tam sıfırlama ablasyonu (Zero-Ablation)
    delta_za = np.zeros((B, L, H), dtype=np.float32)
    for l in range(L):
        z_dev = z_full_cache[l].to(device)  # [B, H, HS]
        for h in range(H):
            sub_v = z_dev[:, h, :]

            def za_hook(mod, inp, h=h, sv=sub_v):
                x = inp[0].clone()
                xh = x.view(B, T, H, HS)
                xh[:, -1, h, :] = xh[:, -1, h, :] - sv
                return (xh.view(B, T, C),)

            hk = model.transformer.h[l].attn.c_proj.register_forward_pre_hook(za_hook)
            with torch.no_grad():
                lg, _ = model(ids)
            hk.remove()
            lg_c = lg[:, -1, :].detach().cpu()
            abl_m = (lg_c[idx_b, pos_cpu] - lg_c[idx_b, neg_cpu]).numpy()
            delta_za[:, l, h] = base_metric - abl_m

    # 3. 64 head x 6 alan SDCA + MLP7 Path Taraması
    delta_out = np.zeros((B, L, H, len(ALANLAR)), dtype=np.float32)
    delta_mlp7_sum = np.zeros((B, L, H, len(ALANLAR)), dtype=np.float32)
    gruplar = gruplar or {"all": np.ones(B, dtype=bool)}
    group_neurons = (
        {gk: np.zeros((L, H, len(ALANLAR), 2048), dtype=np.float32) for gk in gruplar}
        if collect_mlp7 else {}
    )

    akt_buf = {}
    for l in range(L):
        for h in range(H):
            for gi, g in enumerate(ALANLAR):
                sub_v = z_alan[g][l][:, h, :]

                def sdca_hook(mod, inp, h=h, sv=sub_v):
                    x = inp[0].clone()
                    xh = x.view(B, T, H, HS)
                    xh[:, -1, h, :] = xh[:, -1, h, :] - sv
                    return (xh.view(B, T, C),)

                hk1 = model.transformer.h[l].attn.c_proj.register_forward_pre_hook(sdca_hook)
                if collect_mlp7:
                    hk2 = model.transformer.h[7].mlp.c_proj.register_forward_pre_hook(
                        lambda m, i: akt_buf.__setitem__(0, i[0][:, -1, :].detach().cpu()))
                with torch.no_grad():
                    lg, _ = model(ids)
                hk1.remove()
                if collect_mlp7:
                    hk2.remove()

                lg_c = lg[:, -1, :].detach().cpu()
                abl_m = (lg_c[idx_b, pos_cpu] - lg_c[idx_b, neg_cpu]).numpy()
                delta_out[:, l, h, gi] = base_metric - abl_m

                if collect_mlp7:
                    # (base_act - abl_act) * unit_dla = kayıp olan nöron DLA katkısı
                    d_neur = ((mlp7_act_base - akt_buf[0]) * unit_dla).numpy()  # [B, 2048]
                    delta_mlp7_sum[:, l, h, gi] = d_neur.sum(axis=-1)
                    for gk, gm in gruplar.items():
                        if np.any(gm):
                            group_neurons[gk][l, h, gi] = d_neur[gm].mean(axis=0)

    return {
        "base_metric": base_metric,
        "base_neuron_dla": base_neuron_dla.numpy(),
        "delta_out": delta_out,
        "delta_za": delta_za,
        "delta_mlp7_sum": delta_mlp7_sum,
        "group_neurons": group_neurons,
        "att_field": att_field,
        "head_dla": head_dla,
        "z_alan": z_alan,
        "z_full": z_full_cache,
        "max_hata": max_hata,
    }
