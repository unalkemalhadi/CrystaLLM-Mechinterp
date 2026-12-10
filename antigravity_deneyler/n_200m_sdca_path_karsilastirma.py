"""DENEY N: 25M (small) vs 200M (large) Davranış, SDCA-Path ve Son-MLP Anatomisi.
BaTiO3 Pm-3m_sg (ve kendiliğinden 5 uzay grubu) üzerinde:
  1) Kendiliğinden kafes üretimi (Pm-3m, P4mm, P4/mmm, Amm2, R3m).
  2) 42 çelişkili çiftte (a=A.1357, b=B.2468, A!=B) davranış dağılımı (saf a, saf b, hibrit, diğer).
  3) Tam K2 Batched SDCA-Path (25M: 64 head x 6 alan; 200M: 256 head x 6 alan):
     - Sönümleme İndeksi (CI) ve Zero-Ablation kör noktası karşılaştırması
     - Göreceli derinlik (relative depth l/(L-1)) profili
  4) En güçlü gizli halat çekme başlıkları üzerinde Asimetrik Kaynak-Alan Müdahalesi.
  5) Son-Blok (MLP7 vs MLP15) koşullu geç devralma, nöron kimliği ve Top-k seyreklik.
"""
import gc
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from ortak import model_yukle, batio3_prompt, deger_uret, kodla, kaynak_etiketi
from sdca_motor import ALANLAR, alan_maskeleri, ciftler_hazirla
from sdca_motor_hizli import hizli_batched_sdca_path

CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
SG = "Pm-3m_sg"
GRUPLAR_SPONT = ["Pm-3m_sg", "P4mm_sg", "P4/mmm_sg", "Amm2_sg", "R3m_sg"]
CIFTLER = [(A, B) for A in range(3, 10) for B in range(3, 10) if A != B]
B = len(CIFTLER)
i_a, i_b = ALANLAR.index("cell_a"), ALANLAR.index("cell_b")


def sayi(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def model_analiz_et(boyut):
    t0 = time.time()
    model, tok, cfg, device = model_yukle(boyut=boyut)
    L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
    HS = C // H
    last_l = L - 1
    T2I = tok.token_to_id
    id_1, id_2 = T2I["1"], T2I["2"]

    print(f"\n==================== MODEL: {boyut.upper()} ({L}L, {H}H, d={C}) ====================")
    # 1. Kendiliğinden BaTiO3 üretimi
    spont = {}
    print("Kendiliğinden BaTiO3 üretimi:")
    for sg in GRUPLAR_SPONT:
        a_s = deger_uret(model, tok, batio3_prompt(sg), device)
        b_s = deger_uret(model, tok, batio3_prompt(sg, sayi(a_s)), device) if not np.isnan(sayi(a_s)) else "?"
        c_s = deger_uret(model, tok, batio3_prompt(sg, sayi(a_s), sayi(b_s)), device) if not np.isnan(sayi(b_s)) else "?"
        spont[sg] = (a_s, b_s, c_s)
        print(f"  {sg:<10} -> a={a_s:<8} b={b_s:<8} c={c_s}")

    # 2. 42 çelişkili çift davranışı (Pm-3m_sg)
    dav = dict(tmax=0, tb=0, onda=0, safa=0, safb=0, hib=0, dig=0)
    c_int_list = []
    for A_val, B_val in CIFTLER:
        a_s, b_s = f"{A_val}.1357", f"{B_val}.2468"
        c_s = deger_uret(model, tok, batio3_prompt(SG, float(a_s), float(b_s)), device)
        c_int_list.append(c_s[0] if c_s else "?")
        et = kaynak_etiketi(c_s, a_s, b_s)
        if len(et) < 6:
            dav["dig"] += 1
            continue
        tam, ond = et[0], et[2:6]
        dav["tmax"] += (c_s[0] == str(max(A_val, B_val)))
        dav["tb"] += (tam == "b")
        dav["onda"] += (ond == "aaaa")
        if tam == "a" and ond == "aaaa":
            dav["safa"] += 1
        elif tam == "b" and ond == "bbbb":
            dav["safb"] += 1
        elif tam in "ab" and ond in ("aaaa", "bbbb"):
            dav["hib"] += 1
        else:
            dav["dig"] += 1
    dav_oran = {k: v / B for k, v in dav.items()}
    print("42 çift davranış oranları (Pm-3m_sg):", {k: round(v, 3) for k, v in dav_oran.items()})

    # 3. K2 Batched SDCA-Path
    ids_k1, _ = ciftler_hazirla(tok, lambda a, b: batio3_prompt(SG, float(a), float(b)), CIFTLER, device)
    with torch.no_grad():
        lg_k1, _ = model(ids_k1)
    c_ints = [tok.decode([tid]) for tid in lg_k1[:, -1, :].argmax(dim=-1).cpu().tolist()]
    gecerli_idx = [i for i, (c, (A_val, B_val)) in enumerate(zip(c_ints, CIFTLER)) if c in (str(A_val), str(B_val))]
    k2_list = [tok.encode(tok.tokenize_cif(batio3_prompt(SG, float(f"{CIFTLER[i][0]}.1357"), float(f"{CIFTLER[i][1]}.2468")) + c_ints[i] + "."))
               for i in gecerli_idx]
    assert len({len(x) for x in k2_list}) == 1
    ids_k2 = torch.tensor(k2_list, dtype=torch.long, device=device)
    m_k2 = alan_maskeleri(tok, ids_k2[0].cpu())
    Bv = ids_k2.shape[0]
    is_hib = np.array([c_ints[i] == str(CIFTLER[i][1]) for i in gecerli_idx])
    is_a = ~is_hib
    print(f"K2 SDCA geçerli çift: {Bv}/42 | c_int==B (hibrit aday): {is_hib.sum()} | c_int==A: {is_a.sum()}")

    # Yeterli hibrit çift varsa hibrit alt kümesini, yoksa tüm geçerli çiftleri analiz et
    use_hib = is_hib.sum() >= 5
    analiz_mask = is_hib if use_hib else np.ones(Bv, dtype=bool)
    analiz_ad = "hibrit" if use_hib else "all"

    res = hizli_batched_sdca_path(
        model, tok, cfg, device, ids_k2, m_k2, [id_1] * Bv, [id_2] * Bv,
        gruplar={"all": np.ones(Bv, dtype=bool), "hibrit": is_hib, "c_int_A": is_a},
        collect_last_mlp=True,
    )
    print(f"Hızlı SDCA-Path tamamlandı ({time.time() - t0:.1f} s) | additivity={res['max_hata']:.2e} | suffix_err={res['fast_verify_err']:.2e}")

    d_out_all = res["delta_out"].mean(axis=0)
    d_za_all = res["delta_za"].mean(axis=0)
    S_tot_all = np.abs(d_out_all).sum(axis=-1)
    CI_all = 1.0 - np.abs(d_za_all) / (S_tot_all + 1e-6)
    r_za_s = float(pearsonr(np.abs(d_za_all).flatten(), S_tot_all.flatten()).statistic)

    d_out_sub = res["delta_out"][analiz_mask].mean(axis=0)
    d_za_sub = res["delta_za"][analiz_mask].mean(axis=0)
    d_mlp_sub = res["delta_mlp_sum"][analiz_mask].mean(axis=0)
    S_tot_sub = np.abs(d_out_sub).sum(axis=-1)
    CI_sub = 1.0 - np.abs(d_za_sub) / (S_tot_sub + 1e-6)

    tablo = []
    for l in range(L):
        for h in range(H):
            da, db = d_out_sub[l, h, i_a], d_out_sub[l, h, i_b]
            tow = min(abs(da), abs(db)) if da * db < 0 else 0.0
            tablo.append((S_tot_sub[l, h], l, h, d_za_sub[l, h], da, db, CI_sub[l, h], tow))
    tablo.sort(reverse=True)
    top8_ci = sum(1 for row in tablo[:8] if row[6] > 0.70)
    print(f"Tüm çiftlerde |Δ_ZA| vs S_total korelasyonu: r = {r_za_s:.3f} | Top-8'de CI > 0.70 sayısı: {top8_ci}/8")
    print(f"Top-12 Head ({analiz_ad}, n={analiz_mask.sum()}):")
    print(f"{'Head':<7}{'S_tot':>7}{'|Δ_ZA|':>8}{'CI':>7}{'Δ(cell_a)':>11}{'Δ(cell_b)':>11}{'ToW':>7}")
    for s_t, l, h, dza, da, db, ci, tow in tablo[:12]:
        print(f"{l}.{h:<5}{s_t:>7.2f}{abs(dza):>8.2f}{ci:>7.2f}{da:>+11.2f}{db:>+11.2f}{tow:>7.2f}")

    # Göreceli derinlik profili (katman başına S_total toplamı)
    katman_profil = S_tot_all.sum(axis=1)  # [L]

    # 4. En güçlü gizli ToW başlıklarında Asimetrik Müdahale
    # ToW > 0 ve CI > 0.60 olan en güçlü 2 başlık (yoksa en yüksek ToW ilk 2 başlık)
    tow_aday = sorted(
        ((min(abs(d_out_sub[l, h, i_a]), abs(d_out_sub[l, h, i_b])), CI_sub[l, h], l, h)
         for l in range(L) for h in range(H)
         if d_out_sub[l, h, i_a] * d_out_sub[l, h, i_b] < 0 and CI_sub[l, h] > 0.60),
        reverse=True,
    )
    if len(tow_aday) < 2:
        tow_aday = sorted(
            ((min(abs(d_out_sub[l, h, i_a]), abs(d_out_sub[l, h, i_b])), CI_sub[l, h], l, h)
             for l in range(L) for h in range(H) if d_out_sub[l, h, i_a] * d_out_sub[l, h, i_b] < 0),
            reverse=True,
        )
    sec_tow = [(l, h) for _, _, l, h in tow_aday[:2]]
    sub_ids = ids_k2[analiz_mask]
    Bs = sub_ids.shape[0]

    def multi_head_ablate(mod_tip):
        # mod_tip: None (base) | "za" | "cell_a" | "cell_b"
        hooks_m = []
        if mod_tip is not None:
            by_layer = {}
            for l, h in sec_tow:
                by_layer.setdefault(l, []).append(h)
            for l, hs in by_layer.items():
                src_t = res["z_full"][l][analiz_mask].to(device) if mod_tip == "za" else res["z_alan"][mod_tip][l][analiz_mask].to(device)

                def mk(hs_l, st):
                    def ph(mod, inp):
                        x = inp[0].clone()
                        xh = x.view(Bs, -1, H, HS)
                        for h_i in hs_l:
                            xh[:, -1, h_i, :] = xh[:, -1, h_i, :] - st[:, h_i, :]
                        return (xh.view(Bs, -1, C),)
                    return ph
                hooks_m.append(model.transformer.h[l].attn.c_proj.register_forward_pre_hook(mk(hs, src_t)))
        with torch.no_grad():
            lg, _ = model(sub_ids)
        for hk in hooks_m:
            hk.remove()
        s = lg[:, -1, :].detach().cpu()
        p = F.softmax(s, dim=-1)
        diff = (s[:, id_1] - s[:, id_2]).numpy()
        return float(diff.mean()), float(p[:, id_1].mean()), float(p[:, id_2].mean()), float((diff < 0).mean() * 100.0)

    asim_baslik = "{" + ", ".join(f"{l}.{h}" for l, h in sec_tow) + "}"
    asim = {k: multi_head_ablate(v) for k, v in [("Base", None), ("Tam ZA", "za"), ("-cell_a", "cell_a"), ("-cell_b", "cell_b")]}
    print(f"\nGizli ToW Çifti {asim_baslik} Asimetrik Müdahale ({analiz_ad}, n={Bs}):")
    for k, (dm, p1, p2, fl) in asim.items():
        print(f"  {k:<9}: logit(1-2)={dm:+7.3f} | P(1)={p1:.3f}, P(2)={p2:.3f} | '2'ye dönen={fl:5.1f}%")

    # 5. Son-Blok Koşullu Geç Devralma ve Son-MLP Nöron Seyrekliği
    W_U = model.lm_head.weight.detach().cpu()
    ln_w = model.transformer.ln_f.weight.detach().cpu()

    def logit_oku_batch(v):
        std = (v.var(dim=-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        vn = (v - v.mean(dim=-1, keepdim=True)) / std * ln_w.unsqueeze(0)
        lg = vn @ W_U.T
        return (lg[:, id_1] - lg[:, id_2]).numpy()

    st_cache = {}
    bl = model.transformer.h[last_l]
    hks = [
        bl.register_forward_pre_hook(lambda m, i: st_cache.__setitem__("pre", i[0][:, -1, :].detach().cpu())),
        bl.attn.register_forward_hook(lambda m, i, o: st_cache.__setitem__("att", o[:, -1, :].detach().cpu())),
        bl.register_forward_hook(lambda m, i, o: st_cache.__setitem__("post", o[:, -1, :].detach().cpu())),
    ]
    with torch.no_grad():
        model(ids_k2)
    for hk in hks:
        hk.remove()
    d_pre = logit_oku_batch(st_cache["pre"])
    d_att = logit_oku_batch(st_cache["pre"] + st_cache["att"])
    d_post = logit_oku_batch(st_cache["post"])

    blok_ozet = {}
    print(f"\nSon-Blok (L{last_l}) Koşullu Ayrıştırma:")
    for gad, gm in [("c_int==A", is_a), ("c_int==B", is_hib)]:
        if np.any(gm):
            vals = (float(d_pre[gm].mean()), float(d_att[gm].mean()), float(d_post[gm].mean()))
            blok_ozet[gad] = vals
            print(f"  {gad} (n={gm.sum()}): pre={vals[0]:+.2f} -> post_Attn={vals[1]:+.2f} -> post_MLP={vals[2]:+.2f}")

    # SDCA-Path ve Top-k nöron seyreklik
    kaynaklar = sorted(
        ((abs(d_out_sub[l, h, gi]), d_out_sub[l, h, gi], l, h, gi, f"{l}.{h}←{ALANLAR[gi]}")
         for l in range(L) for h in range(H) for gi in range(len(ALANLAR))),
        reverse=True,
    )[:10]
    print("Son-MLP Aracılık Payları (Top-8):")
    for _, val, l, h, gi, ad in kaynaklar[:8]:
        mt = d_mlp_sub[l, h, gi]
        pct = (mt / val * 100.0) if abs(val) > 0.1 else 0.0
        print(f"  {ad:<16}: Δ_out={val:+6.2f} | Δ_MLP={mt:+6.2f} ({pct:5.1f}%)")

    base_ndla_sub = res["base_neuron_dla"][analiz_mask].mean(axis=0)
    top_pos_n = np.argsort(-base_ndla_sub)[:8].tolist()
    top_neg_n = np.argsort(base_ndla_sub)[:5].tolist()
    sec_n = top_pos_n + top_neg_n
    gn = res["group_neurons"][analiz_ad]
    path_mat = np.array([[gn[l, h, gi, nid] for nid in sec_n] for _, _, l, h, gi, _ in kaynaklar])

    # Top-k nöron zero-ablation
    pos_sirali = np.argsort(-base_ndla_sub).tolist()
    ks = [0, 1, 5, 10, 20, 40, 100]
    k_sonuc = []
    for k in ks:
        idx_t = torch.tensor(pos_sirali[:k], dtype=torch.long, device=device)

        def n_hook(mod, inp):
            x = inp[0].clone()
            if len(idx_t) > 0:
                x[:, -1, idx_t] = 0.0
            return (x,)

        hk = bl.mlp.c_proj.register_forward_pre_hook(n_hook)
        with torch.no_grad():
            lg, _ = model(sub_ids)
        hk.remove()
        s = lg[:, -1, :].detach().cpu()
        diff = (s[:, id_1] - s[:, id_2]).numpy()
        k_sonuc.append((k, float(diff.mean()), float((diff < 0).mean() * 100.0)))
    print(f"MLP{last_l} Top-k Nöron Zero-Ablation ({analiz_ad}):",
          " | ".join(f"k={k}:{dm:+.2f}('{fl:.0f}%)" for k, dm, fl in k_sonuc))

    sonuc = {
        "boyut": boyut, "L": L, "H": H, "C": C, "spont": spont, "dav": dav_oran,
        "S_tot_all": S_tot_all, "d_za_all": d_za_all, "CI_all": CI_all, "r_za_s": r_za_s,
        "S_tot_sub": S_tot_sub, "d_out_sub": d_out_sub, "d_mlp_sub": d_mlp_sub, "CI_sub": CI_sub,
        "katman_profil": katman_profil, "asim_baslik": asim_baslik, "asim": asim,
        "blok_ozet": blok_ozet, "kaynaklar": kaynaklar, "sec_n": sec_n,
        "top_pos_n": top_pos_n, "top_neg_n": top_neg_n, "path_mat": path_mat, "k_sonuc": k_sonuc,
        "analiz_ad": analiz_ad, "n_sub": int(Bs),
    }

    del model, res
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return sonuc


s25 = model_analiz_et("small")
s200 = model_analiz_et("large")

# ==============================================================================
# GÖRSEL N1: 25M vs 200M Davranış, Derinlik Profili, 200M Blind Spot & Asimetrik Müdahale
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 11))

# (0,0) 42 çift davranış karşılaştırması
ax = axes[0, 0]
kats = [("safa", "Saf a"), ("safb", "Saf b"), ("hib", "Hibrit"), ("dig", "Diğer"), ("tmax", "Tam=max")]
xk = np.arange(len(kats))
w = 0.35
ax.bar(xk - w / 2, [s25["dav"][k] for k, _ in kats], width=w, color="C0", label="25M (8L×8H)")
ax.bar(xk + w / 2, [s200["dav"][k] for k, _ in kats], width=w, color="C1", label="200M (16L×16H)")
ax.set_xticks(xk, [ad for _, ad in kats])
ax.set_ylim(0, 1.05); ax.set_ylabel("Oran (42 çift)")
ax.set_title("BaTiO3 Pm-3m_sg: 42 Çelişkili Çiftte Davranış", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3, axis="y")

# (0,1) Göreceli derinlik profili (normalize l/(L-1) ve katman toplam S_total)
ax = axes[0, 1]
x25 = np.linspace(0, 1, s25["L"])
x200 = np.linspace(0, 1, s200["L"])
p25 = s25["katman_profil"] / s25["katman_profil"].sum()
p200 = s200["katman_profil"] / s200["katman_profil"].sum()
ax.plot(x25, p25, "o-", color="C0", lw=2.2, label="25M (8 katman)")
ax.plot(x200, p200, "s-", color="C1", lw=2.2, label="200M (16 katman)")
ax.set_xlabel("Göreceli Katman Derinliği l / (L − 1)")
ax.set_ylabel("Katman Kaynak Aktivitesi Payı (∑_h S_total / Toplam)")
ax.set_title("Kaynak Rekabetinin Derinlik Profili (25M vs 200M)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)

# (1,0) 200M Zero-Ablation Blind Spot scatter
ax = axes[1, 0]
xs = np.abs(s200["d_za_all"]).flatten()
ys = s200["S_tot_all"].flatten()
cs = s200["CI_all"].flatten()
lim = max(xs.max(), ys.max()) * 1.08
ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.6)
sc = ax.scatter(xs, ys, c=cs, cmap="viridis", vmin=0, vmax=1, s=36, edgecolor="k", alpha=0.9)
plt.colorbar(sc, ax=ax, fraction=0.046, label="Sönümleme İndeksi (CI)")
top_idx = np.argsort(-ys)[:8]
for idx_f in top_idx:
    l, h = divmod(int(idx_f), s200["H"])
    ax.annotate(f"{l}.{h}", (xs[idx_f], ys[idx_f]), fontsize=8, fontweight="bold", xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("|Δ_ZA| (Standart Zero-Ablation)")
ax.set_ylabel("S_total = ∑_g |Δ_g| (SDCA)")
ax.set_title(f"200M (256 Head) Zero-Ablation Kör Noktası (r={s200['r_za_s']:.2f})", fontweight="bold")
ax.grid(alpha=0.3)

# (1,1) 200M Asimetrik Kaynak-Alan Müdahalesi
ax = axes[1, 1]
kos_k = ["Base", "Tam ZA", "-cell_a", "-cell_b"]
vals_d = [s200["asim"][k][0] for k in kos_k]
vals_fl = [s200["asim"][k][3] for k in kos_k]
bars = ax.bar(range(4), vals_d, color=["gray", "C7", "C3", "C0"], edgecolor="k", width=0.58)
ax.axhline(0, color="k", lw=1, ls="--")
for i, (dv, flv) in enumerate(zip(vals_d, vals_fl)):
    y_off = 0.25 if dv >= 0 else -0.6
    ax.text(i, dv + y_off, f"{dv:+.2f}\n('2':{flv:.0f}%)", ha="center", va="bottom" if dv >= 0 else "top", fontsize=8.5, fontweight="bold")
ax.set_xticks(range(4), ["Baseline", f"{s200['asim_baslik']}\nTam ZA", f"{s200['asim_baslik']}\n-cell_a", f"{s200['asim_baslik']}\n-cell_b"])
ax.set_ylim(min(vals_d) - 2.2, max(vals_d) + 2.2)
ax.set_ylabel("Ortalama logit('1') − logit('2')")
ax.set_title(f"200M {s200['asim_baslik']} Asimetrik Müdahale (n={s200['n_sub']})", fontweight="bold")
ax.grid(alpha=0.3, axis="y")

plt.suptitle("Deney N1 — 25M vs 200M CrystaLLM Karşılaştırması: SDCA ve Gizli Halat Çekme Başlıkları", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "N1_25m_vs_200m_sdca_ve_iptal.png"), dpi=180, facecolor="white")

# ==============================================================================
# GÖRSEL N2: 200M SDCA-Path, MLP15 Aracılık Payı ve Koşullu Geç Devralma
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 5.8), gridspec_kw={"width_ratios": [1.4, 0.9, 1.0]})

ax = axes[0]
pm = s200["path_mat"]
vmax_p = max(np.abs(pm).max(), 0.3)
im = ax.imshow(pm, cmap="RdBu", vmin=-vmax_p, vmax=vmax_p, aspect="auto")
ax.axvline(len(s200["top_pos_n"]) - 0.5, color="k", lw=2, ls="--")
ax.set_yticks(range(len(s200["kaynaklar"])), [x[5] for x in s200["kaynaklar"]], fontsize=8.5, fontweight="bold")
n_et = [f"n{nid}(+)" for nid in s200["top_pos_n"]] + [f"n{nid}(-)" for nid in s200["top_neg_n"]]
ax.set_xticks(range(len(n_et)), n_et, rotation=45, ha="right", fontsize=8)
for ri in range(pm.shape[0]):
    for ci_n in range(pm.shape[1]):
        v = pm[ri, ci_n]
        if abs(v) > vmax_p * 0.25:
            ax.text(ci_n, ri, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > vmax_p * 0.55 else "black")
plt.colorbar(im, ax=ax, fraction=0.04, label="SDCA-Path Etkisi")
ax.set_title("200M SDCA-Path: (Head ← Alan) → MLP15 Nöronları", fontweight="bold")

ax = axes[1]
yr = np.arange(len(s200["kaynaklar"]))
vo = [x[1] for x in s200["kaynaklar"]]
vm = [s200["d_mlp_sub"][x[2], x[3], x[4]] for x in s200["kaynaklar"]]
ax.barh(yr - 0.18, vo, height=0.35, color="C0", label="Δ_out (Toplam)")
ax.barh(yr + 0.18, vm, height=0.35, color="C1", label="Δ_MLP15 (Aracılı)")
ax.axvline(0, color="k", lw=0.9)
ax.set_yticks(yr, [x[5] for x in s200["kaynaklar"]], fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("Ortalama Etki [logit('1') − logit('2')]")
ax.set_title("200M MLP15 Aracılık Payı", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="x")

ax = axes[2]
# Koşullu son-blok ayrıştırması (25M vs 200M) + Top-k seyreklik
x_b = np.arange(3)
w_b = 0.2
for idx_m, (sm, c_m, ad_m) in enumerate([(s25, "C0", "25M L7"), (s200, "C1", "200M L15")]):
    if "c_int==B" in sm["blok_ozet"]:
        ax.plot(x_b, sm["blok_ozet"]["c_int==B"], "o-", color=c_m, lw=2.2, label=f"{ad_m} (c_int==B)")
    if "c_int==A" in sm["blok_ozet"]:
        ax.plot(x_b, sm["blok_ozet"]["c_int==A"], "s--", color=c_m, lw=1.6, alpha=0.75, label=f"{ad_m} (c_int==A)")
ax.axhline(0, color="k", lw=1, ls=":")
ax.set_xticks(x_b, ["pre-LastBlock", "post-LastAttn", "post-LastMLP"])
ax.set_ylabel("Ortalama logit('1') − logit('2')")
ax.set_title("Son-Blok Geç Devralma (25M vs 200M)", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.suptitle("Deney N2 — 200M SDCA-Path, MLP15 Aracılığı ve Son-Blok Geç Devralma", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "N2_200m_sdca_path_ve_mlp15.png"), dpi=180, facecolor="white")
print("\nGrafikler kaydedildi: sonuclar/N1_25m_vs_200m_sdca_ve_iptal.png ve sonuclar/N2_200m_sdca_path_ve_mlp15.png")
