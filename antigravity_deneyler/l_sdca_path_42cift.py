"""DENEY L: 42 Çift Üzerinde SDCA-Path (Source-Decomposed Causal Attribution to Downstream Neurons).
BaTiO3 Pm-3m_sg, a=A.1357, b=B.2468 (A != B in 3..9, N=42 çift):
  1) K1 (tam sayı) ve K2 (1. ondalık) için tüm 42 çift üzerinde toplu (batched) SDCA + SDCA-Path.
  2) Sönümleme İndeksi (Cancellation Index, CI) ve Halat Çekme Skoru (Tug-of-War, ToW):
     Standart zero-ablation, attention ağırlıkları ve DLA ile karşılaştırma.
  3) Asimetrik Kaynak-Alan Müdahalesi (Asymmetric Source-Field Ablation) ile
     gizli halat çekme başlıkları {5.1, 5.7} üzerinde kesin nedensel doğrulama.
  4) Uçtan uca (Head <- Alan) -> (MLP7 Nöron) yönlü devre haritası (SDCA-Path).
"""
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from ortak import model_yukle, batio3_prompt
from sdca_motor import ALANLAR, alan_maskeleri, ciftler_hazirla, batched_sdca_path

t0 = time.time()
model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)

SG = "Pm-3m_sg"
L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
HS = C // H
T2I = tok.token_to_id
CIFTLER = [(A, B) for A in range(3, 10) for B in range(3, 10) if A != B]
B = len(CIFTLER)

# 1. K1 ve K2 tensörlerini hazırla
ids_k1_all, m_k1 = ciftler_hazirla(tok, lambda a, b: batio3_prompt(SG, float(a), float(b)), CIFTLER, device)
with torch.no_grad():
    lg_k1, _ = model(ids_k1_all)
c_int_all = [tok.decode([tid]) for tid in lg_k1[:, -1, :].argmax(dim=-1).cpu().tolist()]

gecerli_idx = [i for i, (c, (A_val, B_val)) in enumerate(zip(c_int_all, CIFTLER)) if c in (str(A_val), str(B_val))]
CIFTLER_VAL = [CIFTLER[i] for i in gecerli_idx]
c_int_strs = [c_int_all[i] for i in gecerli_idx]
ids_k1 = ids_k1_all[gecerli_idx]
B = len(CIFTLER_VAL)

is_hybrid = np.array([c == str(B_val) for c, (_, B_val) in zip(c_int_strs, CIFTLER_VAL)])
is_a_int = np.array([c == str(A_val) for c, (A_val, _) in zip(c_int_strs, CIFTLER_VAL)])

k2_list = [tok.encode(tok.tokenize_cif(batio3_prompt(SG, float(f"{A}.1357"), float(f"{B}.2468")) + c + "."))
           for (A, B), c in zip(CIFTLER_VAL, c_int_strs)]
assert len({len(x) for x in k2_list}) == 1
ids_k2 = torch.tensor(k2_list, dtype=torch.long, device=device)
m_k2 = alan_maskeleri(tok, ids_k2[0].cpu())

print("=== DENEY L: GEÇERLİ ÇİFTLER ÜZERİNDE SDCA-PATH ===")
print(f"Geçerli çift: {B}/{len(CIFTLER)} | Hibrit (c_int==B): {is_hybrid.sum()} | c_int==A: {is_a_int.sum()}")

# 2. K1 ve K2 üzerinde Batched SDCA-Path
pos_k1 = [T2I[str(B_val)] for _, B_val in CIFTLER_VAL]  # pozitif = b lehine
neg_k1 = [T2I[str(A_val)] for A_val, _ in CIFTLER_VAL]
res_k1 = batched_sdca_path(
    model, tok, cfg, device, ids_k1, m_k1, pos_k1, neg_k1,
    gruplar={"all": np.ones(B, dtype=bool), "hibrit": is_hybrid, "c_int_A": is_a_int},
    collect_mlp7=True,
)

pos_k2 = [T2I["1"]] * B  # pozitif = '1' (a lehine), negatif = '2' (b lehine)
neg_k2 = [T2I["2"]] * B
res_k2 = batched_sdca_path(
    model, tok, cfg, device, ids_k2, m_k2, pos_k2, neg_k2,
    gruplar={"all": np.ones(B, dtype=bool), "hibrit": is_hybrid, "c_int_A": is_a_int},
    collect_mlp7=True,
)
print(f"Additivity max hata -> K1: {res_k1['max_hata']:.2e} | K2: {res_k2['max_hata']:.2e}")
print(f"Batched SDCA-Path süresi: {time.time() - t0:.1f} s\n")

# 3. K2 Sönümleme İndeksi (Cancellation Index) ve Taban Çizgisi Karşılaştırması
i_a, i_b = ALANLAR.index("cell_a"), ALANLAR.index("cell_b")
d_out_all = res_k2["delta_out"].mean(axis=0)          # [L, H, 6]
d_za_all = res_k2["delta_za"].mean(axis=0)            # [L, H]
d_out_hib = res_k2["delta_out"][is_hybrid].mean(axis=0)
d_za_hib = res_k2["delta_za"][is_hybrid].mean(axis=0)
d_mlp7_hib = res_k2["delta_mlp7_sum"][is_hybrid].mean(axis=0)
att_hib = res_k2["att_field"][is_hybrid].mean(axis=0)
hdla_hib = res_k2["head_dla"][is_hybrid].mean(axis=0)

S_tot_all = np.abs(d_out_all).sum(axis=-1)
CI_all = 1.0 - np.abs(d_za_all) / (S_tot_all + 1e-6)
S_tot_hib = np.abs(d_out_hib).sum(axis=-1)
CI_hib = 1.0 - np.abs(d_za_hib) / (S_tot_hib + 1e-6)

kayitlar = []
for l in range(L):
    for h in range(H):
        da, db = d_out_hib[l, h, i_a], d_out_hib[l, h, i_b]
        tow = min(abs(da), abs(db)) if (da * db < 0) else 0.0
        kayitlar.append((S_tot_hib[l, h], l, h, d_za_hib[l, h], da, db, CI_hib[l, h], tow,
                         d_mlp7_hib[l, h, i_a], d_mlp7_hib[l, h, i_b],
                         att_hib[l, h, i_a], att_hib[l, h, i_b], hdla_hib[l, h]))
kayitlar.sort(reverse=True)

r_za_s = pearsonr(np.abs(d_za_all).flatten(), S_tot_all.flatten()).statistic
top8_ci_gt70 = sum(1 for row in kayitlar[:8] if row[6] > 0.70)
print(f"--- Bölüm 1: K2 Sönümleme İndeksi (CI) — Hibrit Çiftler (n={is_hybrid.sum()}) ve Tüm Çiftler (n=42) ---")
print(f"42 çift ortalamasında |Δ_ZA| vs S_total korelasyonu: r = {r_za_s:.3f} | Top-8 başlıkta CI > 0.70 sayısı: {top8_ci_gt70}/8")
print(f"{'Head':<6}{'S_tot':>7}{'|Δ_ZA|':>8}{'CI':>7}{'Δ(cell_a)':>11}{'Δ(cell_b)':>11}{'ToW':>7}{'Attn_a':>8}{'Attn_b':>8}{'HeadDLA':>9}")
for s_t, l, h, dza, da, db, ci, tow, ma, mb, aa, ab, hd in kayitlar[:10]:
    print(f"{l}.{h:<4}{s_t:>7.2f}{abs(dza):>8.2f}{ci:>7.2f}{da:>+11.2f}{db:>+11.2f}{tow:>7.2f}{aa:>8.2f}{ab:>8.2f}{hd:>+9.2f}")

# K1 için de özet Top-8 (head, alan)
d_k1_all = res_k1["delta_out"].mean(axis=0)
k1_top = sorted(((abs(d_k1_all[l, h, g]), d_k1_all[l, h, g], f"{l}.{h}", ALANLAR[g])
                 for l in range(L) for h in range(H) for g in range(len(ALANLAR))), reverse=True)[:8]
print("\nK1 (Tam Sayı Kararı, 42 çift ort., pozitif = b lehine) Top-8 (Head <- Alan):")
print("  " + ", ".join(f"{hd}<-{al}: {val:+.2f}" for _, val, hd, al in k1_top))

# 4. Kesin Nedensel Doğrulama: {5.1, 5.7} Asimetrik Kaynak-Alan Müdahalesi (n=23 Hibrit Çift)
print(f"\n--- Bölüm 2: {{5.1, 5.7}} Asimetrik Kaynak-Alan Müdahalesi (n={is_hybrid.sum()} Hibrit Çift) ---")
hib_ids = ids_k2[is_hybrid]
Bh = hib_ids.shape[0]
z_full_5 = res_k2["z_full"][5][is_hybrid].to(device)        # [Bh, H, HS]
z_a_5 = res_k2["z_alan"]["cell_a"][5][is_hybrid]            # [Bh, H, HS]
z_b_5 = res_k2["z_alan"]["cell_b"][5][is_hybrid]            # [Bh, H, HS]
id_1, id_2 = T2I["1"], T2I["2"]


def asimetrik_test(head_ve_vektorler):
    """head_ve_vektorler: [(head_idx, vec [Bh, HS]), ...] çıkarılır."""
    def pre_hook(mod, inp):
        x = inp[0].clone()
        xh = x.view(Bh, -1, H, HS)
        for h_idx, v in head_ve_vektorler:
            xh[:, -1, h_idx, :] = xh[:, -1, h_idx, :] - v
        return (xh.view(Bh, -1, C),)

    hk = model.transformer.h[5].attn.c_proj.register_forward_pre_hook(pre_hook) if head_ve_vektorler else None
    with torch.no_grad():
        lg, _ = model(hib_ids)
    if hk:
        hk.remove()
    s = lg[:, -1, :].detach().cpu()
    p = F.softmax(s, dim=-1)
    diff = (s[:, id_1] - s[:, id_2]).numpy()
    p1 = p[:, id_1].numpy()
    p2 = p[:, id_2].numpy()
    flip2 = (diff < 0).mean() * 100.0
    return diff.mean(), p1.mean(), p2.mean(), flip2


kosullar = [
    ("1) Baseline (müdahale yok)", []),
    ("2) {5.1, 5.7} Tam Zero-Ablation", [(1, z_full_5[:, 1, :]), (7, z_full_5[:, 7, :])]),
    ("3) {5.1, 5.7} YALNIZCA cell_a çıkar", [(1, z_a_5[:, 1, :]), (7, z_a_5[:, 7, :])]),
    ("4) {5.1, 5.7} YALNIZCA cell_b çıkar", [(1, z_b_5[:, 1, :]), (7, z_b_5[:, 7, :])]),
    ("5) Tekil 5.1 Tam Zero-Ablation", [(1, z_full_5[:, 1, :])]),
    ("6) Tekil 5.1 YALNIZCA cell_a çıkar", [(1, z_a_5[:, 1, :])]),
    ("7) Tekil 5.1 YALNIZCA cell_b çıkar", [(1, z_b_5[:, 1, :])]),
    ("8) Tekil 5.7 Tam Zero-Ablation", [(7, z_full_5[:, 7, :])]),
    ("9) Tekil 5.7 YALNIZCA cell_a çıkar", [(7, z_a_5[:, 7, :])]),
    ("10) Tekil 5.7 YALNIZCA cell_b çıkar", [(7, z_b_5[:, 7, :])]),
]
asim_sonuc = {}
print(f"{'Koşul':<38}{'Ort logit(1-2)':>16}{'P(1)':>9}{'P(2)':>9}{'2ye Dönen':>12}")
for ad, hv in kosullar:
    dm, p1m, p2m, fl = asimetrik_test(hv)
    asim_sonuc[ad] = (dm, p1m, p2m, fl)
    print(f"{ad:<38}{dm:>+16.3f}{p1m:>9.3f}{p2m:>9.3f}{fl:>11.1f}%")

# 5. SDCA-Path: (Head <- Alan) -> (MLP7 Nöron) Haritası (Hibrit Çiftler, K2)
print(f"\n--- Bölüm 3: SDCA-Path ((Head <- Alan) -> MLP7 Nöronu, Hibrit n={is_hybrid.sum()}) ---")
base_ndla_hib = res_k2["base_neuron_dla"][is_hybrid].mean(axis=0)  # [2048]
top_pos_n = np.argsort(-base_ndla_hib)[:10].tolist()
top_neg_n = np.argsort(base_ndla_hib)[:6].tolist()
sec_noronlar = top_pos_n + top_neg_n

# En güçlü 10 (Head, Alan) kaynağı
kaynak_list = []
for l in range(L):
    for h in range(H):
        for gi, g in enumerate(ALANLAR):
            val = d_out_hib[l, h, gi]
            kaynak_list.append((abs(val), val, l, h, gi, f"{l}.{h}←{g}"))
kaynak_list.sort(reverse=True)
top_kaynak = kaynak_list[:10]

gn_hib = res_k2["group_neurons"]["hibrit"]  # [L, H, 6, 2048]
path_mat = np.zeros((len(top_kaynak), len(sec_noronlar)))
print("Kaynakların Toplam Çıktı Etkisi vs MLP7 Aracılı Payı:")
for ri, (_, val, l, h, gi, ad) in enumerate(top_kaynak):
    m_tot = d_mlp7_hib[l, h, gi]
    oran = (m_tot / val * 100.0) if abs(val) > 0.1 else 0.0
    print(f"  {ad:<16}: Δ_out = {val:+6.2f} | Δ_MLP7 = {m_tot:+6.2f} ({oran:5.1f}% MLP7 aracılı)")
    for ci_n, nid in enumerate(sec_noronlar):
        path_mat[ri, ci_n] = gn_hib[l, h, gi, nid]

print("\nÖrnek Nöron Yönlendirmeleri (n1296='1'-yazıcı, n530='2'-yazıcı):")
for _, _, l, h, gi, ad in top_kaynak[:8]:
    v1296 = gn_hib[l, h, gi, 1296]
    v1080 = gn_hib[l, h, gi, 1080]
    v530 = gn_hib[l, h, gi, 530]
    v1413 = gn_hib[l, h, gi, 1413]
    print(f"  {ad:<16} -> n1296: {v1296:+5.2f}, n1080: {v1080:+5.2f} | n530: {v530:+5.2f}, n1413: {v1413:+5.2f}")

# 6. Görselleştirme L1: 42 çift S_total vs |Δ_ZA|, cell_a vs cell_b ve {5.1, 5.7} Asimetrik Ablasyon
fig, axes = plt.subplots(1, 3, figsize=(21, 5.8))

# Panel 1: S_total vs |Δ_ZA| (Zero-Ablation Blind Spot)
ax = axes[0]
xs_za = np.abs(d_za_all).flatten()
ys_st = S_tot_all.flatten()
cs_ci = CI_all.flatten()
lim = max(xs_za.max(), ys_st.max()) * 1.08
ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.6, label="İptal yok (|Δ_ZA| = S_total)")
sc = ax.scatter(xs_za, ys_st, c=cs_ci, cmap="viridis", vmin=0, vmax=1, s=55, edgecolor="k", alpha=0.9)
plt.colorbar(sc, ax=ax, fraction=0.046, label="Sönümleme İndeksi (CI)")
for l in range(L):
    for h in range(H):
        if S_tot_all[l, h] > 2.2:
            ax.annotate(f"{l}.{h}", (abs(d_za_all[l, h]), S_tot_all[l, h]),
                        fontsize=8.5, fontweight="bold", xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("|Δ_ZA| (Standart Tam-Head Zero-Ablation)")
ax.set_ylabel("S_total = ∑_g |Δ_g| (SDCA Toplam Kaynak Aktivitesi)")
ax.set_title("Zero-Ablation Kör Noktası (42 Çift Ort.)", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel 2: Δ(cell_a) vs Δ(cell_b) (K2 hibrit)
ax = axes[1]
da_f, db_f = d_out_hib[:, :, i_a].flatten(), d_out_hib[:, :, i_b].flatten()
ax.axhline(0, color="gray", lw=0.9, ls="--"); ax.axvline(0, color="gray", lw=0.9, ls="--")
ax.scatter(da_f, db_f, c=CI_hib.flatten(), cmap="viridis", vmin=0, vmax=1, s=55, edgecolor="k", alpha=0.9)
for l in range(L):
    for h in range(H):
        if max(abs(d_out_hib[l, h, i_a]), abs(d_out_hib[l, h, i_b])) > 1.0:
            ax.annotate(f"{l}.{h}", (d_out_hib[l, h, i_a], d_out_hib[l, h, i_b]),
                        fontsize=8.5, fontweight="bold", xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("Δ(cell_a)  [+ = a lehine]")
ax.set_ylabel("Δ(cell_b)  [- = b lehine]")
ax.set_title(f"K2 Kaynak Yarışı: cell_a vs cell_b (Hibrit n={is_hybrid.sum()})", fontweight="bold")
ax.grid(alpha=0.3)

# Panel 3: {5.1, 5.7} Asimetrik Müdahale
ax = axes[2]
k_labels = ["Baseline", "{5.1,5.7}\nTam ZA", "{5.1,5.7}\nSadece cell_a\nçıkar", "{5.1,5.7}\nSadece cell_b\nçıkar"]
k_keys = [kosullar[0][0], kosullar[1][0], kosullar[2][0], kosullar[3][0]]
vals_d = [asim_sonuc[k][0] for k in k_keys]
vals_fl = [asim_sonuc[k][3] for k in k_keys]
colors = ["gray", "C7", "C3", "C0"]
bars = ax.bar(range(4), vals_d, color=colors, edgecolor="k", width=0.58)
ax.axhline(0, color="k", lw=1, ls="--")
for i, (b_bar, dv, flv) in enumerate(zip(bars, vals_d, vals_fl)):
    y_off = 0.25 if dv >= 0 else -0.85
    ax.text(i, dv + y_off, f"{dv:+.2f}\n('2':{flv:.0f}%)", ha="center", va="bottom" if dv >= 0 else "top", fontsize=8.5, fontweight="bold")
ax.set_xticks(range(4), k_labels, fontsize=9)
ax.set_ylim(min(vals_d) - 2.5, max(vals_d) + 2.5)
ax.set_ylabel("Ortalama logit('1') − logit('2')")
ax.set_title("{5.1, 5.7} Asimetrik Kaynak-Alan Müdahalesi", fontweight="bold")
ax.grid(alpha=0.3, axis="y")

plt.suptitle("Deney L1 — 42 Çiftte SDCA, Sönümleme İndeksi ve Gizli Halat Çekme Başlıkları", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "L1_sdca_42cift_ve_iptal.png"), dpi=180, facecolor="white")

# 7. Görselleştirme L2: SDCA-Path Heatmap ve MLP7 Aracılık Oranları
fig, axes = plt.subplots(1, 2, figsize=(20, 6.5), gridspec_kw={"width_ratios": [1.5, 1.0]})

ax = axes[0]
vmax_p = max(np.abs(path_mat).max(), 0.5)
im = ax.imshow(path_mat, cmap="RdBu", vmin=-vmax_p, vmax=vmax_p, aspect="auto")
ax.axvline(len(top_pos_n) - 0.5, color="k", lw=2, ls="--")
ax.set_yticks(range(len(top_kaynak)), [x[5] for x in top_kaynak], fontsize=9.5, fontweight="bold")
n_etiket = [f"n{nid}(+)" for nid in top_pos_n] + [f"n{nid}(-)" for nid in top_neg_n]
ax.set_xticks(range(len(sec_noronlar)), n_etiket, rotation=45, ha="right", fontsize=8.5)
for ri in range(path_mat.shape[0]):
    for ci_n in range(path_mat.shape[1]):
        v = path_mat[ri, ci_n]
        if abs(v) > 0.25:
            ax.text(ci_n, ri, f"{v:+.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if abs(v) > vmax_p * 0.55 else "black")
plt.colorbar(im, ax=ax, fraction=0.035, label="SDCA-Path Etkisi [logit('1') − logit('2')]")
ax.set_title("SDCA-Path: (Head ← Alan) → MLP7 Nöronu (Hibrit Ort.)", fontweight="bold")

ax = axes[1]
y_r = np.arange(len(top_kaynak))
v_out = [x[1] for x in top_kaynak]
v_mlp = [d_mlp7_hib[x[2], x[3], x[4]] for x in top_kaynak]
ax.barh(y_r - 0.18, v_out, height=0.35, color="C0", label="Toplam Çıktı Etkisi (Δ_out)")
ax.barh(y_r + 0.18, v_mlp, height=0.35, color="C1", label="MLP7 Aracılı Etki (Δ_MLP7)")
ax.axvline(0, color="k", lw=0.9)
ax.set_yticks(y_r, [x[5] for x in top_kaynak], fontsize=9.5)
ax.invert_yaxis()
ax.set_xlabel("Ortalama Etki [logit('1') − logit('2')]")
ax.set_title("MLP7 Aracılık Payı (Mediation Share)", fontweight="bold")
ax.legend(fontsize=8.5); ax.grid(alpha=0.3, axis="x")

plt.suptitle("Deney L2 — Uçtan Uca SDCA → MLP7 Nöron Devre Haritası (BaTiO3 Pm-3m_sg, K2)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "L2_sdca_mlp7_devre_haritasi.png"), dpi=180, facecolor="white")
print("\nGrafikler kaydedildi: sonuclar/L1_sdca_42cift_ve_iptal.png ve sonuclar/L2_sdca_mlp7_devre_haritasi.png")
