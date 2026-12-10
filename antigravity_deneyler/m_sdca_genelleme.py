"""DENEY M: Bileşikler Arası SDCA Genellemesi ve Simetri-Anahtarı SDCA
(Cross-Compound Circuit Universality & Symmetry-Gating SDCA).

1) 3 farklı kristal ailesi (BaTiO3 Pm-3m_sg perovskit, NaCl Fm-3m_sg kaya tuzu, Si Fd-3m_sg elmas kübik)
   üzerinde K2 için 42 çelişkili çiftte SDCA ve {5.1, 5.7} Asimetrik Kaynak-Alan Müdahalesi.
   Devre evrenselliği (circuit universality): bileşikler arası (64 x 2) (cell_a, cell_b) SDCA vektör korelasyonu.
2) Deney J simetri-anahtarı prompt'ları (BaTiO3 a=b=8.8800, Pm-3m_sg vs P4mm_sg) üzerinde
   6 alanlı SDCA: uzay grubu alanını (sg) hangi head'ler okuyor?
"""
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from ortak import model_yukle, kafes_prompt, batio3_prompt
from sdca_motor import ALANLAR, alan_maskeleri, ciftler_hazirla, batched_sdca_path

t0 = time.time()
model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)

L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
HS = C // H
T2I = tok.token_to_id
CIFTLER = [(A, B) for A in range(3, 10) for B in range(3, 10) if A != B]
BILESIKLER = [
    ("BaTiO3", "Ba1Ti1O3", "BaTiO3", "Pm-3m_sg"),
    ("NaCl", "Na4Cl4", "NaCl", "Fm-3m_sg"),
    ("Si", "Si8", "Si", "Fd-3m_sg"),
]

i_a, i_b, i_sg = ALANLAR.index("cell_a"), ALANLAR.index("cell_b"), ALANLAR.index("sg")
id_1, id_2 = T2I["1"], T2I["2"]
kilit_headler = [(5, 0), (5, 6), (5, 1), (5, 7), (5, 4), (4, 3)]

print("=== DENEY M — BÖLÜM 1: BİLEŞİKLER ARASI SDCA GENELLEMESİ ===")
bilesik_sonuc = {}

for ad, data_ad, formul, sg in BILESIKLER:
    ids_k1, _ = ciftler_hazirla(
        tok, lambda a, b, da=data_ad, fm=formul, s=sg: kafes_prompt(da, fm, s, a, b), CIFTLER, device
    )
    with torch.no_grad():
        lg_k1, _ = model(ids_k1)
    c_strs = [tok.decode([tid]) for tid in lg_k1[:, -1, :].argmax(dim=-1).cpu().tolist()]

    gecerli = [(i, c, A, B) for i, (c, (A, B)) in enumerate(zip(c_strs, CIFTLER)) if c in (str(A), str(B))]
    k2_list = [tok.encode(tok.tokenize_cif(kafes_prompt(data_ad, formul, sg, f"{A}.1357", f"{B}.2468") + c + "."))
               for _, c, A, B in gecerli]
    assert len({len(x) for x in k2_list}) == 1
    ids_k2 = torch.tensor(k2_list, dtype=torch.long, device=device)
    m_k2 = alan_maskeleri(tok, ids_k2[0].cpu())
    is_hib = np.array([c == str(B) for _, c, _, B in gecerli])
    Bv = len(gecerli)

    res = batched_sdca_path(
        model, tok, cfg, device, ids_k2, m_k2, [id_1] * Bv, [id_2] * Bv, collect_mlp7=False
    )
    # Hibrit alt küme varsa onun ortalamasını al, yine tüm geçerli çiftleri de sakla
    d_all = res["delta_out"].mean(axis=0)        # [L, H, 6]
    d_hib = res["delta_out"][is_hib].mean(axis=0) if is_hib.sum() > 0 else d_all
    dza_hib = res["delta_za"][is_hib].mean(axis=0) if is_hib.sum() > 0 else res["delta_za"].mean(axis=0)

    # {5.1, 5.7} Asimetrik müdahale (hibrit çiftler üzerinde)
    hib_ids = ids_k2[is_hib]
    Bh = hib_ids.shape[0]
    zf5 = res["z_full"][5][is_hib].to(device)
    za5 = res["z_alan"]["cell_a"][5][is_hib]
    zb5 = res["z_alan"]["cell_b"][5][is_hib]

    def run_asim(hv):
        def ph(mod, inp):
            x = inp[0].clone()
            xh = x.view(Bh, -1, H, HS)
            for h_idx, v in hv:
                xh[:, -1, h_idx, :] = xh[:, -1, h_idx, :] - v
            return (xh.view(Bh, -1, C),)
        hk = model.transformer.h[5].attn.c_proj.register_forward_pre_hook(ph) if hv else None
        with torch.no_grad():
            lg, _ = model(hib_ids)
        if hk:
            hk.remove()
        s = lg[:, -1, :].detach().cpu()
        diff = (s[:, id_1] - s[:, id_2]).numpy()
        return float(diff.mean()), float((diff < 0).mean() * 100.0)

    asim = {
        "Base": run_asim([]),
        "ZA": run_asim([(1, zf5[:, 1, :]), (7, zf5[:, 7, :])]),
        "-cell_a": run_asim([(1, za5[:, 1, :]), (7, za5[:, 7, :])]),
        "-cell_b": run_asim([(1, zb5[:, 1, :]), (7, zb5[:, 7, :])]),
    }

    bilesik_sonuc[ad] = {"d_all": d_all, "d_hib": d_hib, "dza_hib": dza_hib, "asim": asim,
                         "n_val": Bv, "n_hib": int(is_hib.sum()), "max_hata": res["max_hata"]}

    print(f"\n[{ad} {sg}] Geçerli: {Bv}/42 | Hibrit: {is_hib.sum()} | Additivity hata: {res['max_hata']:.2e}")
    top6 = sorted(((abs(d_hib[l, h, g]), d_hib[l, h, g], f"{l}.{h}<-{ALANLAR[g]}")
                   for l in range(L) for h in range(H) for g in range(len(ALANLAR))), reverse=True)[:6]
    print("  Top-6 (Head<-Alan):", ", ".join(f"{nm}: {v:+.2f}" for _, v, nm in top6))
    print("  Kilit headler (Hibrit): " + " | ".join(
        f"{l}.{h}(a:{d_hib[l,h,i_a]:+.2f}, b:{d_hib[l,h,i_b]:+.2f}, ZA:{dza_hib[l,h]:+.2f})"
        for l, h in kilit_headler
    ))
    print("  {5.1,5.7} Asimetrik:", " | ".join(f"{k}: {v[0]:+.2f} ('2':{v[1]:.0f}%)" for k, v in asim.items()))

print("\n--- Devre Evrenselliği (64x2 [cell_a, cell_b] SDCA vektör korelasyonu) ---")
for n1, n2 in [("BaTiO3", "NaCl"), ("BaTiO3", "Si"), ("NaCl", "Si")]:
    v1_all = bilesik_sonuc[n1]["d_all"][:, :, [i_a, i_b]].flatten()
    v2_all = bilesik_sonuc[n2]["d_all"][:, :, [i_a, i_b]].flatten()
    v1_hib = bilesik_sonuc[n1]["d_hib"][:, :, [i_a, i_b]].flatten()
    v2_hib = bilesik_sonuc[n2]["d_hib"][:, :, [i_a, i_b]].flatten()
    rp_a = pearsonr(v1_all, v2_all).statistic
    rs_a = spearmanr(v1_all, v2_all).statistic
    rp_h = pearsonr(v1_hib, v2_hib).statistic
    print(f"  {n1:<7} vs {n2:<7} -> Tüm çiftler r={rp_a:.3f} (ρ={rs_a:.3f}) | Hibrit r={rp_h:.3f}")

# ==============================================================================
# BÖLÜM 2: SİMETRİ-ANAHTARI PROMPT'LARI ÜZERİNDE SDCA (Deney J, a=b=8.8800)
# ==============================================================================
p_cub = batio3_prompt("Pm-3m_sg", 8.88, 8.88)
p_tet = batio3_prompt("P4mm_sg", 8.88, 8.88)
ids_sym = torch.tensor([
    tok.encode(tok.tokenize_cif(p_cub)),
    tok.encode(tok.tokenize_cif(p_tet)),
], dtype=torch.long, device=device)
m_sym = alan_maskeleri(tok, ids_sym[0].cpu())
id_8, id_4 = T2I["8"], T2I["4"]

res_sym = batched_sdca_path(
    model, tok, cfg, device, ids_sym, m_sym, [id_8, id_8], [id_4, id_4], collect_mlp7=False
)
print(f"\n=== DENEY M — BÖLÜM 2: SİMETRİ-ANAHTARI SDCA (BaTiO3 a=b=8.8800, metrik logit('8')-logit('4')) ===")
print(f"Additivity hata: {res_sym['max_hata']:.2e} | Toplam süre: {time.time() - t0:.1f} s")

for idx_s, mod_ad in [(0, "Pm-3m_sg (Kopyalama modu, c=8.8800)"), (1, "P4mm_sg (Prior modu, c=4.6002)")]:
    ds = res_sym["delta_out"][idx_s]  # [L, H, 6]
    top_sg = sorted(((abs(ds[l, h, i_sg]), ds[l, h, i_sg], f"{l}.{h}") for l in range(L) for h in range(H)), reverse=True)[:6]
    top_all = sorted(((abs(ds[l, h, g]), ds[l, h, g], f"{l}.{h}<-{ALANLAR[g]}")
                      for l in range(L) for h in range(H) for g in range(len(ALANLAR))), reverse=True)[:8]
    print(f"\n{mod_ad} | baseline = {res_sym['base_metric'][idx_s]:+.3f}")
    print("  Top-8 (Head<-Alan):", ", ".join(f"{nm}: {v:+.2f}" for _, v, nm in top_all))
    print("  Top-6 Δ(sg) head  :", ", ".join(f"{nm}: {v:+.2f}" for _, v, nm in top_sg))

# ==============================================================================
# GÖRSELLEŞTİRME
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))

# Panel 1: Kilit head'lerin Δ(cell_a) ve Δ(cell_b) değerleri 3 bileşikte
ax = axes[0]
xk = np.arange(len(kilit_headler))
w = 0.25
renk_b = [("BaTiO3", "C0"), ("NaCl", "C1"), ("Si", "C2")]
for bi, (bad, rk) in enumerate(renk_b):
    dh = bilesik_sonuc[bad]["d_hib"]
    va = [dh[l, h, i_a] for l, h in kilit_headler]
    vb = [dh[l, h, i_b] for l, h in kilit_headler]
    ax.bar(xk + (bi - 1) * w, va, width=w, color=rk, alpha=0.85, label=f"{bad}: Δ(cell_a)")
    ax.bar(xk + (bi - 1) * w, vb, width=w, color=rk, alpha=0.38, edgecolor=rk, hatch="//", label=f"{bad}: Δ(cell_b)")
ax.axhline(0, color="k", lw=0.9)
ax.set_xticks(xk, [f"H{l}.{h}" for l, h in kilit_headler], fontweight="bold")
ax.set_ylabel("SDCA Etkisi [logit('1') − logit('2')]")
ax.set_title("Bileşikler Arası Devre Evrenselliği (Hibrit)", fontweight="bold")
ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3, axis="y")

# Panel 2: {5.1, 5.7} Asimetrik müdahale 3 bileşikte
ax = axes[1]
kos_list = ["Base", "ZA", "-cell_a", "-cell_b"]
xk2 = np.arange(len(kos_list))
for bi, (bad, rk) in enumerate(renk_b):
    vals = [bilesik_sonuc[bad]["asim"][k][0] for k in kos_list]
    ax.bar(xk2 + (bi - 1) * w, vals, width=w, color=rk, edgecolor="k", label=bad)
ax.axhline(0, color="k", lw=1, ls="--")
ax.set_xticks(xk2, ["Baseline", "{5.1,5.7}\nTam ZA", "{5.1,5.7}\n-cell_a", "{5.1,5.7}\n-cell_b"])
ax.set_ylabel("Ortalama logit('1') − logit('2')")
ax.set_title("{5.1, 5.7} Asimetrik Müdahale (3 Bileşik)", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

# Panel 3: Simetri-anahtarı Δ(sg) ısı haritası (Pm-3m vs P4mm farkı veya Pm-3m)
ax = axes[2]
ds_cub_sg = res_sym["delta_out"][0, :, :, i_sg]
ds_tet_sg = res_sym["delta_out"][1, :, :, i_sg]
vmax_s = max(np.abs(ds_cub_sg).max(), np.abs(ds_tet_sg).max(), 0.5)
# İki durumu yan yana değil, Pm-3m Δ(sg) gösterip en büyük head'leri yazalım (veya farkı)
im = ax.imshow(ds_cub_sg, cmap="RdBu", vmin=-vmax_s, vmax=vmax_s)
ax.set_xticks(range(H)); ax.set_yticks(range(L))
ax.set_xlabel("Head"); ax.set_ylabel("Katman (Layer)")
for l in range(L):
    for h in range(H):
        if abs(ds_cub_sg[l, h]) > 0.35:
            ax.text(h, l, f"{ds_cub_sg[l, h]:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(ds_cub_sg[l, h]) > vmax_s * 0.55 else "black")
plt.colorbar(im, ax=ax, fraction=0.046, label="Δ(sg) [logit('8') − logit('4')]")
ax.set_title("BaTiO3 Simetri SDCA: Δ(sg) (Pm-3m_sg, a=b=8.88)", fontweight="bold")

plt.suptitle("Deney M — SDCA Genellemesi (BaTiO3, NaCl, Si) ve Simetri-Anahtarı SDCA", fontsize=13, fontweight="bold")
plt.tight_layout()
kayit_yolu = os.path.join(CIKTI, "M_sdca_genelleme.png")
plt.savefig(kayit_yolu, dpi=180, facecolor="white")
print(f"\nGrafik kaydedildi: {kayit_yolu}")
