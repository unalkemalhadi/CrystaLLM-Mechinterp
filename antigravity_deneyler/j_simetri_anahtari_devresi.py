"""DENEY J: Simetri Anahtarı Devresi ve Gizil Faz Geçişi (Symmetry-Gating Circuit & Latent Phase Transition).
Sıfır uzunluk uyumsuzluğu (zero length mismatch) ile:
  Temiz (Clean):     BaTiO3, Pm-3m_sg (Kübik),      a=8.8800, b=8.8800 -> '_cell_length_c ' ('8' = kopyalama modu)
  Bozulmuş (Corr):   BaTiO3, P4mm_sg  (Tetragonal), a=8.8800, b=8.8800 -> '_cell_length_c ' ('4' = prior modu)
İki prompt tam olarak TEK bir tokenda (sg_pos) farklıdır.
1) Pozisyon x Katman residual patching: simetri bitinin sg_pos'tan son tokene uzay-zaman yolculuğu.
2) Tüm 64 head ve 8 MLP üzerinde component patching (tüm pozisyonlar ve son pozisyon).
3) Embedding interpolasyonu (e_sg = (1 - λ) * e_cubic + λ * e_tetra): gizil faz geçişi (Pm-3m <-> P4mm ve Pm-3m <-> Amm2).
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, kodla, deger_uret

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)

L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
HS = C // H
T2I = tok.token_to_id
id_8, id_4 = T2I["8"], T2I["4"]

clean_p = batio3_prompt("Pm-3m_sg", 8.88, 8.88)
corr_p = batio3_prompt("P4mm_sg", 8.88, 8.88)
clean_ids = kodla(tok, clean_p, device)
corr_ids = kodla(tok, corr_p, device)

assert clean_ids.shape == corr_ids.shape, "Prompt uzunlukları eşit olmalı!"
farklar = (clean_ids[0] != corr_ids[0]).nonzero(as_tuple=True)[0].tolist()
assert len(farklar) == 1, f"Tam 1 fark bekleniyordu, bulunan: {farklar}"
sg_pos = farklar[0]
T = clean_ids.shape[1]
tok_str = tok.tokenize_cif(clean_p)

c_clean = deger_uret(model, tok, clean_p, device)
c_corr = deger_uret(model, tok, corr_p, device)

# Temiz residual ve bileşen çıktılarını yakala
clean_resid = {}   # l=0: wte+wpe (block0 pre), l=1..8: block[l-1] çıkışı
clean_heads = {}   # [L][T, H, HS]
clean_mlps = {}    # [L][T, C]

hooks = [model.transformer.h[0].register_forward_pre_hook(lambda m, i: clean_resid.__setitem__(0, i[0].detach().clone()))]
for l, blok in enumerate(model.transformer.h):
    hooks.append(blok.register_forward_hook(lambda m, i, o, l=l: clean_resid.__setitem__(l + 1, o.detach().clone())))
    hooks.append(blok.attn.c_proj.register_forward_pre_hook(
        lambda m, i, l=l: clean_heads.__setitem__(l, i[0].detach().view(1, T, H, HS)[0].clone())))
    hooks.append(blok.mlp.register_forward_hook(lambda m, i, o, l=l: clean_mlps.__setitem__(l, o[0].detach().clone())))

with torch.no_grad():
    clean_logits, _ = model(clean_ids)
for hk in hooks:
    hk.remove()

with torch.no_grad():
    corr_logits, _ = model(corr_ids)


def metrik(lg):
    s = lg[0, -1, :].detach().cpu()
    p = F.softmax(s, dim=-1)
    return (s[id_8] - s[id_4]).item(), p[id_8].item(), p[id_4].item()


clean_diff, clean_p8, clean_p4 = metrik(clean_logits)
corr_diff, corr_p8, corr_p4 = metrik(corr_logits)
toplam_fark = clean_diff - corr_diff

print("=== DENEY J: SİMETRİ ANAHTARI DEVRESİ VE GİZİL FAZ GEÇİŞİ ===")
print(f"Token uzunluğu T = {T}, tek fark pozisyonu sg_pos = {sg_pos} ('{tok_str[sg_pos]}' vs 'P4mm_sg')")
print(f"Temiz (Pm-3m_sg):  c = {c_clean:<8} | P('8')={clean_p8:.4f}, P('4')={clean_p4:.4f}, logit('8')-logit('4')={clean_diff:+.3f}")
print(f"Bozuk (P4mm_sg):   c = {c_corr:<8} | P('8')={corr_p8:.4f}, P('4')={corr_p4:.4f}, logit('8')-logit('4')={corr_diff:+.3f}\n")

# 1. Pozisyon x Katman Residual Patching (sg_pos .. T-1 arası tüm pozisyonlar)
pos_aralik = list(range(sg_pos, T))
pos_etiket = [f"{p}:" + tok_str[p].replace("\n", "\\n") for p in pos_aralik]
res_rec = np.zeros((L + 1, len(pos_aralik)))

for li in range(L + 1):
    for pi, p in enumerate(pos_aralik):
        def make_hook(layer_idx, pos):
            def pre(mod, inp):
                x = inp[0].clone()
                x[0, pos, :] = clean_resid[layer_idx][0, pos, :]
                return (x,)
            def post(mod, inp, out):
                x = out.clone()
                x[0, pos, :] = clean_resid[layer_idx][0, pos, :]
                return x
            return pre if layer_idx == 0 else post

        if li == 0:
            hk = model.transformer.h[0].register_forward_pre_hook(make_hook(0, p))
        else:
            hk = model.transformer.h[li - 1].register_forward_hook(make_hook(li, p))
        with torch.no_grad():
            lg, _ = model(corr_ids)
        hk.remove()
        d, _, _ = metrik(lg)
        res_rec[li, pi] = (d - corr_diff) / toplam_fark * 100.0

print("--- Bölüm 1: Pozisyon x Katman Residual Patching (Kurtarma % > %15 olanlar) ---")
for li in range(L + 1):
    satir_ad = "emb  " if li == 0 else f"L{li-1}out"
    yuksek = [(pos_etiket[pi], round(res_rec[li, pi], 1)) for pi in range(len(pos_aralik)) if abs(res_rec[li, pi]) > 15]
    if yuksek:
        print(f"  {satir_ad}: {yuksek}")

# 2. Component Patching: 64 Head ve 8 MLP (tüm pozisyonlar vs son pozisyon)
head_rec_all = np.zeros((L, H))
head_rec_last = np.zeros((L, H))
mlp_rec_all = np.zeros(L)
mlp_rec_last = np.zeros(L)

for l in range(L):
    for h in range(H):
        for sadece_son, mat in [(False, head_rec_all), (True, head_rec_last)]:
            def h_hook(mod, inp, l=l, h=h, s=sadece_son):
                x = inp[0].clone()
                xh = x.view(1, T, H, HS)
                if s:
                    xh[0, -1, h, :] = clean_heads[l][-1, h, :]
                else:
                    xh[0, :, h, :] = clean_heads[l][:, h, :]
                return (xh.view(1, T, C),)
            hk = model.transformer.h[l].attn.c_proj.register_forward_pre_hook(h_hook)
            with torch.no_grad():
                lg, _ = model(corr_ids)
            hk.remove()
            d, _, _ = metrik(lg)
            mat[l, h] = (d - corr_diff) / toplam_fark * 100.0

    for sadece_son, arr in [(False, mlp_rec_all), (True, mlp_rec_last)]:
        def m_hook(mod, inp, out, l=l, s=sadece_son):
            x = out.clone()
            if s:
                x[0, -1, :] = clean_mlps[l][-1, :]
            else:
                x[0, :, :] = clean_mlps[l]
            return x
        hk = model.transformer.h[l].mlp.register_forward_hook(m_hook)
        with torch.no_grad():
            lg, _ = model(corr_ids)
        hk.remove()
        d, _, _ = metrik(lg)
        arr[l] = (d - corr_diff) / toplam_fark * 100.0

print("\n--- Bölüm 2: Component Patching (Temiz Pm-3m -> Bozuk P4mm) ---")
top_h_all = sorted(((head_rec_all[l, h], f"{l}.{h}") for l in range(L) for h in range(H)), key=lambda x: -abs(x[0]))[:8]
top_h_last = sorted(((head_rec_last[l, h], f"{l}.{h}") for l in range(L) for h in range(H)), key=lambda x: -abs(x[0]))[:8]
print("Top-8 Head (tüm pozisyonlar): ", [(ad, f"{v:+.1f}%") for v, ad in top_h_all])
print("Top-8 Head (sadece son pos):  ", [(ad, f"{v:+.1f}%") for v, ad in top_h_last])
print("MLP (tüm pozisyonlar) %:      ", [round(float(x), 1) for x in mlp_rec_all])
print("MLP (sadece son pozisyon) %:  ", [round(float(x), 1) for x in mlp_rec_last])

# 3. Gizil Faz Geçişi: sg_pos embedding interpolasyonu
def faz_gecisi_tara(sg1, sg2, n_pts=41):
    id1, id2 = T2I[sg1], T2I[sg2]
    with torch.no_grad():
        e1 = model.transformer.wte.weight[id1].detach().clone()
        e2 = model.transformer.wte.weight[id2].detach().clone()

    lamler = np.linspace(0.0, 1.0, n_pts)
    p8s, p4s, diffs, ents, uretimler = [], [], [], [], {}
    nl = T2I["\n"]

    for lam in lamler:
        e_mix = (1.0 - float(lam)) * e1 + float(lam) * e2

        def wte_hook(mod, inp, out):
            # yalnizca prompt uzunlugundaki sg_pos pozisyonunu degistir
            x = out.clone()
            x[0, sg_pos, :] = e_mix
            return x

        hk = model.transformer.wte.register_forward_hook(wte_hook)
        with torch.no_grad():
            lg, _ = model(clean_ids)
            s = lg[0, -1, :].detach().cpu()
            p = F.softmax(s, dim=-1)
            p8s.append(p[id_8].item())
            p4s.append(p[id_4].item())
            diffs.append((s[id_8] - s[id_4]).item())
            ents.append(-(p * torch.log(p + 1e-12)).sum().item())

            if round(float(lam) * 10, 5).is_integer():
                cur = clean_ids.clone()
                toks = []
                for _ in range(8):
                    g_lg, _ = model(cur)
                    nxt = int(g_lg[0, -1].argmax())
                    if nxt == nl:
                        break
                    toks.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
                uretimler[round(float(lam), 1)] = tok.decode(toks)
        hk.remove()
    return lamler, np.array(p8s), np.array(p4s), np.array(diffs), np.array(ents), uretimler


lam_pt, p8_pt, p4_pt, diff_pt, ent_pt, ur_pt = faz_gecisi_tara("Pm-3m_sg", "P4mm_sg")
lam_pa, p8_pa, p4_pa, diff_pa, ent_pa, ur_pa = faz_gecisi_tara("Pm-3m_sg", "Amm2_sg")

# Kritik nokta ve diklik
slope_pt = np.max(np.abs(np.gradient(p8_pt, lam_pt)))
lam_c_pt = lam_pt[np.argmin(np.abs(diff_pt))]
slope_pa = np.max(np.abs(np.gradient(p8_pa, lam_pa)))
lam_c_pa = lam_pa[np.argmin(np.abs(diff_pa))]

print("\n--- Bölüm 3: Gizil Faz Geçişi (Embedding Interpolation) ---")
print(f"Pm-3m -> P4mm : λ_kritik ≈ {lam_c_pt:.3f} | max |dP('8')/dλ| = {slope_pt:.2f} | max entropi = {ent_pt.max():.2f}")
print("  λ -> üretilen c (Pm-3m -> P4mm):", ur_pt)
print(f"Pm-3m -> Amm2 : λ_kritik ≈ {lam_c_pa:.3f} | max |dP('8')/dλ| = {slope_pa:.2f} | max entropi = {ent_pa.max():.2f}")
print("  λ -> üretilen c (Pm-3m -> Amm2):", ur_pa)

# Görselleştirme
fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))

# Panel 1: Position x Layer residual patching
ax = axes[0]
im = ax.imshow(res_rec, cmap="RdBu_r", vmin=-100, vmax=100, aspect="auto")
ax.set_yticks(range(L + 1), ["emb"] + [f"L{l}" for l in range(L)])
ax.set_xticks(range(len(pos_aralik)), pos_etiket, rotation=60, ha="right", fontsize=7.5)
ax.set_title("Pozisyon × Katman Residual Patching (%)", fontweight="bold")
ax.set_ylabel("Katman Çıkışı"); plt.colorbar(im, ax=ax, fraction=0.046)

# Panel 2: Component Patching (64 head tüm pozisyonlar + MLP sütunu)
ax = axes[1]
comp_mat = np.hstack([head_rec_all, mlp_rec_all[:, None]])
vmax_c = max(np.abs(comp_mat).max(), 20.0)
im2 = ax.imshow(comp_mat, cmap="RdBu_r", vmin=-vmax_c, vmax=vmax_c, aspect="auto")
ax.set_xticks(range(H + 1), [f"H{h}" for h in range(H)] + ["MLP"])
ax.set_yticks(range(L), [f"L{l}" for l in range(L)])
for l in range(L):
    for j in range(H + 1):
        val = comp_mat[l, j]
        if abs(val) > 5:
            ax.text(j, l, f"{val:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(val) > vmax_c * 0.5 else "black")
ax.set_title("Bileşen Patching (Tüm Pozisyonlar, %)", fontweight="bold")
plt.colorbar(im2, ax=ax, fraction=0.046)

# Panel 3: Latent Phase Transition
ax = axes[2]
ax.plot(lam_pt, p8_pt, "o-", color="C0", ms=3.5, lw=2, label="Pm-3m→P4mm: P('8' kopya)")
ax.plot(lam_pt, p4_pt, "s-", color="C1", ms=3.5, lw=2, label="Pm-3m→P4mm: P('4' prior)")
ax.plot(lam_pa, p8_pa, "^--", color="C2", ms=3.5, lw=1.8, label="Pm-3m→Amm2: P('8' kopya)")
ax.axvline(lam_c_pt, color="gray", ls=":", lw=1.2, label=f"λ_c (P4mm) ≈ {lam_c_pt:.2f}")
ax.set_xlabel("İnterpolasyon Katsayısı λ (0 = Pm-3m, 1 = P4mm / Amm2)")
ax.set_ylabel("Olasılık")
ax.set_title("Gizil Faz Geçişi (Latent Phase Transition)", fontweight="bold")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

plt.suptitle("Deney J — BaTiO3 Simetri Anahtarı Devresi ve Gizil Faz Geçişi (a=b=8.8800)", fontsize=13, fontweight="bold")
plt.tight_layout()
kayit_yolu = os.path.join(CIKTI, "J_simetri_anahtari_ve_faz_gecisi.png")
plt.savefig(kayit_yolu, dpi=180, facecolor="white")
print(f"\nGrafik kaydedildi: {kayit_yolu}")
