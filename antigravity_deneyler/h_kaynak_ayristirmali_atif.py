"""DENEY H: Kaynak Ayrıştırmalı Nedensel Atıf (Source-Decomposed Causal Attribution, SDCA).
Yapılandırılmış CIF formatında her attention head'in c_proj öncesi çıktısı (pre-projection output),
anlamsal kaynak alanları (semantic source fields) boyunca doğrusal olarak ayrışır:
  z_{l,h}^(g)[-1] = (att_{l,h}[-1, :] * 1_g) @ V_{l,h}
c_proj bias'ı olmadığı için, z_{l,h}^(g)[-1] vektörünü c_proj pre-hook ile çıkarmak,
yalnızca g alanından (formula, props, sg, cell_a, cell_b, cell_c) o head üzerinden akan bilginin
tüm doğrusal olmayan (nonlinear) alt akış etkilerini yakalayan tam cerrahi ablasyonudur.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, kodla

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)

L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
HS = C // H
T2I = tok.token_to_id
ALANLAR = ["formula", "props", "sg", "cell_a", "cell_b", "cell_c"]


def alan_maskeleri(ids):
    """Token dizisini 6 ayrık anlamsal kaynak alanına böler."""
    t = ids[0].tolist()
    T = len(t)
    i_loop = t.index(T2I["loop_"])
    i_sg = t.index(T2I["_symmetry_space_group_name_H-M"])
    i_a = t.index(T2I["_cell_length_a"])
    i_b = t.index(T2I["_cell_length_b"])
    i_c = t.index(T2I["_cell_length_c"])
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


def kaynak_vektorleri_yakala(ids):
    """Tek forward pass ile her katman/head/alan için z_g[-1] vektörlerini hesaplar ve doğrular."""
    att_cache, v_cache, z_full_cache = {}, {}, {}
    hooks = []

    def make_attn_pre(l):
        def f(mod, inp):
            x = inp[0]
            B, T, _ = x.shape
            q, k, v = mod.c_attn(x).split(C, dim=2)
            q = q.view(B, T, H, HS).transpose(1, 2)
            k = k.view(B, T, H, HS).transpose(1, 2)
            v = v.view(B, T, H, HS).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / (HS ** 0.5)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            att = F.softmax(att.masked_fill(mask, float("-inf")), dim=-1)
            att_cache[l] = att[0, :, -1, :].detach().cpu()  # [H, T]
            v_cache[l] = v[0].detach().cpu()                 # [H, T, HS]
        return f

    def make_cproj_pre(l):
        def f(mod, inp):
            z = inp[0][0, -1, :].detach().cpu().view(H, HS)  # [H, HS]
            z_full_cache[l] = z
        return f

    for l, blok in enumerate(model.transformer.h):
        hooks.append(blok.attn.register_forward_pre_hook(make_attn_pre(l)))
        hooks.append(blok.attn.c_proj.register_forward_pre_hook(make_cproj_pre(l)))

    with torch.no_grad():
        logits, _ = model(ids)

    for hk in hooks:
        hk.remove()

    maskeler = alan_maskeleri(ids)
    z_alan = {g: {} for g in ALANLAR}
    max_hata = 0.0
    for l in range(L):
        toplam_z = torch.zeros(H, HS)
        for g in ALANLAR:
            m = maskeler[g].float().unsqueeze(0)  # [1, T]
            att_g = att_cache[l] * m              # [H, T]
            # z_g[h] = sum_t att_g[h, t] * v[h, t]
            z_g = torch.einsum("ht,htd->hd", att_g, v_cache[l])
            z_alan[g][l] = z_g.to(device)
            toplam_z += z_g
        hata = (toplam_z - z_full_cache[l]).abs().max().item()
        max_hata = max(max_hata, hata)

    assert max_hata < 1e-4, f"Additivity sanity check başarısız! max_hata={max_hata}"
    return logits[0, -1, :].detach().cpu(), z_alan, z_full_cache, max_hata


def mudahele_metrigi(ids, katman, head, cikarilacak_vec, iyi_id, kotu_id):
    """Belirtilen (katman, head) pre-c_proj vektöründen cikarilacak_vec çıkarılır."""
    def pre_hook(mod, inp):
        x = inp[0].clone()
        x_h = x.view(1, -1, H, HS)
        x_h[0, -1, head, :] = x_h[0, -1, head, :] - cikarilacak_vec
        return (x_h.view(1, -1, C),)

    hk = model.transformer.h[katman].attn.c_proj.register_forward_pre_hook(pre_hook)
    with torch.no_grad():
        logits, _ = model(ids)
    hk.remove()
    lg = logits[0, -1, :].detach().cpu()
    return (lg[iyi_id] - lg[kotu_id]).item()


SG = "Pm-3m_sg"
a_s, b_s = "3.1357", "6.2468"
taban_prompt = batio3_prompt(SG, float(a_s), float(b_s))
with torch.no_grad():
    c_tam = tok.decode([int(model(kodla(tok, taban_prompt, device))[0][0, -1].argmax())])

noktalar = {
    "K1_tamsayi": (taban_prompt, "6", "3"),
    "K2_ondalik": (taban_prompt + c_tam + ".", "1", "2"),
}

print(f"=== DENEY H: KAYNAK AYRIŞTIRMALI NEDENSEL ATIF (SDCA) ===")
print(f"Girdi: BaTiO3 {SG}, a={a_s}, b={b_s} -> K1 ilk rakam='{c_tam}'\n")

sonuclar_delta = {}
temel_metrikler = {}

for ad, (metin, iyi, kotu) in noktalar.items():
    ids = kodla(tok, metin, device)
    iyi_id, kotu_id = T2I[iyi], T2I[kotu]
    base_lg, z_alan, z_full, max_hata = kaynak_vektorleri_yakala(ids)
    temel = (base_lg[iyi_id] - base_lg[kotu_id]).item()
    temel_metrikler[ad] = (temel, iyi, kotu)

    delta = np.zeros((L, H, len(ALANLAR)))
    for l in range(L):
        for h in range(H):
            for gi, g in enumerate(ALANLAR):
                yeni = mudahele_metrigi(ids, l, h, z_alan[g][l][h], iyi_id, kotu_id)
                # Pozitif delta: g kaynağını çıkarmak kazanan logit farkını DÜŞÜRÜYOR -> g kaynağı kazananı DESTEKLİYOR
                delta[l, h, gi] = temel - yeni

    sonuclar_delta[ad] = delta
    print(f"--- {ad}: metrik logit('{iyi}') - logit('{kotu}') = {temel:+.3f} | Additivity max hata = {max_hata:.2e} ---")

    # En güçlü (head, alan) etkileri
    kayitlar = []
    for l in range(L):
        for h in range(H):
            for gi, g in enumerate(ALANLAR):
                kayitlar.append((delta[l, h, gi], f"{l}.{h}", g))
    kayitlar.sort(key=lambda x: -abs(x[0]))
    print("Top-10 (Head, Kaynak Alanı) nedensel etki (Δ = temel - ablasyon):")
    for val, head_ad, alan_ad in kayitlar[:10]:
        yon_str = f"'{iyi}' lehine" if val > 0 else f"'{kotu}' lehine"
        print(f"  Head {head_ad:<4} <- {alan_ad:<8} : Δ = {val:+.3f} ({yon_str})")

    # Alan bazında toplam mutlak ve net etki
    print("Alan bazında toplam net ve |mutlak| etki:")
    for gi, g in enumerate(ALANLAR):
        mat = delta[:, :, gi]
        print(f"  {g:<8}: Net = {mat.sum():+7.3f} | Toplam |Δ| = {np.abs(mat).sum():7.3f} | Max |Δ| = {np.abs(mat).max():.3f}")

    # Tug-of-war (halat çekme) ve saf kaynak başlıkları
    i_a, i_b = ALANLAR.index("cell_a"), ALANLAR.index("cell_b")
    tug = []
    for l in range(L):
        for h in range(H):
            da, db = delta[l, h, i_a], delta[l, h, i_b]
            if da * db < 0 and min(abs(da), abs(db)) > 0.15:
                tug.append((min(abs(da), abs(db)), f"{l}.{h}", da, db))
    tug.sort(reverse=True)
    print("Halat çekme (Tug-of-war) head'leri (cell_a ve cell_b zıt yönlerde):")
    if tug:
        for _, head_ad, da, db in tug[:6]:
            print(f"  Head {head_ad:<4}: Δ(cell_a) = {da:+.3f}, Δ(cell_b) = {db:+.3f}")
    else:
        print("  (Eşik >0.15 için bulunamadı)")

    # Tam head sıfırlama vs alan toplamı (nonlinearity kontrolü)
    top_heads = sorted({(abs(delta[l, h]).sum(), l, h) for l in range(L) for h in range(H)}, reverse=True)[:5]
    print("Top-5 head için Doğrusalsızlık (Nonlinearity) Kontrolü (Tüm Head Ablasyonu vs ∑_g Δ_g):")
    for _, l, h in top_heads:
        tam_yeni = mudahele_metrigi(ids, l, h, z_full[l][h].to(device), iyi_id, kotu_id)
        tam_delta = temel - tam_yeni
        sum_delta = delta[l, h].sum()
        print(f"  Head {l}.{h}: Tam ablasyon Δ = {tam_delta:+.3f} | ∑_g Δ_g = {sum_delta:+.3f} | Etkileşim farkı = {tam_delta - sum_delta:+.3f}")
    print()

# Görselleştirme: 2 satır (K1, K2) x 4 sütun (cell_a, cell_b, sg, scatter cell_a vs cell_b)
fig, axes = plt.subplots(2, 4, figsize=(21, 9))
i_a, i_b, i_sg = ALANLAR.index("cell_a"), ALANLAR.index("cell_b"), ALANLAR.index("sg")

for r, (ad, _) in enumerate(noktalar.items()):
    delta = sonuclar_delta[ad]
    temel, iyi, kotu = temel_metrikler[ad]
    vmax = max(np.abs(delta[:, :, [i_a, i_b, i_sg]]).max(), 0.5)

    for c_idx, (alan_idx, baslik) in enumerate([
        (i_a, f"{ad}: Δ(cell_a) [{iyi} vs {kotu}]"),
        (i_b, f"{ad}: Δ(cell_b) [{iyi} vs {kotu}]"),
        (i_sg, f"{ad}: Δ(sg) [{iyi} vs {kotu}]"),
    ]):
        ax = axes[r, c_idx]
        im = ax.imshow(delta[:, :, alan_idx], cmap="RdBu", vmin=-vmax, vmax=vmax)
        ax.set_title(baslik, fontsize=10, fontweight="bold")
        ax.set_xlabel("Head"); ax.set_ylabel("Katman (Layer)")
        ax.set_xticks(range(H)); ax.set_yticks(range(L))
        plt.colorbar(im, ax=ax, fraction=0.046)

    # 4. sütun: Scatter Δ(cell_a) vs Δ(cell_b)
    ax_s = axes[r, 3]
    da_flat = delta[:, :, i_a].flatten()
    db_flat = delta[:, :, i_b].flatten()
    ax_s.axhline(0, color="gray", lw=0.8, ls="--")
    ax_s.axvline(0, color="gray", lw=0.8, ls="--")
    ax_s.scatter(da_flat, db_flat, c=delta[:, :, i_sg].flatten(), cmap="coolwarm", s=45, edgecolor="k", alpha=0.85)
    for l in range(L):
        for h in range(H):
            if max(abs(delta[l, h, i_a]), abs(delta[l, h, i_b])) > vmax * 0.25:
                ax_s.annotate(f"{l}.{h}", (delta[l, h, i_a], delta[l, h, i_b]), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax_s.set_xlabel("Δ(cell_a)"); ax_s.set_ylabel("Δ(cell_b)")
    ax_s.set_title(f"{ad}: cell_a vs cell_b (renk = Δsg)", fontsize=10, fontweight="bold")
    ax_s.grid(alpha=0.3)

plt.suptitle(f"Deney H — Kaynak Ayrıştırmalı Nedensel Atıf (SDCA) | BaTiO3 {SG} (a={a_s}, b={b_s})", fontsize=13, fontweight="bold")
plt.tight_layout()
kayit_yolu = os.path.join(CIKTI, "H_kaynak_ayristirmali_atif.png")
plt.savefig(kayit_yolu, dpi=180, facecolor="white")
print(f"Grafik kaydedildi: {kayit_yolu}")
