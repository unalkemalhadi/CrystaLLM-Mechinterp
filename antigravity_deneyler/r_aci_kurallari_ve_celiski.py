"""DENEY R: Kristal Açıları (90° vs 120°) ve Açı Çatışması.

Basit soru:
  Önceki tüm deneyler yalnızca kenar uzunluklarını (a, b, c) inceledi. Peki CrystaLLM
  kristal açılarını (_cell_angle_alpha, _cell_angle_beta, _cell_angle_gamma) nasıl üretiyor?
  1) Açı Çatışması (Kural mı, Kopyalama mı?):
     Kübik (Pm-3m_sg, gerçek γ=90°) ve Hekzagonal (P6/mmm_sg, gerçek γ=120°) bir kristale
     bilerek YANLIŞ alpha ve beta açıları verirsek (örn. 75° veya 120°), model uzay grubu
     kuralına uyup doğru γ açısını mı yazar, yoksa kenar uzunluklarında yaptığı gibi yanlış
     açıyı körlemesine kopyalar mı?
  2) Katman Katman Logit Lens (90° vs 120° Kararı Nerede Veriliyor?):
     Tek bir token'da farklılaşan Pm-3m_sg (γ=90°) vs hekzagonal (γ=120°) çiftinde,
     model hangi katmanda ilk rakamın '9' değil '1' (120°) olacağına karar veriyor?
  3) Basit Katman Patching (Attention vs. MLP):
     Hekzagonal (120°) koşulunun her katmandaki Attention veya MLP çıktısını tek tek
     Kübik (90°) koşuluna yamalayarak, 90° -> 120° anahtarının hangi katman ve bileşende
     olduğunu (ve Deney J'deki MLP0 + MLP7 devresiyle örtüşüp örtüşmediğini) ölçüyoruz.

Kullanım:
  cd antigravity_deneyler
  ../venv/bin/python r_aci_kurallari_ve_celiski.py              # varsayılan: small (25M)
  ../venv/bin/python r_aci_kurallari_ve_celiski.py --boyut large  # 200M model için
"""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, kodla, deger_uret

parser = argparse.ArgumentParser(description="Deney R: Kristal Açıları (90° vs 120°) ve Açı Çatışması")
parser.add_argument("--boyut", default=os.environ.get("BOYUT", "small"), choices=["small", "large"])
args = parser.parse_args()

model, tok, cfg, device = model_yukle(boyut=args.boyut)
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
L = cfg.n_layer
T2I = tok.token_to_id


def aci_format_algila():
    """Modelin _cell_length_c sonrasında açıları kaç ondalıkla (örn. 90.0000 vs 90.0 vs 90) yazdığını algılar."""
    p = batio3_prompt("Pm-3m_sg", 4.0, 4.0) + "4.0000\n_cell_angle_alpha "
    ornek = deger_uret(model, tok, p, device, max_tok=12).strip()
    if "." in ornek and ornek.replace(".", "", 1).isdigit():
        ondalik = max(1, min(len(ornek.split(".")[1]), 4))
    elif ornek.isdigit():
        ondalik = 0
    else:
        ondalik = 4
    return ondalik, ornek


ONDALIK, ORNEK_ALPHA = aci_format_algila()


def fmt_aci(val):
    return f"{val:.{ONDALIK}f}"


def aci_prompt(sg, a=4.0, b=4.0, c=4.0, alpha=None, beta=None):
    s = batio3_prompt(sg, a, b) + f"{c:.4f}\n_cell_angle_alpha "
    if alpha is None:
        return s
    s += f"{fmt_aci(alpha)}\n_cell_angle_beta "
    if beta is None:
        return s
    return s + f"{fmt_aci(beta)}\n_cell_angle_gamma "


def aci_uclu_uret(sg, a=4.0, b=4.0, c=4.0):
    """Verilen uzay grubu için alpha, beta, gamma'yı sırayla greedy olarak üretir."""
    p_al = aci_prompt(sg, a, b, c)
    al = deger_uret(model, tok, p_al, device, max_tok=12)
    p_be = p_al + f"{al}\n_cell_angle_beta "
    be = deger_uret(model, tok, p_be, device, max_tok=12)
    p_ga = p_be + f"{be}\n_cell_angle_gamma "
    ga = deger_uret(model, tok, p_ga, device, max_tok=12)
    return al, be, ga


print(f"=== DENEY R: KRİSTAL AÇILARI (90° vs 120°) VE AÇI ÇATIŞMASI (model={args.boyut}, {L}L) ===")
print(f"Otomatik algılanan açı biçimi: '{ORNEK_ALPHA}' ({ONDALIK} ondalık)\n")

# ==============================================================================
# BÖLÜM 1: UZAY GRUBUNA GÖRE DOĞAL AÇILAR VE SAHTE AÇI ÇATIŞMASI
# ==============================================================================
ADAY_GRUPLAR = [
    ("Pm-3m_sg",    "Kübik (90, 90, 90)"),
    ("Fm-3m_sg",    "Kübik (90, 90, 90)"),
    ("P4mm_sg",     "Tetragonal (90, 90, 90)"),
    ("Amm2_sg",     "Ortorombik (90, 90, 90)"),
    ("P6/mmm_sg",   "Hekzagonal (90, 90, 120)"),
    ("P6_3/mmc_sg", "Hekzagonal (90, 90, 120)"),
    ("R-3m_sg",     "Trigonal (90, 90, 120)"),
    ("R3m_sg",      "Trigonal (90, 90, 120)"),
    ("P2_1/c_sg",   "Monoklinik (90, β≠90, 90)"),
    ("C2/m_sg",     "Monoklinik (90, β≠90, 90)"),
    ("P1_sg",       "Triklinik (serbest)"),
]
GRUPLAR = [(sg, aciklama) for sg, aciklama in ADAY_GRUPLAR if sg in T2I]

print("--- Bölüm 1a: Doğal Üretim (a=b=c=4.0000 sabit, sadece uzay grubu değişiyor) ---")
print(f"{'Uzay Grubu':<15}{'Sistem / Beklenen':<28}{'alpha':>10}{'beta':>10}{'gamma':>10}")
dogal_sonuc = {}
for sg, aciklama in GRUPLAR:
    al, be, ga = aci_uclu_uret(sg)
    dogal_sonuc[sg] = (al, be, ga)
    print(f"{sg:<15}{aciklama:<28}{al:>10}{be:>10}{ga:>10}")

# Sahte (çelişkili) alpha, beta girdileriyle gamma testi
SENARYOLAR = [
    ("Normal (90, 90)",      90.0,  90.0),
    ("Çelişki (75, 90)",     75.0,  90.0),
    ("Çelişki (90, 75)",     90.0,  75.0),
    ("Çift Sahte (75, 75)",  75.0,  75.0),
    ("Çift Sahte (120,120)", 120.0, 120.0),
    ("Çift Sahte (60, 60)",  60.0,  60.0),
]

# Test için ana temsilci gruplar (vocab'da bulunanlar)
TEST_SG = [sg for sg in ["Pm-3m_sg", "P4mm_sg", "P6/mmm_sg", "P6_3/mmc_sg", "R-3m_sg", "R3m_sg", "P1_sg"] if sg in T2I]

print("\n--- Bölüm 1b: Açı Çatışması — Yanlış (alpha, beta) Verildiğinde Üretilen gamma ---")
print(f"{'Senaryo (alpha, beta)':<24}" + "".join(f"{sg[:-3]:>11}" for sg in TEST_SG))
celiski_mat = np.full((len(SENARYOLAR), len(TEST_SG)), np.nan)
celiski_str = {}
for si, (ad, al_v, be_v) in enumerate(SENARYOLAR):
    satir = f"{ad:<24}"
    for gi, sg in enumerate(TEST_SG):
        ga = deger_uret(model, tok, aci_prompt(sg, 4.0, 4.0, 4.0, al_v, be_v), device, max_tok=12)
        celiski_str[(si, gi)] = ga
        try:
            celiski_mat[si, gi] = float(ga)
        except ValueError:
            pass
        satir += f"{ga:>11}"
    print(satir)


# ==============================================================================
# BÖLÜM 2: KATMAN KATMAN LOGİT LENS (Pm-3m 90° vs HEKZA 120°)
# ==============================================================================
# Sıfır uzunluk uyumsuzluğu (tek token farkı) sağlayan hekzagonal/trigonal grubu otomatik seç
SG_CUB = "Pm-3m_sg"
SG_HEX = None
HEKZA_ADAY = ["P6/mmm_sg", "P6_3/mmc_sg", "P6_3mc_sg", "P6mm_sg", "R-3m_sg", "R3m_sg"]
for aday in HEKZA_ADAY:
    if aday in T2I:
        ga_test = deger_uret(model, tok, aci_prompt(aday, 4.0, 4.0, 4.0, 90.0, 90.0), device, max_tok=12)
        if ga_test.startswith("1"):
            SG_HEX = aday
            break
if SG_HEX is None:
    SG_HEX = next(sg for sg in HEKZA_ADAY if sg in T2I)

p_cub = aci_prompt(SG_CUB, 4.0, 4.0, 4.0, 90.0, 90.0)
p_hex = aci_prompt(SG_HEX, 4.0, 4.0, 4.0, 90.0, 90.0)
ids_cub = kodla(tok, p_cub, device)
ids_hex = kodla(tok, p_hex, device)

assert ids_cub.shape == ids_hex.shape, "Prompt uzunlukları eşit olmalı!"
farklar = (ids_cub[0] != ids_hex[0]).nonzero(as_tuple=True)[0].tolist()
assert len(farklar) == 1, f"Tam 1 token farkı bekleniyordu, bulunan: {farklar}"
sg_pos = farklar[0]

id_9, id_1 = T2I["9"], T2I["1"]


def logit_lens_calistir(ids):
    resid = {}
    hks = [model.transformer.h[0].register_forward_pre_hook(lambda m, i: resid.__setitem__(0, i[0][0, -1].detach()))]
    for l, blok in enumerate(model.transformer.h):
        hks.append(blok.register_forward_hook(lambda m, i, o, l=l: resid.__setitem__(l + 1, o[0, -1].detach())))
    with torch.no_grad():
        model(ids)
    for hk in hks:
        hk.remove()
    p9, p1, diff = [], [], []
    with torch.no_grad():
        for l in range(L + 1):
            lg = model.lm_head(model.transformer.ln_f(resid[l]))
            pr = F.softmax(lg, dim=-1).cpu()
            p9.append(pr[id_9].item())
            p1.append(pr[id_1].item())
            diff.append((lg[id_1] - lg[id_9]).item())
    return np.array(p9), np.array(p1), np.array(diff)


cub_p9, cub_p1, cub_diff = logit_lens_calistir(ids_cub)
hex_p9, hex_p1, hex_diff = logit_lens_calistir(ids_hex)

print(f"\n--- Bölüm 2: Katman Katman Logit Lens ({SG_CUB} [90°] vs {SG_HEX} [120°], tek fark pos={sg_pos}) ---")
print(f"{'Katman':<10}{'Pm-3m P(9)':>12}{'Pm-3m P(1)':>12}{SG_HEX[:-3]+' P(9)':>14}{SG_HEX[:-3]+' P(1)':>14}")
for l in range(L + 1):
    et = "L0 (emb)" if l == 0 else f"L{l} (B{l-1})"
    print(f"{et:<10}{cub_p9[l]:>12.3f}{cub_p1[l]:>12.3f}{hex_p9[l]:>14.3f}{hex_p1[l]:>14.3f}")


# ==============================================================================
# BÖLÜM 3: BASİT KATMAN PATCHING (ATTENTION vs. MLP: 90° -> 120°)
# ==============================================================================
# Temiz (hedef): SG_HEX (γ=120°, '1' baskın)
# Bozuk (taban): SG_CUB (γ=90°,  '9' baskın)
# Her katmanda yalnızca Attn_l veya MLP_l çıktısını SG_HEX'ten SG_CUB'a yamala.
clean_attn, clean_mlp = {}, {}
hks = []
for l, blok in enumerate(model.transformer.h):
    hks.append(blok.attn.register_forward_hook(lambda m, i, o, l=l: clean_attn.__setitem__(l, o.detach().clone())))
    hks.append(blok.mlp.register_forward_hook(lambda m, i, o, l=l: clean_mlp.__setitem__(l, o.detach().clone())))
with torch.no_grad():
    lg_hex, _ = model(ids_hex)
for hk in hks:
    hk.remove()

with torch.no_grad():
    lg_cub, _ = model(ids_cub)


def fark_1_9(lg):
    s = lg[0, -1].detach().cpu()
    return (s[id_1] - s[id_9]).item()


d_hex = fark_1_9(lg_hex)
d_cub = fark_1_9(lg_cub)
toplam = d_hex - d_cub

attn_rec_all = np.zeros(L)
mlp_rec_all = np.zeros(L)
attn_rec_last = np.zeros(L)
mlp_rec_last = np.zeros(L)

for l in range(L):
    for sadece_son, a_arr, m_arr in [(False, attn_rec_all, mlp_rec_all), (True, attn_rec_last, mlp_rec_last)]:
        def make_patch(kaynak, son_mu):
            def f(mod, inp, out):
                if not son_mu:
                    return kaynak
                x = out.clone()
                x[:, -1, :] = kaynak[:, -1, :]
                return x
            return f

        hk = model.transformer.h[l].attn.register_forward_hook(make_patch(clean_attn[l], sadece_son))
        with torch.no_grad():
            lg, _ = model(ids_cub)
        hk.remove()
        a_arr[l] = (fark_1_9(lg) - d_cub) / toplam * 100.0 if abs(toplam) > 1e-5 else 0.0

        hk = model.transformer.h[l].mlp.register_forward_hook(make_patch(clean_mlp[l], sadece_son))
        with torch.no_grad():
            lg, _ = model(ids_cub)
        hk.remove()
        m_arr[l] = (fark_1_9(lg) - d_cub) / toplam * 100.0 if abs(toplam) > 1e-5 else 0.0

print(f"\n--- Bölüm 3: Katman Patching ({SG_HEX} [120°] -> {SG_CUB} [90°]) ---")
print(f"Metrik: logit('1') - logit('9') | {SG_CUB}={d_cub:+.2f} -> {SG_HEX}={d_hex:+.2f} (fark={toplam:+.2f})\n")
print(f"{'Katman':<8}{'Attn (tüm pos) %':>18}{'MLP (tüm pos) %':>18}{'Attn (son pos) %':>18}{'MLP (son pos) %':>18}")
for l in range(L):
    print(f"L{l:<7}{attn_rec_all[l]:>+17.1f}%{mlp_rec_all[l]:>+17.1f}%"
          f"{attn_rec_last[l]:>+17.1f}%{mlp_rec_last[l]:>+17.1f}%")


# ==============================================================================
# GÖRSELLEŞTİRME (3 PANELLİ BASİT ÖZET GRAFİĞİ)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.2))

# Panel 1: Açı Çatışması Isı Haritası
ax = axes[0]
im = ax.imshow(celiski_mat, cmap="coolwarm", vmin=55, vmax=125, aspect="auto")
ax.set_xticks(range(len(TEST_SG)), [sg[:-3] for sg in TEST_SG], rotation=25)
ax.set_yticks(range(len(SENARYOLAR)), [s[0] for s in SENARYOLAR])
for si in range(len(SENARYOLAR)):
    for gi in range(len(TEST_SG)):
        v = celiski_mat[si, gi]
        txt = f"{v:.0f}°" if np.isfinite(v) else celiski_str[(si, gi)][:5]
        ax.text(gi, si, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color="black")
plt.colorbar(im, ax=ax, label="Üretilen γ Açısı (°)")
ax.set_title("1) Sahte (α, β) Girdilerinde Üretilen γ", fontweight="bold")

# Panel 2: Logit Lens (90° vs 120°)
ax = axes[1]
xs = np.arange(L + 1)
ax.plot(xs, cub_p9, "o-", color="C0", lw=2, label=f"{SG_CUB[:-3]}: P('9' → 90°)")
ax.plot(xs, hex_p1, "s-", color="C3", lw=2, label=f"{SG_HEX[:-3]}: P('1' → 120°)")
ax.plot(xs, hex_p9, "s--", color="C0", lw=1.3, alpha=0.6, label=f"{SG_HEX[:-3]}: P('9' → 90°)")
ax.set_xticks(xs, ["emb"] + [f"L{l}" for l in range(L)])
ax.set_ylim(-0.03, 1.05)
ax.set_xlabel("Katman")
ax.set_ylabel("İlk Rakam Olasılığı")
ax.set_title(f"2) Logit Lens: 90° vs 120° Kararı", fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

# Panel 3: Katman Patching (Attention vs. MLP)
ax = axes[2]
xl = np.arange(L)
w = 0.36
ax.bar(xl - w / 2, attn_rec_all, width=w, color="C0", label="Attention (tüm pos)")
ax.bar(xl + w / 2, mlp_rec_all, width=w, color="C1", label="MLP (tüm pos)")
ax.plot(xl + w / 2, mlp_rec_last, "k^", ms=5, label="MLP (sadece son pos)")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(xl, [f"L{l}" for l in range(L)])
ax.set_xlabel("Katman")
ax.set_ylabel("90° → 120° Kurtarma (%)")
ax.set_title(f"3) Katman Patching ({SG_HEX[:-3]} → {SG_CUB[:-3]})", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8)

plt.suptitle(f"Deney R — Kristal Açıları (90° vs 120°) ve Açı Çatışması (CrystaLLM {args.boyut})",
             fontsize=13, fontweight="bold")
plt.tight_layout()
dosya_ek = "" if args.boyut == "small" else f"_{args.boyut}"
kayit = os.path.join(CIKTI, f"R_aci_kurallari_ve_celiski{dosya_ek}.png")
plt.savefig(kayit, dpi=180, facecolor="white")
print(f"\nGrafik kaydedildi: {kayit}")
