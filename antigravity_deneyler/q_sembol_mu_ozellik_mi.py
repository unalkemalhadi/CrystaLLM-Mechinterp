"""DENEY Q: İsim mi, Sayılar mı? (Kimyasal Sembol vs. Atomik Özellik Tablosu Çatışması).

Basit soru:
  CrystaLLM bir kristalin kafes sabitini (_cell_length_a) tahmin ederken, prompt'taki
  atomik yarıçap / iyonik yarıçap / elektronegatiflik SAYILARINI gerçekten okuyup fiziksel
  bir hesap mı yapıyor, yoksa element İSİMLERİNDEN (Li, Na, Ba, K...) ezberleyip sayıları
  görmezden mi geliyor?

3 basit bölüm:
  1) 2x2 Sahte Kimlik (Counterfactual Chemistry Swap):
     Küçük kafesli kristal A ile büyük kafesli kristal B'nin isimlerini ve sayılarını çaprazla:
       - (İsim A, Sayı A) -> a_AA
       - (İsim A, Sayı B) -> a_AB  (A'nın adı ama B'nin fiziksel sayıları!)
       - (İsim B, Sayı A) -> a_BA  (B'nin adı ama A'nın fiziksel sayıları!)
       - (İsim B, Sayı B) -> a_BB
     Sayı Ağırlığı Skoru = (a_AB - a_AA) / (a_BB - a_AA):
       0.0 -> Model sadece element ismine bakıyor (ezber)
       1.0 -> Model sadece tablodaki sayılara bakıyor (fiziksel hesap)
     Ayrıca 2 örnek çiftte 3 ipucu ayrıştırılır: data_formül başlığı vs. tablo sembolü vs. sayılar.
  2) Tek Sütun Taraması (Single-Column Sweep):
     Na4Cl4 (ve Ba1Ti1O3) içinde element isimlerini sabit tutup YALNIZCA tek bir fiziksel
     sütunu (atomik yarıçap, iyonik yarıçap veya elektronegatiflik) kademeli değiştirince
     üretilen _cell_length_a ne kadar ve hangi yönde kayıyor?
  3) Katman Katman Dikkat Payı (Attention Share):
     _cell_length_a tahmin edilirken her katman ortalama ne kadar dikkatini
     element sembollerine, fiziksel sayılara, formül başlığına ve uzay grubuna veriyor?

Kullanım:
  cd antigravity_deneyler
  ../venv/bin/python q_sembol_mu_ozellik_mi.py              # varsayılan: small (25M)
  ../venv/bin/python q_sembol_mu_ozellik_mi.py --boyut large  # 200M model için
"""
import argparse
import os
import re
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pymatgen.core import Composition
from crystallm._utils import get_atomic_props_block_for_formula
from ortak import model_yukle, kodla, deger_uret, IcDurum

parser = argparse.ArgumentParser(description="Deney Q: İsim mi, Sayılar mı?")
parser.add_argument("--boyut", default=os.environ.get("BOYUT", "small"), choices=["small", "large"])
args = parser.parse_args()

model, tok, cfg, device = model_yukle(boyut=args.boyut)
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
L = cfg.n_layer


def sayi(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def props_cozumle(formul):
    """Formül için resmi data_ad, başlık satırları ve [(sembol, en_str, r_str, ir_str), ...] döndürür."""
    comp = Composition(formul)
    data_ad = comp.formula.replace(" ", "")
    ham = get_atomic_props_block_for_formula(data_ad)
    temiz = re.sub(r"^[ \t]+|[ \t]+$", "", ham, flags=re.MULTILINE)
    baslik, satirlar = [], []
    for line in temiz.splitlines():
        if not line.strip():
            continue
        m = re.match(r"^([A-Z][a-z]?)\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)$", line.strip())
        if m:
            satirlar.append((m.group(1), m.group(2), m.group(3), m.group(4)))
        else:
            baslik.append(line)
    return data_ad, baslik, satirlar


def prompt_kur(data_ad, baslik, atom_satirlari, sg):
    govde = "\n".join(f"{sym} {en} {rad} {irad}" for sym, en, rad, irad in atom_satirlari)
    props = "\n".join(baslik) + "\n" + govde
    return f"data_{data_ad}\n{props}\n_symmetry_space_group_name_H-M {sg}\n_cell_length_a "


def a_tahmin(prompt):
    s = deger_uret(model, tok, prompt, device, max_tok=10)
    return sayi(s), s


# ==============================================================================
# BÖLÜM 1: 2x2 SAHTE KİMLİK (COUNTERFACTUAL CHEMISTRY SWAP)
# ==============================================================================
CIFTLER = [
    ("Li4F4",  "K4I4",   "Fm-3m_sg", "Kaya tuzu"),
    ("Na4F4",  "Rb4Cl4", "Fm-3m_sg", "Kaya tuzu"),
    ("Mg4O4",  "Ba4O4",  "Fm-3m_sg", "Kaya tuzu"),
    ("CaTiO3", "BaZrO3", "Pm-3m_sg", "Perovskit"),
    ("MgTiO3", "BaSnO3", "Pm-3m_sg", "Perovskit"),
    ("LaAlO3", "BaHfO3", "Pm-3m_sg", "Perovskit"),
]

print(f"=== DENEY Q: İSİM Mİ, SAYILAR MI? (model={args.boyut}, {L}L, {cfg.n_head}H) ===\n")
print("--- Bölüm 1: 2x2 Sahte Kimlik (İsim vs. Fiziksel Sayılar Takası) ---")
print("Sayı Skoru: 0.0 = sadece element isminden ezber | 1.0 = sadece fiziksel sayılardan hesap\n")
print(f"{'Çift (A -> B)':<18}{'a_AA':>8}{'a_AB(A+numB)':>14}{'a_BA(B+numA)':>14}{'a_BB':>8}"
      f"{'Skor(A->B)':>12}{'Skor(B->A)':>12}{'Ort.Skor':>10}")

takas_sonuc = []
for fA, fB, sg, aile in CIFTLER:
    dA, bA, sA = props_cozumle(fA)
    dB, bB, sB = props_cozumle(fB)
    assert len(sA) == len(sB), f"Atom satır sayıları eşit değil: {fA} ({len(sA)}) vs {fB} ({len(sB)})"

    s_A_numB = [(sA[i][0], sB[i][1], sB[i][2], sB[i][3]) for i in range(len(sA))]
    s_B_numA = [(sB[i][0], sA[i][1], sA[i][2], sA[i][3]) for i in range(len(sB))]

    a_AA, _ = a_tahmin(prompt_kur(dA, bA, sA, sg))
    a_AB, _ = a_tahmin(prompt_kur(dA, bA, s_A_numB, sg))
    a_BA, _ = a_tahmin(prompt_kur(dB, bB, s_B_numA, sg))
    a_BB, _ = a_tahmin(prompt_kur(dB, bB, sB, sg))

    fark = a_BB - a_AA
    if np.isfinite(fark) and abs(fark) > 1e-4:
        sk_ab = (a_AB - a_AA) / fark
        sk_ba = (a_BB - a_BA) / fark
        sk_ort = 0.5 * (sk_ab + sk_ba)
    else:
        sk_ab = sk_ba = sk_ort = np.nan

    takas_sonuc.append({
        "etiket": f"{fA}↔{fB}", "aile": aile,
        "a_AA": a_AA, "a_AB": a_AB, "a_BA": a_BA, "a_BB": a_BB,
        "sk_ab": sk_ab, "sk_ba": sk_ba, "sk_ort": sk_ort,
    })
    print(f"{fA + ' -> ' + fB:<18}{a_AA:>8.3f}{a_AB:>14.3f}{a_BA:>14.3f}{a_BB:>8.3f}"
          f"{sk_ab:>12.2f}{sk_ba:>12.2f}{sk_ort:>10.2f}")

gecerli_sk = [x["sk_ort"] for x in takas_sonuc if np.isfinite(x["sk_ort"])]
if gecerli_sk:
    print(f"\nGenel Ortalama Sayı Ağırlığı Skoru: {np.mean(gecerli_sk):.3f} "
          f"(İsim Ağırlığı ≈ {1.0 - np.mean(gecerli_sk):.3f})")

# 3 İpucu Ayrıştırması: data_formül vs. tablo element sembolü vs. fiziksel sayılar
print("\n--- Bölüm 1b: 3 İpucu Ayrıştırması (data_Başlık vs. Tablo Sembolü vs. Fiziksel Sayılar) ---")
for fA, fB, sg in [("Li4F4", "K4I4", "Fm-3m_sg"), ("CaTiO3", "BaZrO3", "Pm-3m_sg")]:
    dA, bA, sA = props_cozumle(fA)
    dB, bB, sB = props_cozumle(fB)
    s_symB_numA = [(sB[i][0], sA[i][1], sA[i][2], sA[i][3]) for i in range(len(sA))]
    s_symA_numB = [(sA[i][0], sB[i][1], sB[i][2], sB[i][3]) for i in range(len(sA))]

    a_base, _ = a_tahmin(prompt_kur(dA, bA, sA, sg))
    a_full, _ = a_tahmin(prompt_kur(dB, bB, sB, sg))
    a_hdr, _ = a_tahmin(prompt_kur(dB, bA, sA, sg))
    a_sym, _ = a_tahmin(prompt_kur(dA, bA, s_symB_numA, sg))
    a_num, _ = a_tahmin(prompt_kur(dA, bA, s_symA_numB, sg))
    a_name, _ = a_tahmin(prompt_kur(dB, bA, s_symB_numA, sg))
    span = a_full - a_base if abs(a_full - a_base) > 1e-4 else np.nan
    print(f"  {fA} ({a_base:.3f} Å) -> {fB} ({a_full:.3f} Å):")
    for ad, val in [
        ("Yalnızca data_... başlığı B", a_hdr),
        ("Yalnızca tablo sembolleri B", a_sym),
        ("Yalnızca fiziksel sayılar B", a_num),
        ("Tüm isimler B (sayılar A)  ", a_name),
    ]:
        oran = (val - a_base) / span * 100.0 if np.isfinite(span) else np.nan
        print(f"    {ad}: a = {val:.3f} Å  (B'ye kayma = {oran:+5.1f}%)")


# ==============================================================================
# BÖLÜM 2: TEK SÜTUN TARAMASI (KATYON ÖZELLİĞİNİ ELLE DEĞİŞTİRME)
# ==============================================================================
print("\n--- Bölüm 2: Tek Sütun Taraması (İsim Sabit, Yalnızca 1 Sayı Sütunu Değişiyor) ---")
sutun_tanimlari = [
    (2, "Atomik Yarıçap (radius)",         np.round(np.linspace(1.00, 2.60, 17), 2), "C0"),
    (3, "İyonik Yarıçap (ionic_radius)",   np.round(np.linspace(0.60, 2.20, 17), 2), "C1"),
    (1, "Elektronegatiflik (EN)",          np.round(np.linspace(0.70, 2.30, 17), 2), "C2"),
]


def tek_sutun_tara(formul, sg):
    d0, b0, s0 = props_cozumle(formul)
    a0, _ = a_tahmin(prompt_kur(d0, b0, s0, sg))
    katyon = s0[0][0]
    sonuclar = {}
    print(f"\n  Kristal: {formul} ({sg}), katyon='{katyon}', temel a = {a0:.4f} Å "
          f"[EN={s0[0][1]}, r={s0[0][2]}, ir={s0[0][3]}]")
    for col_idx, ad, degerler, renk in sutun_tanimlari:
        as_list = []
        for v in degerler:
            yeni_satir = list(s0)
            r0 = list(yeni_satir[0])
            r0[col_idx] = f"{v:.2f}"
            yeni_satir[0] = tuple(r0)
            av, _ = a_tahmin(prompt_kur(d0, b0, yeni_satir, sg))
            as_list.append(av)
        arr = np.array(as_list, dtype=float)
        mask = np.isfinite(arr)
        rho = spearmanr(degerler[mask], arr[mask]).statistic if mask.sum() >= 5 else np.nan
        aralik = (np.nanmax(arr) - np.nanmin(arr)) if mask.any() else np.nan
        orig_v = float(s0[0][col_idx])
        sonuclar[ad] = (degerler, arr, orig_v, rho, aralik, renk)
        if mask.any():
            print(f"    {ad:<32}: aralık = [{np.nanmin(arr):.3f}, {np.nanmax(arr):.3f}] Å "
                  f"(genişlik {aralik:.3f} Å) | Spearman ρ = {rho:+.3f}")
        else:
            print(f"    {ad:<32}: geçerli sayısal çıktı yok")
    return a0, katyon, sonuclar


na_base, na_katyon, na_tarama = tek_sutun_tara("Na4Cl4", "Fm-3m_sg")
bto_base, bto_katyon, bto_tarama = tek_sutun_tara("BaTiO3", "Pm-3m_sg")


# ==============================================================================
# BÖLÜM 3: KATMAN KATMAN DİKKAT PAYI (SEMBOL vs. SAYILAR vs. FORMÜL vs. SG)
# ==============================================================================
print("\n--- Bölüm 3: Katman Katman Dikkat Payı (_cell_length_a Son Pozisyonunda) ---")
KATEGORILER = ["formula", "semboller", "sayilar", "uzay_grubu", "diger_yapi"]
KAT_ETIKET = {
    "formula": "Formül (data_...)",
    "semboller": "Element Sembolleri",
    "sayilar": "Fiziksel Sayılar",
    "uzay_grubu": "Uzay Grubu",
    "diger_yapi": "CIF Etiket/Boşluk",
}


def token_kategorileri(prompt):
    toks = tok.tokenize_cif(prompt)
    i_loop = toks.index("loop_")
    i_sg = toks.index("_symmetry_space_group_name_H-M")
    i_a = toks.index("_cell_length_a")
    kat = []
    for idx, t in enumerate(toks):
        if idx < i_loop:
            kat.append("formula")
        elif i_loop < idx < i_sg:
            if re.fullmatch(r"[A-Z][a-z]?", t):
                kat.append("semboller")
            elif re.fullmatch(r"[0-9.]+", t):
                kat.append("sayilar")
            else:
                kat.append("diger_yapi")
        elif i_sg <= idx < i_a:
            kat.append("uzay_grubu")
        else:
            kat.append("diger_yapi")
    return kat


ornek_promptlar = []
for fA, fB, sg, _ in CIFTLER:
    for f in (fA, fB):
        d, b, s = props_cozumle(f)
        ornek_promptlar.append(prompt_kur(d, b, s, sg))

dikkat_pay = np.zeros((L, len(KATEGORILER)))
with IcDurum(model, cfg) as ic:
    with torch.no_grad():
        for p in ornek_promptlar:
            kat = token_kategorileri(p)
            ids = kodla(tok, p, device)
            assert len(kat) == ids.shape[1]
            model(ids)
            for l in range(L):
                # Tüm head'ler üzerinden son pozisyonun ortalama dikkati: [T]
                w = ic.att[l][:, -1, :].mean(dim=0).numpy()
                for ki, k_ad in enumerate(KATEGORILER):
                    mask = np.array([c == k_ad for c in kat], dtype=bool)
                    dikkat_pay[l, ki] += w[mask].sum()

dikkat_pay /= len(ornek_promptlar)

print(f"{'Katman':<8}" + "".join(f"{KAT_ETIKET[k]:>20}" for k in KATEGORILER))
for l in range(L):
    print(f"L{l:<7}" + "".join(f"{dikkat_pay[l, ki]*100:>19.1f}%" for ki in range(len(KATEGORILER))))


# ==============================================================================
# GÖRSELLEŞTİRME (3 PANELLİ BASİT ÖZET GRAFİĞİ)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))

# Panel 1: 2x2 Sahte Kimlik — Sayı Ağırlığı Skoru
ax = axes[0]
etiketler = [x["etiket"] for x in takas_sonuc]
y_pos = np.arange(len(etiketler))
h = 0.36
ax.barh(y_pos - h / 2, [x["sk_ab"] for x in takas_sonuc], height=h, color="C0", label="A adı + B sayıları")
ax.barh(y_pos + h / 2, [x["sk_ba"] for x in takas_sonuc], height=h, color="C1", label="B adı + A sayıları")
ax.axvline(0.0, color="black", lw=1.0)
ax.axvline(0.5, color="gray", ls="--", lw=1.0, label="Eşit ağırlık (0.5)")
ax.axvline(1.0, color="C2", ls=":", lw=1.2, label="Tam sayısal hesap (1.0)")
ax.set_yticks(y_pos, etiketler)
ax.set_xlabel("Sayı Ağırlığı Skoru  (0 = İsimden Ezber, 1 = Sayıdan Hesap)")
ax.set_title("1) Sahte Kimlik Testi (2×2 Takas)", fontweight="bold")
ax.grid(axis="x", alpha=0.3)
ax.legend(fontsize=8, loc="lower right")

# Panel 2: Tek Sütun Taraması (Na4Cl4)
ax = axes[1]
for col_idx, ad, degerler, renk in sutun_tanimlari:
    vals, arr, orig_v, rho, _, _ = na_tarama[ad]
    ax.plot(vals - orig_v, arr, "o-", color=renk, lw=2, ms=4, label=f"{ad.split(' (')[0]} (ρ={rho:+.2f})")
ax.axvline(0.0, color="gray", ls="--", lw=1.0, label="Gerçek Na değeri (Δ=0)")
ax.axhline(na_base, color="black", ls=":", lw=1.0, label=f"Na4Cl4 temel ({na_base:.2f} Å)")
ax.set_xlabel("Sütun Değerine Eklenen Değişim (Δ)")
ax.set_ylabel("Üretilen Na4Cl4 _cell_length_a (Å)")
ax.set_title("2) Na4Cl4: Tek Sütunu Elle Değiştirme", fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

# Panel 3: Katman Katman Dikkat Payı
ax = axes[2]
xs = np.arange(L)
for ki, (k_ad, renk) in enumerate([
    ("formula", "C3"), ("semboller", "C0"), ("sayilar", "C2"), ("uzay_grubu", "C4"),
]):
    idx_k = KATEGORILER.index(k_ad)
    ax.plot(xs, dikkat_pay[:, idx_k] * 100.0, "o-", color=renk, lw=2, label=KAT_ETIKET[k_ad])
ax.set_xticks(xs, [f"L{l}" for l in range(L)])
ax.set_xlabel("Katman")
ax.set_ylabel("Ortalama Dikkat Payı (%)")
ax.set_title("3) Katmanlar Nereye Bakıyor? (12 Kristal Ort.)", fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

plt.suptitle(f"Deney Q — İsim mi, Sayılar mı? (CrystaLLM {args.boyut})", fontsize=13, fontweight="bold")
plt.tight_layout()
dosya_ek = "" if args.boyut == "small" else f"_{args.boyut}"
kayit = os.path.join(CIKTI, f"Q_sembol_mu_ozellik_mi{dosya_ek}.png")
plt.savefig(kayit, dpi=180, facecolor="white")
print(f"\nGrafik kaydedildi: {kayit}")
