"""DENEY G: Genelleme (generalization). Hibrit çıktı (hybrid output) davranışı BaTiO3'e özgü mü?
Kübik uzay gruplarında farklı bileşikler için 42 çelişkili çift (a=A.1357, b=B.2468, A≠B ∈ 3..9):
  - tam sayının büyük değerden / b'den gelme oranı
  - ondalığın a'dan gelme oranı
  - saf kopya (c = a veya c = b) ve hibrit (tam sayı bir kaynaktan, ondalık diğerinden) oranları
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from ortak import model_yukle, kafes_prompt, deger_uret, kaynak_etiketi

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(__file__), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
BILESIKLER = [
    ("Ba1Ti1O3", "BaTiO3", "Pm-3m_sg"),
    ("Sr1Ti1O3", "SrTiO3", "Pm-3m_sg"),
    ("Cs1Cl1", "CsCl", "Pm-3m_sg"),
    ("Na4Cl4", "NaCl", "Fm-3m_sg"),
    ("Mg4O4", "MgO", "Fm-3m_sg"),
    ("Si8", "Si", "Fd-3m_sg"),
    ("Cu4", "Cu", "Fm-3m_sg"),
]
CIFTLER = [(A, B) for A in range(3, 10) for B in range(3, 10) if A != B]
print(f"{'bileşik':<16}{'tam=max':>9}{'tam=b':>8}{'ond=a':>8}{'saf a':>8}{'saf b':>8}{'hibrit':>8}{'diğer':>8}")
sonuc = {}
for data_ad, formul, sg in BILESIKLER:
    s = dict(tmax=0, tb=0, onda=0, safa=0, safb=0, hib=0, dig=0)
    for A, B in CIFTLER:
        a_s, b_s = f"{A}.1357", f"{B}.2468"
        c = deger_uret(model, tok, kafes_prompt(data_ad, formul, sg, a_s, b_s), device)
        e = kaynak_etiketi(c, a_s, b_s)
        if len(e) < 6:
            s["dig"] += 1; continue
        tam, ond = e[0], e[2:6]
        s["tmax"] += c[0] == str(max(A, B)); s["tb"] += tam == "b"; s["onda"] += ond == "aaaa"
        if tam == "a" and ond == "aaaa": s["safa"] += 1
        elif tam == "b" and ond == "bbbb": s["safb"] += 1
        elif tam in "ab" and ond in ("aaaa", "bbbb"): s["hib"] += 1
        else: s["dig"] += 1
    s = {k: v / len(CIFTLER) for k, v in s.items()}
    sonuc[f"{formul} {sg[:-3]}"] = s
    print(f"{formul + ' ' + sg[:-3]:<16}{s['tmax']:>9.2f}{s['tb']:>8.2f}{s['onda']:>8.2f}{s['safa']:>8.2f}"
          f"{s['safb']:>8.2f}{s['hib']:>8.2f}{s['dig']:>8.2f}")

adlar = list(sonuc); x = np.arange(len(adlar)); alt = np.zeros(len(adlar))
plt.figure(figsize=(11, 4.5))
for k, et, r in [("safa", "saf a kopyası", "C0"), ("safb", "saf b kopyası", "C1"), ("hib", "hibrit", "C3"), ("dig", "diğer", "C7")]:
    v = np.array([sonuc[a][k] for a in adlar]); plt.bar(x, v, bottom=alt, color=r, label=et); alt += v
plt.plot(x, [sonuc[a]["tmax"] for a in adlar], "k^--", label="tam sayı = max(A,B)")
plt.xticks(x, adlar, rotation=20); plt.ylabel("oran"); plt.legend(loc="upper right", fontsize=8)
plt.title("Çelişkili a≠b girdilerinde c'nin yapısı — bileşikler arası")
plt.tight_layout(); plt.savefig(os.path.join(CIKTI, "G_genelleme.png"), dpi=180)
