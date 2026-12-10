"""DENEY A: Çelişkili a, b girdilerinde model hangi c değerini üretiyor?
- Tablo: farklı uzay grupları x (a, b) kombinasyonları
- Tarama: a sabit, b değişken (ve tersi) -> c(b) eğrileri
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, deger_uret

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(__file__), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)

GRUPLAR = {
    "Pm-3m_sg": "kübik (a=b=c)",
    "P4mm_sg": "tetragonal (a=b≠c)",
    "P4/mmm_sg": "tetragonal (a=b≠c)",
    "Amm2_sg": "ortorombik (a≠b≠c)",
    "R3m_sg": "trigonal/hex (a=b≠c)",
}
CIFTLER = [(3.9900, 3.9900), (3.9900, 4.0300), (4.0000, 6.0000), (6.0000, 4.0000),
           (4.0000, 8.8800), (8.8800, 4.0000), (8.8800, 8.8800)]


def sayi(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


print("=== Kendiliğinden üretim (sadece uzay grubu verildi) ===")
for sg in GRUPLAR:
    a = deger_uret(model, tok, batio3_prompt(sg), device)
    b = deger_uret(model, tok, batio3_prompt(sg, sayi(a)), device)
    c = deger_uret(model, tok, batio3_prompt(sg, sayi(a), sayi(b)), device)
    print(f"{sg:<10} -> a={a:<8} b={b:<8} c={c}")

print("\n=== Çelişki tablosu: üretilen c ===")
print(f"{'(a, b)':<16}" + "".join(f"{sg:<12}" for sg in GRUPLAR))
for a, b in CIFTLER:
    satir = f"({a:.2f}, {b:.2f})  "
    for sg in GRUPLAR:
        satir += f"{deger_uret(model, tok, batio3_prompt(sg, a, b), device):<12}"
    print(satir)

# Tarama
taranan = np.round(np.arange(3.0, 9.01, 0.25), 2)
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, mod in zip(axes, ["b_degisken", "a_degisken"]):
    for sg, renk in [("Pm-3m_sg", "C0"), ("P4mm_sg", "C1"), ("Amm2_sg", "C2")]:
        cs = []
        for v in taranan:
            a, b = (4.0, v) if mod == "b_degisken" else (v, 4.0)
            cs.append(sayi(deger_uret(model, tok, batio3_prompt(sg, a, b), device)))
        ax.plot(taranan, cs, "o-", color=renk, label=sg, ms=4)
        np.save(os.path.join(CIKTI, f"tarama_{mod}_{sg.replace('/', '')}.npy"), np.array(cs))
    ax.plot(taranan, taranan, "k--", lw=1, label="c = taranan")
    ax.axhline(4.0, color="gray", ls=":", label="c = 4.0 (sabit olan)")
    ax.set_xlabel("b (Å)" if mod == "b_degisken" else "a (Å)")
    ax.set_title(f"a = 4.00 sabit, b taranıyor" if mod == "b_degisken" else "b = 4.00 sabit, a taranıyor")
    ax.grid(alpha=.4)
    ax.legend()
axes[0].set_ylabel("Üretilen c (Å)")
plt.suptitle("BaTiO3: çelişkili kafes girdilerine modelin c cevabı")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "A_c_tarama.png"), dpi=200)
print("\nKaydedildi: sonuclar/A_c_tarama.png")
