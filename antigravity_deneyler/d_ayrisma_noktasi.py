"""DENEY D: Ayrışma noktası (divergence point) deneyi.
a ve b ilk k basamakta aynı, k. basamakta ayrışıyor (Pm-3m, BaTiO3). Sorular:
  1) Ayrışma noktasında hangi kaynak kazanıyor? (a / b / büyük rakam / küçük rakam)
  2) Ayrışmadan sonra model seçtiği kaynağı takip ediyor mu (induction tutarlılığı) yoksa a'ya geri mi dönüyor?
Basamak indeksleri: 0 = tam sayı, 1..4 = ondalıklar.
"""
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, deger_uret, kaynak_etiketi

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(__file__), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
random.seed(0)
N = 60  # her k için örnek sayısı
SG = os.environ.get("SG", "Pm-3m_sg")


def cift_uret(k):
    """İlk k basamağı ortak, k. basamakta farklı, sonrası tamamen farklı rakamlar."""
    while True:
        ortak = [str(random.randint(3, 9))] + [str(random.randint(0, 9)) for _ in range(4)]
        a, b = ortak[:], ortak[:]
        for i in range(k, 5):
            lo = 3 if i == 0 else 0
            hi = 9
            x, y = random.sample(range(lo, hi + 1), 2)
            a[i], b[i] = str(x), str(y)
        return f"{a[0]}.{''.join(a[1:])}", f"{b[0]}.{''.join(b[1:])}"


ozet = []
print(f"Uzay grubu: {SG}")
print(f"{'k':<3}{'a kazanır':>11}{'b kazanır':>11}{'diğer':>8}{'büyük kazanır':>15}{'sonrası seçileni izler':>25}{'sonrası a':>11}")
ornekler = {}
for k in range(5):
    sayac = {"a": 0, "b": 0, "?": 0}
    buyuk, izler, sonra_a, n_sonra = 0, 0, 0, 0
    ornekler[k] = []
    for _ in range(N):
        a_s, b_s = cift_uret(k)
        c = deger_uret(model, tok, batio3_prompt(SG, float(a_s), float(b_s)), device)
        if len(c) < 6 or c[1] != ".":
            sayac["?"] += 1
            continue
        et = kaynak_etiketi(c, a_s, b_s).replace("=", "")
        cd = c.replace(".", "")
        ad, bd = a_s.replace(".", ""), b_s.replace(".", "")
        if len(et) <= k:
            sayac["?"] += 1
            continue
        kazanan = et[k] if et[k] in "ab" else "?"
        sayac[kazanan] += 1
        if kazanan in "ab":
            buyuk += (cd[k] == max(ad[k], bd[k]))
            sonrasi = et[k + 1:5]
            if sonrasi:
                n_sonra += 1
                izler += all(ch == kazanan for ch in sonrasi)
                sonra_a += all(ch == "a" for ch in sonrasi)
        if len(ornekler[k]) < 4:
            ornekler[k].append(f"a={a_s} b={b_s} -> c={c} [{kaynak_etiketi(c, a_s, b_s)}]")
    n_ab = sayac["a"] + sayac["b"]
    r = dict(k=k, a=sayac["a"] / N, b=sayac["b"] / N, d=sayac["?"] / N,
             buyuk=buyuk / max(n_ab, 1), izler=izler / max(n_sonra, 1), sonra_a=sonra_a / max(n_sonra, 1))
    ozet.append(r)
    print(f"{k:<3}{r['a']:>11.2f}{r['b']:>11.2f}{r['d']:>8.2f}{r['buyuk']:>15.2f}"
          f"{(r['izler'] if k < 4 else float('nan')):>25.2f}{(r['sonra_a'] if k < 4 else float('nan')):>11.2f}")

print("\nÖrnekler:")
for k, ls in ornekler.items():
    for s in ls:
        print(f"  k={k}: {s}")

ks = np.arange(5)
plt.figure(figsize=(8, 4.5))
plt.plot(ks, [r["a"] for r in ozet], "o-", label="ayrışmada a kazanır")
plt.plot(ks, [r["b"] for r in ozet], "o-", label="ayrışmada b kazanır")
plt.plot(ks, [r["buyuk"] for r in ozet], "s--", label="büyük rakam kazanır")
plt.plot(ks[:-1], [r["izler"] for r in ozet][:-1], "^:", label="sonrası kazananı izler")
plt.xticks(ks, ["tam sayı", "1. ondalık", "2. ondalık", "3. ondalık", "4. ondalık"])
plt.ylim(-0.05, 1.05); plt.grid(alpha=.4); plt.legend(); plt.ylabel("oran")
plt.title(f"Ayrışma noktası deneyi (BaTiO3, {SG}, N={N}/nokta)")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, f"D_ayrisma_noktasi_{SG.replace('/', '')}.png"), dpi=200)
