"""DENEY B: Basamak bazında kaynak takibi (digit-wise source tracing).
a = A.1357, b = B.2468 -> her basamak benzersiz; üretilen c'nin her basamağının a'dan mı b'den mi geldiği
okunabilir. Tam sayı kısımları A, B ∈ {3..9} ızgarası. Ayrıca ilk basamakta P(A) ve P(B).
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, deger_uret, kodla

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(__file__), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
SG = os.environ.get("SG", "Pm-3m_sg")
A_DEC, B_DEC = "1357", "2468"
TAM = list(range(3, 10))


def kaynak(c, a_s, b_s):
    etiket = ""
    for i, ch in enumerate(c):
        ea = i < len(a_s) and ch == a_s[i]
        eb = i < len(b_s) and ch == b_s[i]
        etiket += "=" if ch == "." else ("*" if ea and eb else "a" if ea else "b" if eb else "?")
    return etiket


pA = np.zeros((len(TAM), len(TAM)))
pB = np.zeros_like(pA)
tip = np.zeros_like(pA)  # 0: saf a, 1: saf b, 2: kimera, 3: diğer
print(f"Uzay grubu: {SG}   (satır: A = a'nın tam kısmı, sütun: B = b'nin tam kısmı)")
for i, A in enumerate(TAM):
    satir = f"A={A}: "
    for j, B in enumerate(TAM):
        a_s, b_s = f"{A}.{A_DEC}", f"{B}.{B_DEC}"
        metin = batio3_prompt(SG, float(a_s), float(b_s))
        with torch.no_grad():
            p = torch.softmax(model(kodla(tok, metin, device))[0][0, -1], -1).cpu()
        pA[i, j] = p[tok.token_to_id[str(A)]]
        pB[i, j] = p[tok.token_to_id[str(B)]]
        c = deger_uret(model, tok, metin, device)
        k = kaynak(c, a_s, b_s)
        kk = k.replace("=", "").replace("*", "")
        if len(c) != 6 or c[1] != "." or not kk:
            tip[i, j] = 3
        elif set(kk) <= {"a"}:
            tip[i, j] = 0
        elif set(kk) <= {"b"}:
            tip[i, j] = 1
        elif set(kk) <= {"a", "b"}:
            tip[i, j] = 2
        else:
            tip[i, j] = 3
        satir += f"{c:>8}[{k}] "
    print(satir)

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a_, M, t in [(ax[0], pA, "P(ilk basamak = A)"), (ax[1], pB, "P(ilk basamak = B)")]:
    im = a_.imshow(M, vmin=0, vmax=1, cmap="viridis", origin="lower")
    a_.set_title(t); plt.colorbar(im, ax=a_)
cmap = plt.matplotlib.colors.ListedColormap(["#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f"])
ax[2].imshow(tip, cmap=cmap, vmin=-.5, vmax=3.5, origin="lower")
ax[2].set_title("c'nin kaynağı: mavi=a, turuncu=b, kırmızı=kimera, gri=diğer")
for a_ in ax:
    a_.set_xticks(range(len(TAM)), TAM); a_.set_yticks(range(len(TAM)), TAM)
    a_.set_xlabel("B (b'nin tam kısmı)"); a_.set_ylabel("A (a'nın tam kısmı)")
plt.suptitle(f"BaTiO3 {SG}: a=A.{A_DEC}, b=B.{B_DEC} -> c")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, f"B_kaynak_{SG.replace('/', '')}.png"), dpi=200)

if SG == "Pm-3m_sg":
    print("\n=== Ondalık Takas Kontrolü (Decimal Swap Control, 42 A≠B çifti) ===")
    for et_ad, dA, dB in [("Orijinal (a=.1357, b=.2468)", "1357", "2468"),
                          ("Terslenmiş (a=.2468, b=.1357)", "2468", "1357")]:
        say = dict(safa=0, safb=0, hib_ba=0, hib_ab=0, diger=0)
        for A in TAM:
            for B in TAM:
                if A == B:
                    continue
                a_s, b_s = f"{A}.{dA}", f"{B}.{dB}"
                c = deger_uret(model, tok, batio3_prompt(SG, float(a_s), float(b_s)), device)
                if len(c) != 6 or c[1] != ".":
                    say["diger"] += 1
                    continue
                k = kaynak(c, a_s, b_s)
                tam, ond = k[0], k[2:6]
                if tam == "a" and ond == "aaaa":
                    say["safa"] += 1
                elif tam == "b" and ond == "bbbb":
                    say["safb"] += 1
                elif tam == "b" and ond == "aaaa":
                    say["hib_ba"] += 1
                elif tam == "a" and ond == "bbbb":
                    say["hib_ab"] += 1
                else:
                    say["diger"] += 1
        print(f"  {et_ad:<30}: " + " | ".join(f"{k}={v/42:.3f}" for k, v in say.items()))
