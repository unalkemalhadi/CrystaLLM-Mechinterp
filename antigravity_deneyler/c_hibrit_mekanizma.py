"""DENEY C: Kimera mekanizması. Örnek: Pm-3m, a=3.1357, b=6.2468 -> model c=6.1357 üretir.
İki karar noktası:
  K1 (tam sayı): '_cell_length_c ' sonrası -> metrik logit('6') - logit('3')  [b'yi seç vs a'yı seç]
  K2 (ondalık):  '_cell_length_c 6.' sonrası -> metrik logit('1') - logit('2') [a'nın ondalığı vs b'nin]
Her head için: (i) DLA, (ii) tüm pozisyonlar üzerinde zero-ablation etkisi (Δ = ablated - temel;
H/L/N'de ise son pozisyonda temel - ablated kullanılır), (iii) a / b değer token'larına attention.
"""
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, kodla, IcDurum, dla

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(__file__), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
SG = "Pm-3m_sg"
a_s, b_s = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("3.1357", "6.2468")
c_tam = None
L, H = cfg.n_layer, cfg.n_head
W_U = model.lm_head.weight.detach().cpu()
T2I = tok.token_to_id

taban = batio3_prompt(SG, float(a_s), float(b_s))
with torch.no_grad():
    c_tam = tok.decode([int(model(kodla(tok, taban, device))[0][0, -1].argmax())])
noktalar = {
    "K1_tamsayi": (taban, b_s[0] if c_tam == b_s[0] else a_s[0], a_s[0] if c_tam == b_s[0] else b_s[0]),
    "K2_ondalik": (taban + c_tam + ".", a_s[2], b_s[2]),
}
print(f"a={a_s} b={b_s}  -> ilk basamak '{c_tam}'")


def deger_pozisyonlari(ids, anahtar):
    """'_cell_length_a' gibi bir anahtardan sonraki sayı token'larının pozisyonları."""
    t = ids[0].tolist()
    k = t.index(T2I[anahtar])
    pos, i = [], k + 2  # anahtar, ' ', sonra rakamlar
    while t[i] != T2I["\n"]:
        pos.append(i); i += 1
    return pos


def head_ablate_hook(h):
    def f(mod, inp):
        x = inp[0].clone()
        x.view(*x.shape[:2], H, -1)[:, :, h, :] = 0
        return (x,)
    return f


for ad, (metin, iyi, kotu) in noktalar.items():
    ids = kodla(tok, metin, device)
    yon = W_U[T2I[iyi]] - W_U[T2I[kotu]]
    with torch.no_grad(), IcDurum(model, cfg) as ic:
        logits = model(ids)[0][0, -1].cpu()
    temel = (logits[T2I[iyi]] - logits[T2I[kotu]]).item()
    pa, pb = deger_pozisyonlari(ids, "_cell_length_a"), deger_pozisyonlari(ids, "_cell_length_b")
    hedef_a = pa[0] if ad == "K1_tamsayi" else pa[2]  # tam sayı veya ilk ondalık basamağı
    hedef_b = pb[0] if ad == "K1_tamsayi" else pb[2]
    rf = ic.resid_final[-1]

    D = np.zeros((L, H)); ABL = np.zeros((L, H)); ATTa = np.zeros((L, H)); ATTb = np.zeros((L, H))
    mlp_dla = np.zeros(L)
    for l in range(L):
        mlp_dla[l] = dla(model, rf, ic.mlp_out[l][-1], yon).item()
        for h in range(H):
            D[l, h] = dla(model, rf, ic.head_out[l][h, -1], yon).item()
            ATTa[l, h] = ic.att[l][h, -1, hedef_a].item()
            ATTb[l, h] = ic.att[l][h, -1, hedef_b].item()
            hk = model.transformer.h[l].attn.c_proj.register_forward_pre_hook(head_ablate_hook(h))
            with torch.no_grad():
                lg = model(ids)[0][0, -1].cpu()
            hk.remove()
            ABL[l, h] = (lg[T2I[iyi]] - lg[T2I[kotu]]).item() - temel

    p = torch.softmax(logits, -1)
    print(f"\n=== {ad}: metrik logit('{iyi}') - logit('{kotu}') = {temel:+.2f}  "
          f"(P('{iyi}')={p[T2I[iyi]]:.3f}, P('{kotu}')={p[T2I[kotu]]:.3f})")
    print("En büyük DLA (head):", sorted(((round(D[l, h], 2), f"{l}.{h}") for l in range(L) for h in range(H)),
                                      key=lambda x: -abs(x[0]))[:6])
    print("MLP DLA:", np.round(mlp_dla, 2))
    print("En büyük ablation etkisi:", sorted(((round(ABL[l, h], 2), f"{l}.{h}") for l in range(L) for h in range(H)),
                                           key=lambda x: -abs(x[0]))[:6])
    print(f"a'nın hedef token'ına en çok bakan:", sorted(((round(ATTa[l, h], 2), f"{l}.{h}") for l in range(L) for h in range(H)), reverse=True)[:5])
    print(f"b'nin hedef token'ına en çok bakan:", sorted(((round(ATTb[l, h], 2), f"{l}.{h}") for l in range(L) for h in range(H)), reverse=True)[:5])

    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    m = max(abs(D).max(), abs(ABL).max())
    for a_, M, t, cm, vr in [(ax[0], D, "Head DLA", "RdBu", (-m, m)), (ax[1], ABL, "Zero-ablation Δmetrik", "RdBu", (-m, m)),
                             (ax[2], ATTa, f"Attn -> a'nın '{a_s[0] if ad == 'K1_tamsayi' else a_s[2]}' token'ı", "Blues", (0, 1)),
                             (ax[3], ATTb, f"Attn -> b'nin '{b_s[0] if ad == 'K1_tamsayi' else b_s[2]}' token'ı", "Oranges", (0, 1))]:
        im = a_.imshow(M, cmap=cm, vmin=vr[0], vmax=vr[1]); a_.set_title(t); plt.colorbar(im, ax=a_)
        a_.set_xlabel("head"); a_.set_ylabel("katman")
    plt.suptitle(f"{ad}: a={a_s}, b={b_s} | metrik logit('{iyi}')-logit('{kotu}') = {temel:+.2f}")
    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI, f"C_{ad}_{a_s}_{b_s}.png"), dpi=170)
