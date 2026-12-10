"""DENEY F: Head 5.0 = induction head, Head 5.6 = 'a'yı tercih eden' head hipotezinin tüm ızgarada testi.
1) Attention: c'nin tam sayısı yazıldıktan sonra ('c = X.' konumu), her head'in
   - eşleşen kaynağın (tam sayısı X olan) 1. ondalığına, ve
   - eşleşmeyen kaynağın 1. ondalığına
   attention'ı. induction skoru = att(eşleşen) - att(eşleşmeyen); a-yanlılığı = att(a) - att(b).
2) Davranış: head(ler) sıfırlanınca (zero-ablation) ondalığın a'dan / b'den kopyalanma oranı nasıl değişiyor?
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, deger_uret, kodla, IcDurum, kaynak_etiketi

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(__file__), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
SG = "Pm-3m_sg"
L, H = cfg.n_layer, cfg.n_head
T2I = tok.token_to_id
CIFTLER = [(A, B) for A in range(3, 10) for B in range(3, 10) if A != B]


def poz(ids, anahtar):
    """Anahtardan sonraki ilk '.' token'ından hemen sonraki basamağın (1. ondalık) pozisyonu."""
    t = ids[0].tolist()
    k = t.index(T2I[anahtar])
    return t.index(T2I["."], k) + 1


IND = np.zeros((L, H)); ABIAS = np.zeros((L, H)); n = 0
for A, B in CIFTLER:
    a_s, b_s = f"{A}.1357", f"{B}.2468"
    p = batio3_prompt(SG, float(a_s), float(b_s))
    with torch.no_grad():
        ci = tok.decode([int(model(kodla(tok, p, device))[0][0, -1].argmax())])
    if ci not in (str(A), str(B)):
        continue
    ids = kodla(tok, p + ci + ".", device)
    pa, pb = poz(ids, "_cell_length_a"), poz(ids, "_cell_length_b")  # 1. ondalık (dinamik '.' ofseti)
    es, eses = (pa, pb) if ci == str(A) else (pb, pa)
    with torch.no_grad(), IcDurum(model, cfg) as ic:
        model(ids)
    for l in range(L):
        IND[l] += (ic.att[l][:, -1, es] - ic.att[l][:, -1, eses]).numpy()
        ABIAS[l] += (ic.att[l][:, -1, pa] - ic.att[l][:, -1, pb]).numpy()
    n += 1
IND /= n; ABIAS /= n


def ust(M, k=6):
    return sorted(((round(float(M[l, h]), 2), f"{l}.{h}") for l in range(L) for h in range(H)), key=lambda x: -abs(x[0]))[:k]


print(f"n = {n} çelişkili çift")
print("En yüksek induction skoru (eşleşen - eşleşmeyen):", ust(IND))
print("En yüksek a-yanlılığı (a - b):", ust(ABIAS))


def ablasyon_hook(hs):
    def f(mod, inp):
        x = inp[0].clone()
        v = x.view(*x.shape[:2], H, -1)
        for h in hs:
            v[:, :, h, :] = 0
        return (x,)
    return f


def davranis(ablate):
    """ablate: {katman: [head, ...]} -> tam üretim sırasında (K1+K2) ondalık kaynak oranları"""
    hk = [model.transformer.h[l].attn.c_proj.register_forward_pre_hook(ablasyon_hook(hs)) for l, hs in ablate.items()]
    say = {"a": 0, "b": 0, "karışık/diğer": 0}
    for A, B in CIFTLER:
        a_s, b_s = f"{A}.1357", f"{B}.2468"
        c = deger_uret(model, tok, batio3_prompt(SG, float(a_s), float(b_s)), device)
        ond = kaynak_etiketi(c, a_s, b_s)[2:6]
        say["a" if ond == "aaaa" else "b" if ond == "bbbb" else "karışık/diğer"] += 1
    for h in hk:
        h.remove()
    return {k: v / len(CIFTLER) for k, v in say.items()}


def davranis_k2_only(ablate):
    """Yalnızca K2 (ondalık üretimi) sırasında ablasyon: bazal c_int sabit tutulur."""
    base_ints = []
    for A, B in CIFTLER:
        p = batio3_prompt(SG, float(f"{A}.1357"), float(f"{B}.2468"))
        with torch.no_grad():
            ci = tok.decode([int(model(kodla(tok, p, device))[0][0, -1].argmax())])
        base_ints.append(ci)

    hk = [model.transformer.h[l].attn.c_proj.register_forward_pre_hook(ablasyon_hook(hs)) for l, hs in ablate.items()]
    say = {"a": 0, "b": 0, "karışık/diğer": 0}
    for (A, B), ci in zip(CIFTLER, base_ints):
        a_s, b_s = f"{A}.1357", f"{B}.2468"
        p_k2 = batio3_prompt(SG, float(a_s), float(b_s)) + ci + "."
        ond_str = deger_uret(model, tok, p_k2, device, max_tok=5)
        ond = kaynak_etiketi(ci + "." + ond_str, a_s, b_s)[2:6]
        say["a" if ond == "aaaa" else "b" if ond == "bbbb" else "karışık/diğer"] += 1
    for h in hk:
        h.remove()
    return {k: v / len(CIFTLER) for k, v in say.items()}


print("\nDavranışsal ablation (ondalık kısmın kaynağı, 42 çelişkili çift):")
kosullar = {"Tam model": {}, "5.0 kapalı": {5: [0]}, "5.6 kapalı": {5: [6]}, "5.4 kapalı": {5: [4]},
            "5.0+5.4 kapalı": {5: [0, 4]}, "5.6+4.3 kapalı": {5: [6], 4: [3]}}
for _, ad in ust(IND, 2) + ust(ABIAS, 2):
    l, h = map(int, ad.split("."))
    kosullar.setdefault(f"{ad} kapalı", {l: [h]})
sonuc = {}
for ad, ab in kosullar.items():
    sonuc[ad] = davranis(ab)
    k2s = davranis_k2_only(ab)
    print(f"  {ad:<18} [K1+K2] a:{sonuc[ad]['a']:.2f} b:{sonuc[ad]['b']:.2f} k/d:{sonuc[ad]['karışık/diğer']:.2f}"
          f" | [Sadece K2] a:{k2s['a']:.2f} b:{k2s['b']:.2f} k/d:{k2s['karışık/diğer']:.2f}")

fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for a_, M, t in [(ax[0], IND, "Induction skoru: att(eşleşen) − att(eşleşmeyen)"), (ax[1], ABIAS, "a-yanlılığı: att(a) − att(b)")]:
    m = abs(M).max(); im = a_.imshow(M, cmap="RdBu", vmin=-m, vmax=m); a_.set_title(t)
    a_.set_xlabel("head"); a_.set_ylabel("katman"); plt.colorbar(im, ax=a_)
adlar = list(sonuc)
x = np.arange(len(adlar))
alt = np.zeros(len(adlar))
for k, renk in [("a", "C0"), ("b", "C1"), ("karışık/diğer", "C3")]:
    v = np.array([sonuc[a][k] for a in adlar]); ax[2].bar(x, v, bottom=alt, color=renk, label=k); alt += v
ax[2].set_xticks(x, adlar, rotation=40, ha="right"); ax[2].legend(); ax[2].set_title("Ondalığın kaynağı (ablation)")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, "F_induction_head_testi.png"), dpi=180)
