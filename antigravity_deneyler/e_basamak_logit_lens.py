"""DENEY E: Basamak bazlı logit lens (digit-wise logit lens).
Çelişkili girdilerde (a=A.1357, b=B.2468, A≠B, Pm-3m) model c'yi üretirken, c'nin HER basamağı için
katman katman: P(a'nın basamağı), P(b'nin basamağı) ve 'karar katmanı' (decision layer:
top-1 tahminin final cevaba eşitlenip bir daha değişmediği ilk katman).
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
L = cfg.n_layer
TAM = range(3, 10)
T2I = tok.token_to_id

resid = {}
hooks = [model.transformer.h[0].register_forward_pre_hook(lambda m, i: resid.__setitem__(0, i[0][0].detach()))]
for l, blok in enumerate(model.transformer.h):
    hooks.append(blok.register_forward_hook(lambda m, i, o, l=l: resid.__setitem__(l + 1, o[0].detach())))


@torch.no_grad()
def lens(v):
    return torch.softmax(model.lm_head(model.transformer.ln_f(v)), -1).cpu()


BASAMAK = ["tam sayı", "1. ond.", "2. ond.", "3. ond.", "4. ond."]
Pa = [[] for _ in range(5)]; Pb = [[] for _ in range(5)]; karar = [[] for _ in range(5)]
karar_tutarli = [[] for _ in range(5)]  # GERÇEK tutarlı kontrol: a == b
for A in TAM:
    for B in TAM:
        if A == B:
            continue
        a_s, b_s = f"{A}.1357", f"{B}.2468"
        prompt = batio3_prompt(SG, float(a_s), float(b_s))
        c = deger_uret(model, tok, prompt, device)
        if len(c) < 6 or c[1] != ".":
            continue
        ids = kodla(tok, prompt + c, device)
        n0 = kodla(tok, prompt, device).shape[1]
        with torch.no_grad():
            model(ids)
        c_rakam = c.replace(".", "")
        for j in range(5):
            pos = n0 - 1 if j == 0 else n0 + j
            hedef = T2I[c_rakam[j]]
            ta, tb = T2I[a_s.replace(".", "")[j]], T2I[b_s.replace(".", "")[j]]
            P = torch.stack([lens(resid[l][pos]) for l in range(L + 1)])  # [L+1, V]
            top = P.argmax(-1)
            kl = L
            while kl > 0 and top[kl - 1] == hedef:
                kl -= 1
            karar[j].append(kl)
            Pa[j].append(P[:, ta].numpy()); Pb[j].append(P[:, tb].numpy())

# Gerçek a == b kontrol döngüsü (A.1357 == A.1357 ve A.2468 == A.2468)
for A in TAM:
    for dec in ("1357", "2468"):
        val_s = f"{A}.{dec}"
        prompt = batio3_prompt(SG, float(val_s), float(val_s))
        c = deger_uret(model, tok, prompt, device)
        if len(c) < 6 or c[1] != ".":
            continue
        ids = kodla(tok, prompt + c, device)
        n0 = kodla(tok, prompt, device).shape[1]
        with torch.no_grad():
            model(ids)
        c_rakam = c.replace(".", "")
        for j in range(5):
            pos = n0 - 1 if j == 0 else n0 + j
            hedef = T2I[c_rakam[j]]
            P = torch.stack([lens(resid[l][pos]) for l in range(L + 1)])
            top = P.argmax(-1)
            kl = L
            while kl > 0 and top[kl - 1] == hedef:
                kl -= 1
            karar_tutarli[j].append(kl)

for h in hooks:
    h.remove()

print(f"Uzay grubu: {SG}")
print(f"{'basamak':<10}{'karar katmanı (çelişki) ort.':>30}{'karar katmanı (a=b) ort.':>27}")
for j in range(5):
    print(f"{BASAMAK[j]:<10}{np.mean(karar[j]):>30.2f}{np.mean(karar_tutarli[j]):>27.2f}")
print("\nKatman başına ortalama P(a'nın rakamı) / P(b'nin rakamı)  [L0 = embedding, L8 = son]")
for j in range(5):
    pa, pb = np.mean(Pa[j], 0), np.mean(Pb[j], 0)
    print(f"{BASAMAK[j]:<10} a: " + " ".join(f"{x:.2f}" for x in pa) + " | b: " + " ".join(f"{x:.2f}" for x in pb))

fig, ax = plt.subplots(1, 5, figsize=(22, 4), sharey=True)
for j in range(5):
    x = np.arange(L + 1)
    ax[j].plot(x, np.mean(Pa[j], 0), "o-", label="P(a'nın rakamı)")
    ax[j].plot(x, np.mean(Pb[j], 0), "o-", label="P(b'nin rakamı)")
    ax[j].set_title(f"{BASAMAK[j]} | karar katmanı ≈ {np.mean(karar[j]):.1f}")
    ax[j].set_xlabel("katman (0 = embedding)"); ax[j].grid(alpha=.4)
ax[0].set_ylabel("ortalama olasılık"); ax[0].legend()
plt.suptitle(f"Basamak bazlı logit lens — çelişkili girdiler (BaTiO3 {SG}, A≠B, n={len(Pa[0])})")
plt.tight_layout()
plt.savefig(os.path.join(CIKTI, f"E_basamak_logit_lens_{SG.replace('/', '')}.png"), dpi=180)
