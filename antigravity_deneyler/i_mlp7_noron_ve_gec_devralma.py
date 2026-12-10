"""DENEY I: MLP7 Nöron Anatomisi ve Geç Devralma (MLP7 Neuron Anatomy & Late Override).
1) Koşullu Blok-7 ayrıştırması: 42 çelişkili çiftte (a=A.1357, b=B.2468, A!=B) K2 ('c = X.')
   konumunda pre_L7, post_Attn7 ve post_MLP7 aşamalarındaki logit('1') - logit('2'),
   c_int == A ve c_int == B gruplarına ayrılarak ölçülür.
2) MLP7'nin 2048 gizli nöronu için donmuş ln_f ile tam nöron bazlı DLA (Direct Logit Attribution)
   hesaplanır; eşleştirilmiş tutarlı kontrollerle (a=b) karşılaştırılarak nöronların 'rakam yazıcı'
   (digit writer) mı yoksa 'çelişki algılayıcı' (conflict detector) mı olduğu test edilir.
3) Top-k nöron zero-ablation ile geç devralmanın (late override) seyrekliği (sparsity) ölçülür.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from ortak import model_yukle, batio3_prompt, kodla, dla

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)

SG = "Pm-3m_sg"
T2I = tok.token_to_id
id_1, id_2 = T2I["1"], T2I["2"]
W_U = model.lm_head.weight.detach().cpu()        # [V, 512]
yon = W_U[id_1] - W_U[id_2]                      # [512]
ln_w = model.transformer.ln_f.weight.detach().cpu()  # [512]
W_proj = model.transformer.h[7].mlp.c_proj.weight.detach().cpu()  # [512, 2048]
assert model.transformer.h[7].mlp.c_proj.bias is None

CIFTLER = [(A, B) for A in range(3, 10) for B in range(3, 10) if A != B]


def k2_durum_yakala(prompt_k2):
    """K2 konumunda pre_L7, attn7_out, mlp7_out, post_MLP7 ve MLP7 gizli aktivasyonunu (2048) yakalar."""
    cache = {}
    b7 = model.transformer.h[7]
    hooks = [
        b7.register_forward_pre_hook(lambda m, i: cache.__setitem__("pre_L7", i[0][0, -1].detach().cpu())),
        b7.attn.register_forward_hook(lambda m, i, o: cache.__setitem__("attn7", o[0, -1].detach().cpu())),
        b7.mlp.c_proj.register_forward_pre_hook(lambda m, i: cache.__setitem__("act", i[0][0, -1].detach().cpu())),
        b7.mlp.register_forward_hook(lambda m, i, o: cache.__setitem__("mlp7", o[0, -1].detach().cpu())),
        b7.register_forward_hook(lambda m, i, o: cache.__setitem__("post_MLP7", o[0, -1].detach().cpu())),
    ]
    with torch.no_grad():
        model(kodla(tok, prompt_k2, device))
    for hk in hooks:
        hk.remove()
    cache["post_Attn7"] = cache["pre_L7"] + cache["attn7"]
    return cache


def logit_oku(v):
    """Tek bir 512-dim residual vektöründen ln_f + lm_head ile P('1'), P('2') ve logit farkı."""
    std = (v.var(unbiased=False) + 1e-5).sqrt()
    vn = (v - v.mean()) / std * ln_w
    lg = W_U @ vn
    p = torch.softmax(lg, dim=-1)
    return (lg[id_1] - lg[id_2]).item(), p[id_1].item(), p[id_2].item()


# 1. Çelişkili çiftleri çalıştır
kayitlar = []
max_dla_err = 0.0
col_centered = W_proj - W_proj.mean(dim=0, keepdim=True)  # [512, 2048]

for A, B in CIFTLER:
    a_s, b_s = f"{A}.1357", f"{B}.2468"
    p_k1 = batio3_prompt(SG, float(a_s), float(b_s))
    with torch.no_grad():
        c_int = tok.decode([int(model(kodla(tok, p_k1, device))[0][0, -1].argmax())])
    if c_int not in (str(A), str(B)):
        continue
    p_k2 = p_k1 + c_int + "."
    st = k2_durum_yakala(p_k2)

    d_pre, p1_pre, p2_pre = logit_oku(st["pre_L7"])
    d_att, p1_att, p2_att = logit_oku(st["post_Attn7"])
    d_mlp, p1_mlp, p2_mlp = logit_oku(st["post_MLP7"])

    # Exact per-neuron DLA (frozen ln_f std from post_MLP7)
    rf = st["post_MLP7"]
    std = (rf.var(unbiased=False) + 1e-5).sqrt()
    unit_dla = ((ln_w[:, None] * col_centered / std).T @ yon)  # [2048]
    ndla = st["act"] * unit_dla
    tot_dla = dla(model, rf, st["mlp7"], yon).item()
    max_dla_err = max(max_dla_err, abs(ndla.sum().item() - tot_dla))

    kayitlar.append({
        "A": A, "B": B, "c_int": int(c_int), "grup": "c_int==A" if c_int == str(A) else "c_int==B",
        "p_k2": p_k2, "d_pre": d_pre, "d_att": d_att, "d_mlp": d_mlp,
        "p1_pre": p1_pre, "p2_pre": p2_pre, "p1_att": p1_att, "p2_att": p2_att, "p1_mlp": p1_mlp, "p2_mlp": p2_mlp,
        "act": st["act"], "ndla": ndla, "tot_dla": tot_dla
    })

print("=== DENEY I: MLP7 NÖRON ANATOMİSİ VE GEÇ DEVRALMA (LATE OVERRIDE) ===")
print(f"Geçerli çelişkili çift sayısı: {len(kayitlar)} | Nöron DLA toplamı vs MLP7 DLA max hata: {max_dla_err:.2e}\n")

print("--- Bölüm 1: Koşullu Blok-7 Ayrıştırması (pre_L7 -> post_Attn7 -> post_MLP7) ---")
for g_ad in ["c_int==A", "c_int==B"]:
    alt = [k for k in kayitlar if k["grup"] == g_ad]
    print(f"Grup {g_ad} (n={len(alt)}):")
    for asama, dk, p1k, p2k in [
        ("pre_L7   ", "d_pre", "p1_pre", "p2_pre"),
        ("post_Attn7", "d_att", "p1_att", "p2_att"),
        ("post_MLP7", "d_mlp", "p1_mlp", "p2_mlp"),
    ]:
        print(f"  {asama}: ort logit('1')-logit('2') = {np.mean([x[dk] for x in alt]):+6.2f} | "
              f"P('1')={np.mean([x[p1k] for x in alt]):.3f}, P('2')={np.mean([x[p2k] for x in alt]):.3f}")

# 2. Tutarlı kontrol (a = b) ile karşılaştırma ve nöron analizi
hibrit_alt = [k for k in kayitlar if k["grup"] == "c_int==B"]
ndla_hib = torch.stack([k["ndla"] for k in hibrit_alt])   # [N_hib, 2048]
act_hib = torch.stack([k["act"] for k in hibrit_alt])     # [N_hib, 2048]
ort_ndla_hib = ndla_hib.mean(dim=0)                       # [2048]
ort_act_hib = act_hib.mean(dim=0)

# Tutarlı kontroller: a=b=X.1357 (hedef '1') ve a=b=X.2468 (hedef '2')
act_ctrl_1, act_ctrl_2 = [], []
for X in range(3, 10):
    st1 = k2_durum_yakala(batio3_prompt(SG, float(f"{X}.1357"), float(f"{X}.1357")) + f"{X}.")
    st2 = k2_durum_yakala(batio3_prompt(SG, float(f"{X}.2468"), float(f"{X}.2468")) + f"{X}.")
    act_ctrl_1.append(st1["act"])
    act_ctrl_2.append(st2["act"])
ort_ctrl_1 = torch.stack(act_ctrl_1).mean(dim=0)
ort_ctrl_2 = torch.stack(act_ctrl_2).mean(dim=0)

# Rakam hizalaması (0..9)
rakam_ids = [T2I[str(d)] for d in range(10)]
W_U_rakam = W_U[rakam_ids]  # [10, 512]
# W_proj sütunlarının rakam logitleri üzerine ham projeksiyonu
col_scores = W_U_rakam @ col_centered  # [10, 2048]

top_pos_idx = torch.topk(ort_ndla_hib, k=15).indices.tolist()
top_neg_idx = torch.topk(-ort_ndla_hib, k=10).indices.tolist()

print("\n--- Bölüm 2: Hibrit Çiftlerde (c_int==B) En Güçlü '1'-İtici (Late Override) 15 Nöron ---")
print(f"{'Nöron':<7}{'Ort DLA':>9}{'Hib Act':>9}{'Ctrl1(.1357)':>14}{'Ctrl2(.2468)':>14}{'En iyi 3 rakam (W_U · W_out)':>32}")
for idx in top_pos_idx:
    vals, digs = torch.topk(col_scores[:, idx], k=3)
    d_str = ", ".join(f"'{d.item()}':{v.item():+.2f}" for d, v in zip(digs, vals))
    print(f"n{idx:<6}{ort_ndla_hib[idx].item():>+9.3f}{ort_act_hib[idx].item():>9.3f}"
          f"{ort_ctrl_1[idx].item():>14.3f}{ort_ctrl_2[idx].item():>14.3f}  {d_str}")

print("\nEn güçlü '2'-itici (b yanlısı) 5 nöron:")
for idx in top_neg_idx[:5]:
    vals, digs = torch.topk(col_scores[:, idx], k=3)
    d_str = ", ".join(f"'{d.item()}':{v.item():+.2f}" for d, v in zip(digs, vals))
    print(f"n{idx:<6}{ort_ndla_hib[idx].item():>+9.3f}{ort_act_hib[idx].item():>9.3f}"
          f"{ort_ctrl_1[idx].item():>14.3f}{ort_ctrl_2[idx].item():>14.3f}  {d_str}")

# 3. Seyreklik / Nedensel Yeterlilik: Top-k nöron ablasyonu
def ablasyon_k_degerlendir(noron_indeksleri):
    idx_tensor = torch.tensor(noron_indeksleri, dtype=torch.long, device=device)

    def pre_hook(mod, inp):
        x = inp[0].clone()
        if len(idx_tensor) > 0:
            x[0, -1, idx_tensor] = 0.0
        return (x,)

    hk = model.transformer.h[7].mlp.c_proj.register_forward_pre_hook(pre_hook)
    diffs = []
    with torch.no_grad():
        for k_item in hibrit_alt:
            lg, _ = model(kodla(tok, k_item["p_k2"], device))
            diffs.append((lg[0, -1, id_1] - lg[0, -1, id_2]).item())
    hk.remove()
    diffs = np.array(diffs)
    return diffs.mean(), (diffs < 0).mean() * 100  # logit farkı ort, '2'ye dönenlerin yüzdesi


pos_sirali = torch.argsort(ort_ndla_hib, descending=True).tolist()
neg_sirali = torch.argsort(ort_ndla_hib, descending=False).tolist()
ks = [0, 1, 3, 5, 10, 20, 40, 75, 120, 200, 500, 2048]
pos_diffs, pos_flips, neg_diffs, neg_flips = [], [], [], []

print("\n--- Bölüm 3: Top-k Nöron Zero-Ablation (Hibrit Çiftlerde Geç Devralmanın Kaldırılması) ---")
print(f"{'k':<6}{'Top-k (+) Ort ΔLogit':>22}{'%2 ye Dönen':>14}{'Top-k (-) Ort ΔLogit':>22}{'%2 ye Dönen':>14}")
for k in ks:
    md_p, fl_p = ablasyon_k_degerlendir(pos_sirali[:k])
    md_n, fl_n = ablasyon_k_degerlendir(neg_sirali[:k])
    pos_diffs.append(md_p); pos_flips.append(fl_p)
    neg_diffs.append(md_n); neg_flips.append(fl_n)
    print(f"{k:<6}{md_p:>+22.3f}{fl_p:>13.1f}%{md_n:>+22.3f}{fl_n:>13.1f}%")

# Görselleştirme
fig, axes = plt.subplots(1, 3, figsize=(19, 5))

# Panel 1: Koşullu Blok-7 ayrıştırması
ax = axes[0]
x_pos = np.arange(3)
w = 0.35
for i_g, (g_ad, renk) in enumerate([("c_int==A", "C0"), ("c_int==B", "C1")]):
    alt = [k for k in kayitlar if k["grup"] == g_ad]
    vals = [np.mean([k["d_pre"] for k in alt]), np.mean([k["d_att"] for k in alt]), np.mean([k["d_mlp"] for k in alt])]
    ax.bar(x_pos + (i_g - 0.5) * w, vals, width=w, color=renk, label=f"{g_ad} (n={len(alt)})")
ax.axhline(0, color="k", lw=0.9, ls="--")
ax.set_xticks(x_pos, ["pre-L7", "post-Attn7", "post-MLP7"])
ax.set_ylabel("Ortalama logit('1') − logit('2')")
ax.set_title("Koşullu Blok-7 Ayrıştırması (Conditional Block-7)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)

# Panel 2: Top 15 pozitif + top 5 negatif nöron DLA ve aktivasyonları
ax = axes[1]
sec = top_pos_idx[:12] + top_neg_idx[:4]
y_pos = np.arange(len(sec))
renkler = ["C0" if ort_ndla_hib[i] > 0 else "C3" for i in sec]
ax.barh(y_pos, [ort_ndla_hib[i].item() for i in sec], color=renkler)
ax.set_yticks(y_pos, [f"n{i}" for i in sec], fontsize=8)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Ortalama Nöron DLA [logit('1') − logit('2')]")
ax.set_title("MLP7 En Etkili Nöronlar (Hibrit Çiftler)", fontweight="bold")
ax.grid(alpha=0.3)

# Panel 3: Top-k Ablasyon eğrisi
ax = axes[2]
ax.plot(range(len(ks)), pos_diffs, "o-", color="C0", lw=2, label="Top-k (+) ablasyon: ort logit('1')−logit('2')")
ax.axhline(0, color="k", ls="--", lw=0.9)
ax_r = ax.twinx()
ax_r.plot(range(len(ks)), pos_flips, "s--", color="C3", lw=1.8, label="'2'ye dönen hibrit (%)")
ax.set_xticks(range(len(ks)), [str(k) for k in ks], rotation=35)
ax.set_xlabel("Sıfırlanan Top-k Nöron Sayısı")
ax.set_ylabel("Ortalama logit('1') − logit('2')", color="C0")
ax_r.set_ylabel("'2'ye Dönen Çift Oranı (%)", color="C3")
ax.set_title("Geç Devralmanın Seyrekliği (Top-k Ablation)", fontweight="bold")
ax.grid(alpha=0.3)

plt.suptitle("Deney I — MLP7 Nöron Anatomisi ve Geç Devralma (BaTiO3 Pm-3m_sg, K2)", fontsize=13, fontweight="bold")
plt.tight_layout()
kayit_yolu = os.path.join(CIKTI, "I_mlp7_noron_analizi.png")
plt.savefig(kayit_yolu, dpi=180, facecolor="white")
print(f"\nGrafik kaydedildi: {kayit_yolu}")
