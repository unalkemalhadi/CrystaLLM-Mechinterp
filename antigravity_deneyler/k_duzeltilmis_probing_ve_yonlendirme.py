"""DENEY K: Düzeltilmiş Lineer Probing ve Nedensel Fiziksel Yönlendirme
(Corrected Linear Probing & Causal Physical Steering).

1) Kemal's code/layer_sweep_probing.py içindeki lineer sonda hatasının (uncentered y + bias'a uygulanan
   weight_decay=0.1) çözülmesi: aynı 16 kaya tuzu (rocksalt, Fm-3m_sg) kristali üzerinde eski Adam
   sondası vs düzeltilmiş RidgeCV (StandardScaler + Leave-One-Out CV).
2) 45 kübik perovskit (ABO3, Pm-3m_sg) üzerinde 5-katlı çapraz doğrulamalı (5-fold CV) RidgeCV:
   residual stream'den modelin kendi tahmin ettiği a_pred ve ortalama katyon yarıçapı (r_A + r_B)/2
   ne kadar doğrusal olarak okunabiliyor?
3) Nedensel Lineer Yönlendirme (Causal Linear Steering): BaTiO3 hariç 44 perovskitten öğrenilen
   kafes uzunluğu yönü w_hat boyunca BaTiO3'ün residual stream'i itildiğinde üretilen _cell_length_a
   sürekli ve monotonik olarak kayıyor mu? (Rastgele dik yön kontrolü ile karşılaştırma.)
"""
import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, LeaveOneOut
from pymatgen.core import Composition
from crystallm._utils import get_atomic_props_block_for_formula
from ortak import model_yukle, kodla, deger_uret

model, tok, cfg, device = model_yukle()
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
L = cfg.n_layer

# ==============================================================================
# BÖLÜM 1: 16 KAYA TUZU (ROCKSALT) — ESKİ HATALI ADAM vs DÜZELTİLMİŞ RIDGECV
# ==============================================================================
rocksalt = [
    ("Li4F4",  "Li", 0.98, 1.45, 0.90, "F",  3.98, 0.50, 1.19, 4.03),
    ("Li4Cl4", "Li", 0.98, 1.45, 0.90, "Cl", 3.16, 1.00, 1.67, 5.13),
    ("Li4Br4", "Li", 0.98, 1.45, 0.90, "Br", 2.96, 1.15, 1.82, 5.50),
    ("Na4F4",  "Na", 0.93, 1.80, 1.16, "F",  3.98, 0.50, 1.19, 4.63),
    ("Na4Cl4", "Na", 0.93, 1.80, 1.16, "Cl", 3.16, 1.00, 1.67, 5.64),
    ("Na4Br4", "Na", 0.93, 1.80, 1.16, "Br", 2.96, 1.15, 1.82, 5.97),
    ("Na4I4",  "Na", 0.93, 1.80, 1.16, "I",  2.66, 1.40, 2.06, 6.47),
    ("K4F4",   "K",  0.82, 2.20, 1.52, "F",  3.98, 0.50, 1.19, 5.35),
    ("K4Cl4",  "K",  0.82, 2.20, 1.52, "Cl", 3.16, 1.00, 1.67, 6.29),
    ("K4Br4",  "K",  0.82, 2.20, 1.52, "Br", 2.96, 1.15, 1.82, 6.60),
    ("K4I4",   "K",  0.82, 2.20, 1.52, "I",  2.66, 1.40, 2.06, 7.07),
    ("Rb4Cl4", "Rb", 0.82, 2.35, 1.66, "Cl", 3.16, 1.00, 1.67, 6.58),
    ("Mg4O4",  "Mg", 1.31, 1.50, 0.86, "O",  3.44, 0.60, 1.26, 4.21),
    ("Ca4O4",  "Ca", 1.00, 1.80, 1.14, "O",  3.44, 0.60, 1.26, 4.81),
    ("Sr4O4",  "Sr", 0.95, 2.00, 1.32, "O",  3.44, 0.60, 1.26, 5.16),
    ("Ba4O4",  "Ba", 0.89, 2.15, 1.49, "O",  3.44, 0.60, 1.26, 5.54),
]


def rocksalt_cif(isim, k, en1, r1, ir1, a, en2, r2, ir2):
    return (f"data_{isim}\nloop_\n_atom_type_symbol\n_atom_type_electronegativity\n"
            f"_atom_type_radius\n_atom_type_ionic_radius\n"
            f"{k} {en1:.2f} {r1:.2f} {ir1:.2f}\n{a} {en2:.2f} {r2:.2f} {ir2:.2f}\n"
            f"_symmetry_space_group_name_H-M Fm-3m_sg\n_cell_length_a ")


def katman_aktivasyonlari_topla(promptlar):
    """Tüm promptlar için 8 katmanın son-token residual vektörlerini toplar -> [L, N, 512]."""
    cache = {}
    acts = [[] for _ in range(L)]
    hooks = [model.transformer.h[l].register_forward_hook(lambda m, i, o, l=l: cache.__setitem__(l, o[0, -1].detach().cpu()))
             for l in range(L)]
    with torch.no_grad():
        for p in promptlar:
            model(kodla(tok, p, device))
            for l in range(L):
                acts[l].append(cache[l].numpy())
    for hk in hooks:
        hk.remove()
    return np.stack([np.stack(acts[l]) for l in range(L)])  # [L, N, 512]


rs_prompts = [rocksalt_cif(*x[:-1]) for x in rocksalt]
X_rs = katman_aktivasyonlari_topla(rs_prompts)
y_rs = np.array([x[-1] for x in rocksalt])
names_rs = [x[0] for x in rocksalt]
test_set = {"Li4Br4", "Na4Cl4", "K4Br4", "Mg4O4"}
tr_idx = [i for i, n in enumerate(names_rs) if n not in test_set]
te_idx = [i for i, n in enumerate(names_rs) if n in test_set]

alphas = np.logspace(-2, 5, 30)
rs_old_mae, rs_ridge_split_mae, rs_loocv_mae = [], [], []

print("=== DENEY K — BÖLÜM 1: 16 KAYA TUZU (ESKİ ADAM vs DÜZELTİLMİŞ RIDGECV) ===")
print(f"{'Katman':<8}{'Eski Adam MAE (12/4)':>22}{'RidgeCV MAE (12/4)':>21}{'RidgeCV LOOCV MAE':>20}")
for l in range(L):
    Xl = X_rs[l]
    X_tr, X_te = Xl[tr_idx], Xl[te_idx]
    y_tr, y_te = y_rs[tr_idx], y_rs[te_idx]

    # Eski hatalı Adam sondası
    mu, sd = X_tr.mean(0, keepdims=True), X_tr.std(0, keepdims=True) + 1e-6
    Xt_tr = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    Xt_te = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
    yt_tr = torch.tensor(y_tr[:, None], dtype=torch.float32)
    torch.manual_seed(42)
    lin = nn.Linear(512, 1)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-1)
    for _ in range(400):
        opt.zero_grad(); F.mse_loss(lin(Xt_tr), yt_tr).backward(); opt.step()
    with torch.no_grad():
        mae_old = np.abs(lin(Xt_te).squeeze(1).numpy() - y_te).mean()

    # Düzeltilmiş RidgeCV (12/4 split)
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    pipe.fit(X_tr, y_tr)
    mae_split = np.abs(pipe.predict(X_te) - y_te).mean()

    # RidgeCV LOOCV (16 örnek)
    loo_preds = []
    for tr_i, te_i in LeaveOneOut().split(Xl):
        p_loo = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        p_loo.fit(Xl[tr_i], y_rs[tr_i])
        loo_preds.append(p_loo.predict(Xl[te_i])[0])
    mae_loo = np.abs(np.array(loo_preds) - y_rs).mean()

    rs_old_mae.append(mae_old); rs_ridge_split_mae.append(mae_split); rs_loocv_mae.append(mae_loo)
    print(f"L{l:<7}{mae_old:>22.3f}{mae_split:>21.3f}{mae_loo:>20.3f}")

# ==============================================================================
# BÖLÜM 2: 45 KÜBİK PEROVSKİT (ABO3, Pm-3m_sg) LINEER PROBING
# ==============================================================================
PEROV_FORMULAS = [
    "MgTiO3", "CaTiO3", "SrTiO3", "BaTiO3", "PbTiO3", "CdTiO3",
    "CaZrO3", "SrZrO3", "BaZrO3", "PbZrO3",
    "CaHfO3", "SrHfO3", "BaHfO3", "PbHfO3",
    "CaSnO3", "SrSnO3", "BaSnO3", "CdSnO3",
    "CaGeO3", "SrGeO3", "BaGeO3",
    "LiNbO3", "NaNbO3", "KNbO3", "RbNbO3", "AgNbO3",
    "LiTaO3", "NaTaO3", "KTaO3", "RbTaO3",
    "LaAlO3", "YAlO3", "LaGaO3", "LaFeO3", "LaMnO3", "LaCrO3", "LaCoO3", "LaVO3",
    "BiFeO3", "SrVO3", "CaVO3", "SrFeO3", "BaFeO3", "SrMnO3", "BaMnO3"
]


def perov_prompt_ve_ozellik(formula):
    comp = Composition(formula)
    # Resmi bin/make_prompt_file.py ile aynı: elektronegatiflik sırası + satır başı/sonu boşluk temizleme
    data_ad = comp.formula.replace(" ", "")
    props = re.sub(r"^[ \t]+|[ \t]+$", "", get_atomic_props_block_for_formula(data_ad), flags=re.MULTILINE)
    # İlk iki satırdan atomik yarıçapları (radius sütunu = 3. sütun) çek
    radii = []
    for line in props.splitlines():
        m = re.match(r"^\s*([A-Z][a-z]?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m and m.group(1) != "O":
            radii.append(float(m.group(3)))
    r_avg = float(np.mean(radii))
    prompt = f"data_{data_ad}\n{props}\n_symmetry_space_group_name_H-M Pm-3m_sg\n_cell_length_a "
    return prompt, r_avg


pv_prompts, pv_r_avg, pv_a_pred, pv_names = [], [], [], []
for f in PEROV_FORMULAS:
    p, r_avg = perov_prompt_ve_ozellik(f)
    val_str = deger_uret(model, tok, p, device)
    try:
        val = float(val_str)
        pv_prompts.append(p); pv_r_avg.append(r_avg); pv_a_pred.append(val); pv_names.append(f)
    except ValueError:
        print(f"UYARI: {f} geçersiz sayı üretti: {val_str}")

X_pv = katman_aktivasyonlari_topla(pv_prompts)
y_apred = np.array(pv_a_pred)
y_ravg = np.array(pv_r_avg)

print(f"\n=== DENEY K — BÖLÜM 2: {len(pv_names)} KÜBİK PEROVSKİT (5-FOLD CV RIDGECV) ===")
print(f"a_pred aralığı: [{y_apred.min():.3f}, {y_apred.max():.3f}] Å | ort = {y_apred.mean():.3f} Å")
print(f"{'Katman':<8}{'a_pred R²':>12}{'a_pred MAE(Å)':>16}{'r_avg R²':>12}{'r_avg MAE(Å)':>16}")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
pv_r2_a, pv_mae_a, pv_r2_r, pv_mae_r = [], [], [], []
oof_preds_by_layer = {}

for l in range(L):
    Xl = X_pv[l]
    oof_a, oof_r = np.zeros(len(pv_names)), np.zeros(len(pv_names))
    for tr, te in kf.split(Xl):
        pa = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xl[tr], y_apred[tr])
        pr = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xl[tr], y_ravg[tr])
        oof_a[te] = pa.predict(Xl[te])
        oof_r[te] = pr.predict(Xl[te])
    r2_a = 1.0 - np.sum((y_apred - oof_a) ** 2) / np.sum((y_apred - y_apred.mean()) ** 2)
    mae_a = np.mean(np.abs(y_apred - oof_a))
    r2_r = 1.0 - np.sum((y_ravg - oof_r) ** 2) / np.sum((y_ravg - y_ravg.mean()) ** 2)
    mae_r = np.mean(np.abs(y_ravg - oof_r))
    pv_r2_a.append(r2_a); pv_mae_a.append(mae_a); pv_r2_r.append(r2_r); pv_mae_r.append(mae_r)
    oof_preds_by_layer[l] = oof_a
    print(f"L{l:<7}{r2_a:>12.3f}{mae_a:>16.4f}{r2_r:>12.3f}{mae_r:>16.4f}")

# ==============================================================================
# BÖLÜM 3: BaTiO3 ÜZERİNDE NEDENSEL LİNEER YÖNLENDİRME (CAUSAL LINEAR STEERING)
# ==============================================================================
bto_idx = pv_names.index("BaTiO3")
bto_prompt = pv_prompts[bto_idx]
bto_prompt_len = kodla(tok, bto_prompt, device).shape[1]
bto_base_a = y_apred[bto_idx]
keep_idx = [i for i in range(len(pv_names)) if i != bto_idx]


def yon_vektoru_bul(layer_idx):
    """BaTiO3 hariç 44 perovskitten ham residual uzayında birim yön w_hat ve ölçek sigma çıkarır."""
    X_tr = X_pv[layer_idx][keep_idx]
    y_tr = y_apred[keep_idx]
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X_tr, y_tr)
    scaler = pipe.named_steps["standardscaler"]
    ridge = pipe.named_steps["ridgecv"]
    w_raw = ridge.coef_ / scaler.scale_
    w_hat = w_raw / np.linalg.norm(w_raw)
    sigma = float((X_tr @ w_hat).std())
    return torch.tensor(w_hat, dtype=torch.float32, device=device), sigma


def steer_uretim(layer_idx, vec_device, alpha_val, tum_uretilen_pos=True):
    """Katman layer_idx çıkışını yönlendirerek greedy _cell_length_a üretir."""
    def hook(mod, inp, out):
        x = out.clone()
        if tum_uretilen_pos:
            # prompt'un son token'ından itibaren üretilen tüm basamaklarda yönlendir
            x[:, bto_prompt_len - 1:, :] = x[:, bto_prompt_len - 1:, :] + alpha_val * vec_device
        else:
            # yalnızca ilk rakam pozisyonunda
            if x.shape[1] == bto_prompt_len:
                x[:, -1, :] = x[:, -1, :] + alpha_val * vec_device
        return x

    hk = model.transformer.h[layer_idx].register_forward_hook(hook)
    s = deger_uret(model, tok, bto_prompt, device, max_tok=10)
    hk.remove()
    try:
        return float(s), s
    except ValueError:
        return np.nan, s


sigmalar = np.linspace(-5.0, 5.0, 21)
rng = np.random.default_rng(123)

print(f"\n=== DENEY K — BÖLÜM 3: BaTiO3 NEDENSEL LİNEER YÖNLENDİRME (Baseline a = {bto_base_a:.4f} Å) ===")
en_iyi_L, en_iyi_rho = None, -1.0
steering_kayit = {}

for l_cand in [3, 4, 5, 6]:
    w_hat, sigma = yon_vektoru_bul(l_cand)
    # w_hat'e tam ortogonal rastgele birim vektör (kontrol)
    r_np = rng.standard_normal(512).astype(np.float32)
    w_np = w_hat.cpu().numpy()
    r_np = r_np - (r_np @ w_np) * w_np
    r_hat = torch.tensor(r_np / np.linalg.norm(r_np), dtype=torch.float32, device=device)

    for mod_ad, tum_pos in [("tüm_rakamlar", True), ("sadece_ilk_rakam", False)]:
        vals, strs, r_vals = [], [], []
        for s_mult in sigmalar:
            a_val, a_str = steer_uretim(l_cand, w_hat, s_mult * sigma, tum_uretilen_pos=tum_pos)
            vals.append(a_val); strs.append(a_str)
            if tum_pos:
                ra_val, _ = steer_uretim(l_cand, r_hat, s_mult * sigma, tum_uretilen_pos=True)
                r_vals.append(ra_val)

        valid = [(sm, v) for sm, v in zip(sigmalar, vals) if not np.isnan(v)]
        rho = spearmanr([x[0] for x in valid], [x[1] for x in valid]).statistic if len(valid) >= 5 else 0.0
        v_arr = [x[1] for x in valid]
        print(f"L{l_cand} ({mod_ad:<16}, σ={sigma:.2f}): geçerli={len(valid)}/{len(sigmalar)} | "
              f"aralık=[{min(v_arr):.3f}, {max(v_arr):.3f}] Å | Spearman ρ={rho:+.3f}")
        if tum_pos:
            steering_kayit[l_cand] = (sigmalar, np.array(vals), np.array(r_vals), strs, rho, sigma)
            if rho > en_iyi_rho:
                en_iyi_rho = rho
                en_iyi_L = l_cand

print(f"\nEn güçlü yönlendirme katmanı: L{en_iyi_L} (Spearman ρ = {en_iyi_rho:+.3f})")
s_m, s_vals, s_rvals, s_strs, _, _ = steering_kayit[en_iyi_L]
for sm, sv, ss, rv in zip(s_m[::2], s_vals[::2], s_strs[::2], s_rvals[::2]):
    print(f"  α = {sm:+4.1f}σ -> yönlendirilmiş a = {ss:<9} | rastgele dik yön = {rv:.4f}")

# Görselleştirme
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

# Panel 1: Rocksalt Probing Hatasının Çözümü
ax = axes[0]
xs = np.arange(L)
ax.plot(xs, rs_old_mae, "o--", color="C3", lw=2, label="Eski Adam (weight_decay=0.1)")
ax.plot(xs, rs_ridge_split_mae, "s-", color="C0", lw=2, label="Düzeltilmiş RidgeCV (12/4 split)")
ax.plot(xs, rs_loocv_mae, "^-", color="C2", lw=2, label="RidgeCV LOOCV (16 kristal)")
ax.set_xticks(xs, [f"L{l}" for l in range(L)])
ax.set_ylabel("MAE (Å)"); ax.set_title("16 Kaya Tuzu: Lineer Sonda Hatasının Çözümü", fontweight="bold")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

# Panel 2: 45 Perovskit R² (a_pred ve r_avg)
ax = axes[1]
ax.plot(xs, pv_r2_a, "o-", color="C0", lw=2, label="a_pred (5-fold CV R²)")
ax.plot(xs, pv_r2_r, "s--", color="C1", lw=2, label="ort. katyon yarıçapı (5-fold CV R²)")
ax.set_xticks(xs, [f"L{l}" for l in range(L)])
ax.set_ylim(0, 1.05)
ax.set_ylabel("5-Fold CV R²"); ax.set_title("45 Kübik Perovskit: Doğrusal Okunabilirlik", fontweight="bold")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

# Panel 3: BaTiO3 Causal Linear Steering
ax = axes[2]
ax.plot(s_m, s_vals, "o-", color="C0", lw=2, label=f"L{en_iyi_L} kafes yönü (ρ={en_iyi_rho:+.2f})")
ax.plot(s_m, s_rvals, "x--", color="gray", lw=1.5, label="Rastgele dik yön (kontrol)")
ax.axhline(bto_base_a, color="C3", ls=":", lw=1.2, label=f"BaTiO3 baseline ({bto_base_a:.3f} Å)")
ax.set_xlabel("Yönlendirme Şiddeti (α / σ)")
ax.set_ylabel("Üretilen BaTiO3 _cell_length_a (Å)")
ax.set_title(f"BaTiO3 Nedensel Lineer Yönlendirme (L{en_iyi_L})", fontweight="bold")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

plt.suptitle("Deney K — Düzeltilmiş Lineer Probing ve Nedensel Fiziksel Yönlendirme", fontsize=13, fontweight="bold")
plt.tight_layout()
kayit_yolu = os.path.join(CIKTI, "K_probing_ve_yonlendirme.png")
plt.savefig(kayit_yolu, dpi=180, facecolor="white")
print(f"\nGrafik kaydedildi: {kayit_yolu}")
