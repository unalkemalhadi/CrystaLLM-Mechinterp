"""DENEY O: 25M (small) vs 200M (large) Simetri Faz Geçişi, Probing ve Lineer Yönlendirme.
1) BaTiO3 (a=b=8.8800): Pm-3m_sg <-> P4mm_sg ve Pm-3m_sg <-> Amm2_sg gizil faz geçişi (embedding
   interpolasyonu), MLP_l patching ve 6-alanlı simetri-anahtarı SDCA (Δsg head'leri).
2) 45 kübik perovskit (ABO3, Pm-3m_sg) üzerinde tüm katmanlarda 5-katlı CV RidgeCV lineer probing
   ve BaTiO3 üzerinde nedensel lineer yönlendirme (causal linear steering) + rastgele yön kontrolü.
"""
import gc
import os
import re
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from pymatgen.core import Composition
from crystallm._utils import get_atomic_props_block_for_formula
from ortak import model_yukle, batio3_prompt, kodla, deger_uret
from sdca_motor import ALANLAR, alan_maskeleri
from sdca_motor_hizli import hizli_batched_sdca_path

CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar")
os.makedirs(CIKTI, exist_ok=True)
i_sg = ALANLAR.index("sg")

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
    radii = []
    for line in props.splitlines():
        m = re.match(r"^\s*([A-Z][a-z]?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m and m.group(1) != "O":
            radii.append(float(m.group(3)))
    return f"data_{data_ad}\n{props}\n_symmetry_space_group_name_H-M Pm-3m_sg\n_cell_length_a ", float(np.mean(radii))


def model_faz_ve_yonlendirme(boyut):
    t0 = time.time()
    model, tok, cfg, device = model_yukle(boyut=boyut)
    L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
    T2I = tok.token_to_id
    id_8 = T2I["8"]

    print(f"\n==================== MODEL: {boyut.upper()} ({L}L, {H}H, d={C}) ====================")

    # --- Bölüm 1: Simetri Anahtarı & Gizil Faz Geçişi ---
    p_cub = batio3_prompt("Pm-3m_sg", 8.88, 8.88)
    p_tet = batio3_prompt("P4mm_sg", 8.88, 8.88)
    p_ort = batio3_prompt("Amm2_sg", 8.88, 8.88)
    c_cub = deger_uret(model, tok, p_cub, device)
    c_tet = deger_uret(model, tok, p_tet, device)
    c_ort = deger_uret(model, tok, p_ort, device)
    d_tet = c_tet[0] if c_tet and c_tet[0] in T2I and c_tet[0] != "8" else "4"
    id_tet = T2I[d_tet]
    print(f"a=b=8.8800 -> Pm-3m: {c_cub} | P4mm: {c_tet} (rakam='{d_tet}') | Amm2: {c_ort}")

    clean_ids = kodla(tok, p_cub, device)
    corr_ids = kodla(tok, p_tet, device)
    assert clean_ids.shape == corr_ids.shape
    fark = (clean_ids[0] != corr_ids[0]).nonzero(as_tuple=True)[0].tolist()
    assert len(fark) == 1
    sg_pos = fark[0]

    # MLP_l patching (Pm-3m -> P4mm, son pozisyon)
    clean_mlps = {}
    hks = [model.transformer.h[l].mlp.register_forward_hook(
        lambda m, i, o, l=l: clean_mlps.__setitem__(l, o[0, -1, :].detach().clone())) for l in range(L)]
    with torch.no_grad():
        clean_lg, _ = model(clean_ids)
    for hk in hks:
        hk.remove()
    with torch.no_grad():
        corr_lg, _ = model(corr_ids)

    def met(lg):
        s = lg[0, -1, :].detach().cpu()
        return (s[id_8] - s[id_tet]).item()

    d_clean, d_corr = met(clean_lg), met(corr_lg)
    mlp_recs = []
    for l in range(L):
        def mh(mod, inp, out, l=l):
            x = out.clone()
            x[0, -1, :] = clean_mlps[l]
            return x
        hk = model.transformer.h[l].mlp.register_forward_hook(mh)
        with torch.no_grad():
            lg, _ = model(corr_ids)
        hk.remove()
        mlp_recs.append((met(lg) - d_corr) / (d_clean - d_corr) * 100.0)
    print("MLP_l (son pos) patching kurtarma %:", [round(float(x), 1) for x in mlp_recs])

    # 6-alanlı Simetri SDCA (Pm-3m vs P4mm)
    ids_sym = torch.cat([clean_ids, corr_ids], dim=0)
    m_sym = alan_maskeleri(tok, ids_sym[0].cpu())
    res_sym = hizli_batched_sdca_path(model, tok, cfg, device, ids_sym, m_sym, [id_8, id_8], [id_tet, id_tet], collect_last_mlp=False)
    ds_cub = res_sym["delta_out"][0, :, :, i_sg]
    top_sg = sorted(((abs(ds_cub[l, h]), ds_cub[l, h], f"{l}.{h}") for l in range(L) for h in range(H)), reverse=True)[:6]
    print("Pm-3m_sg Top-6 Δ(sg) head'leri:", [(nm, round(float(v), 2)) for _, v, nm in top_sg])

    # Embedding interpolasyonu
    def faz_tara(sg_hedef, id_hedef):
        id1, id2 = T2I["Pm-3m_sg"], T2I[sg_hedef]
        with torch.no_grad():
            e1 = model.transformer.wte.weight[id1].detach().clone()
            e2 = model.transformer.wte.weight[id2].detach().clone()
        lamler = np.linspace(0.0, 1.0, 41)
        p8s, pts, diffs, uret = [], [], [], {}
        nl = T2I["\n"]
        for lam in lamler:
            e_mix = (1.0 - float(lam)) * e1 + float(lam) * e2
            def wh(mod, inp, out):
                x = out.clone()
                x[0, sg_pos, :] = e_mix
                return x
            hk = model.transformer.wte.register_forward_hook(wh)
            with torch.no_grad():
                lg, _ = model(clean_ids)
                s = lg[0, -1, :].detach().cpu()
                p = F.softmax(s, dim=-1)
                p8s.append(p[id_8].item())
                pts.append(p[id_hedef].item())
                diffs.append((s[id_8] - s[id_hedef]).item())
                if round(float(lam) * 10, 5).is_integer():
                    cur = clean_ids.clone()
                    toks = []
                    for _ in range(8):
                        glg, _ = model(cur)
                        nxt = int(glg[0, -1].argmax())
                        if nxt == nl:
                            break
                        toks.append(nxt)
                        cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
                    uret[round(float(lam), 1)] = tok.decode(toks)
            hk.remove()
        p8_arr = np.array(p8s)
        slope = float(np.max(np.abs(np.gradient(p8_arr, lamler))))
        lam_c = float(lamler[np.argmin(np.abs(np.array(diffs)))])
        return lamler, p8_arr, np.array(pts), lam_c, slope, uret

    lam_pt, p8_pt, pt_pt, lam_c_pt, slope_pt, ur_pt = faz_tara("P4mm_sg", id_tet)
    d_ort = c_ort[0] if c_ort and c_ort[0] in T2I and c_ort[0] != "8" else "3"
    lam_pa, p8_pa, _, lam_c_pa, slope_pa, ur_pa = faz_tara("Amm2_sg", T2I[d_ort])
    print(f"Faz geçişi Pm-3m->P4mm: λ_c={lam_c_pt:.3f} | max|dP8/dλ|={slope_pt:.2f} | λ->c: {ur_pt}")
    print(f"Faz geçişi Pm-3m->Amm2: λ_c={lam_c_pa:.3f} | max|dP8/dλ|={slope_pa:.2f} | λ->c: {ur_pa}")

    # --- Bölüm 2: 45 Perovskit Probing & BaTiO3 Causal Linear Steering ---
    pv_prompts, pv_ravg, pv_apred, pv_names = [], [], [], []
    for f in PEROV_FORMULAS:
        p, r_avg = perov_prompt_ve_ozellik(f)
        vs = deger_uret(model, tok, p, device)
        try:
            pv_apred.append(float(vs)); pv_prompts.append(p); pv_ravg.append(r_avg); pv_names.append(f)
        except ValueError:
            pass

    cache = {}
    acts = [[] for _ in range(L)]
    hks = [model.transformer.h[l].register_forward_hook(lambda m, i, o, l=l: cache.__setitem__(l, o[0, -1].detach().cpu()))
           for l in range(L)]
    with torch.no_grad():
        for p in pv_prompts:
            model(kodla(tok, p, device))
            for l in range(L):
                acts[l].append(cache[l].numpy())
    for hk in hks:
        hk.remove()
    X_pv = np.stack([np.stack(acts[l]) for l in range(L)])  # [L, N, C]
    y_a, y_r = np.array(pv_apred), np.array(pv_ravg)

    alphas = np.logspace(-2, 5, 30)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2_a_list, mae_a_list, r2_r_list = [], [], []
    for l in range(L):
        Xl = X_pv[l]
        oa, orr = np.zeros(len(pv_names)), np.zeros(len(pv_names))
        for tr, te in kf.split(Xl):
            pa = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xl[tr], y_a[tr])
            pr = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xl[tr], y_r[tr])
            oa[te] = pa.predict(Xl[te]); orr[te] = pr.predict(Xl[te])
        r2_a_list.append(1.0 - np.sum((y_a - oa) ** 2) / np.sum((y_a - y_a.mean()) ** 2))
        mae_a_list.append(np.mean(np.abs(y_a - oa)))
        r2_r_list.append(1.0 - np.sum((y_r - orr) ** 2) / np.sum((y_r - y_r.mean()) ** 2))
    print(f"45 Perovskit Probing (a_pred R²): min={min(r2_a_list):.3f}, max={max(r2_a_list):.3f} (L{int(np.argmax(r2_a_list))}), "
          f"MAE min={min(mae_a_list):.4f} Å | r_avg R² max={max(r2_r_list):.3f}")

    # BaTiO3 Steering
    bto_idx = pv_names.index("BaTiO3")
    bto_prompt = pv_prompts[bto_idx]
    bto_plen = kodla(tok, bto_prompt, device).shape[1]
    bto_base = y_a[bto_idx]
    keep = [i for i in range(len(pv_names)) if i != bto_idx]
    aday_katmanlar = [3, 4, 5] if L == 8 else [6, 8, 10, 12]
    sigmalar = np.linspace(-5.0, 5.0, 21)
    rng = np.random.default_rng(123)

    best_L, best_rho, best_data = None, -1.0, None
    for lc in aday_katmanlar:
        Xtr = X_pv[lc][keep]
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xtr, y_a[keep])
        w_raw = pipe.named_steps["ridgecv"].coef_ / pipe.named_steps["standardscaler"].scale_
        w_hat = w_raw / np.linalg.norm(w_raw)
        sigma = float((Xtr @ w_hat).std())
        w_dev = torch.tensor(w_hat, dtype=torch.float32, device=device)

        r_np = rng.standard_normal(C).astype(np.float32)
        r_np = r_np - (r_np @ w_hat) * w_hat
        r_dev = torch.tensor(r_np / np.linalg.norm(r_np), dtype=torch.float32, device=device)

        def steer(vec, a_val):
            def hk_fn(mod, inp, out):
                x = out.clone()
                x[:, bto_plen - 1:, :] = x[:, bto_plen - 1:, :] + a_val * vec
                return x
            hk = model.transformer.h[lc].register_forward_hook(hk_fn)
            s = deger_uret(model, tok, bto_prompt, device, max_tok=10)
            hk.remove()
            try:
                return float(s)
            except ValueError:
                return np.nan

        vals = [steer(w_dev, sm * sigma) for sm in sigmalar]
        rvals = [steer(r_dev, sm * sigma) for sm in sigmalar]
        valid = [(sm, v) for sm, v in zip(sigmalar, vals) if not np.isnan(v)]
        rho = float(spearmanr([x[0] for x in valid], [x[1] for x in valid]).statistic) if len(valid) >= 5 else 0.0
        va = [x[1] for x in valid]
        print(f"  Steering L{lc} (σ={sigma:.2f}): geçerli={len(valid)}/21 | [{min(va):.4f}, {max(va):.4f}] Å | ρ={rho:+.3f}")
        if rho > best_rho:
            best_rho = rho
            best_L = lc
            best_data = (sigmalar, np.array(vals), np.array(rvals), rho)

    print(f"Model {boyut} tamamlandı ({time.time() - t0:.1f} s).")
    sonuc = {
        "L": L, "lam_pt": lam_pt, "p8_pt": p8_pt, "lam_c_pt": lam_c_pt, "slope_pt": slope_pt,
        "ur_pt": ur_pt, "d_tet": d_tet, "mlp_recs": mlp_recs, "top_sg": top_sg,
        "r2_a": r2_a_list, "mae_a": mae_a_list, "r2_r": r2_r_list,
        "bto_base": bto_base, "best_L": best_L, "best_data": best_data,
    }
    del model, res_sym
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return sonuc


o25 = model_faz_ve_yonlendirme("small")
o200 = model_faz_ve_yonlendirme("large")

# ==============================================================================
# GÖRSEL O: 25M vs 200M Faz Geçişi, Lineer Probing ve Nedensel Yönlendirme
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))

# Panel 1: Gizil Faz Geçişi (Pm-3m -> P4mm)
ax = axes[0]
ax.plot(o25["lam_pt"], o25["p8_pt"], "o-", color="C0", ms=3.5, lw=2,
        label=f"25M: P('8'), λ_c≈{o25['lam_c_pt']:.2f}, diklik={o25['slope_pt']:.1f}")
ax.plot(o200["lam_pt"], o200["p8_pt"], "s-", color="C1", ms=3.5, lw=2,
        label=f"200M: P('8'), λ_c≈{o200['lam_c_pt']:.2f}, diklik={o200['slope_pt']:.1f}")
ax.set_xlabel("İnterpolasyon λ (0 = Pm-3m_sg, 1 = P4mm_sg)")
ax.set_ylabel("P('8' kopyalama modu)")
ax.set_title("BaTiO3 Gizil Faz Geçişi (25M vs 200M)", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel 2: 45 Perovskit Lineer Probing R² vs Göreceli Derinlik
ax = axes[1]
x25 = np.linspace(0, 1, o25["L"])
x200 = np.linspace(0, 1, o200["L"])
ax.plot(x25, o25["r2_a"], "o-", color="C0", lw=2, label="25M a_pred R²")
ax.plot(x200, o200["r2_a"], "s-", color="C1", lw=2, label="200M a_pred R²")
ax.plot(x25, o25["r2_r"], "o--", color="C0", alpha=0.5, lw=1.5, label="25M r_avg R²")
ax.plot(x200, o200["r2_r"], "s--", color="C1", alpha=0.5, lw=1.5, label="200M r_avg R²")
ax.set_xlabel("Göreceli Katman Derinliği l / (L − 1)")
ax.set_ylabel("5-Fold CV R²")
ax.set_ylim(0.5, 1.02)
ax.set_title("45 Perovskit Doğrusal Okunabilirlik (25M vs 200M)", fontweight="bold")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# Panel 3: BaTiO3 Nedensel Lineer Yönlendirme
ax = axes[2]
sm25, v25, rv25, rho25 = o25["best_data"]
sm200, v200, rv200, rho200 = o200["best_data"]
ax.plot(sm25, v25, "o-", color="C0", lw=2, label=f"25M L{o25['best_L']} (ρ={rho25:+.3f})")
ax.plot(sm25, rv25, "x:", color="C0", alpha=0.5, lw=1.2, label="25M rastgele kontrol")
ax.plot(sm200, v200, "s-", color="C1", lw=2, label=f"200M L{o200['best_L']} (ρ={rho200:+.3f})")
ax.plot(sm200, rv200, "x:", color="C1", alpha=0.5, lw=1.2, label="200M rastgele kontrol")
ax.set_xlabel("Yönlendirme Şiddeti (α / σ)")
ax.set_ylabel("Üretilen BaTiO3 _cell_length_a (Å)")
ax.set_title("BaTiO3 Nedensel Lineer Yönlendirme (25M vs 200M)", fontweight="bold")
ax.legend(fontsize=7.8); ax.grid(alpha=0.3)

plt.suptitle("Deney O — 25M vs 200M: Simetri Faz Geçişi, Lineer Temsil ve Fiziksel Yönlendirme", fontsize=13, fontweight="bold")
plt.tight_layout()
kayit_yolu = os.path.join(CIKTI, "O_25m_vs_200m_faz_ve_yonlendirme.png")
plt.savefig(kayit_yolu, dpi=180, facecolor="white")
print(f"\nGrafik kaydedildi: {kayit_yolu}")
