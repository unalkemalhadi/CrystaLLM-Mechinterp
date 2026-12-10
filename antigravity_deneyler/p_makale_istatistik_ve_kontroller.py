"""DENEY P: ICML/ICLR/NeurIPS Makale İstatistikleri, Taban Çizgileri ve Hakem Kontrolleri.
Tüm ham verileri makale/veriler/makale_verileri.npz ve makale_ozet.json dosyalarına kaydeder:
  1) 5-Taban Çizgisi Kıyaslaması vs SDCA (Raw Attention, Kobayashi Value-Norm, Head DLA,
     Whole-Head Zero-Ablation, Whole-Head Mean-Ablation) — Spearman ρ, Pearson r, Top-k Recall.
  2) Asimetrik Kaynak-Alan Müdahalesinde 10,000-örneklemli Bootstrap %95 Güven Aralıkları ve
     Wilcoxon Eşleştirilmiş İşaretli Sıra (Paired Wilcoxon) p-değerleri.
  3) 25M ve 200M için 4 koşulda (BaTiO3, BaTiO3-swap, NaCl, Si) çapraz-aile SDCA evrenselliği.
  4) 45 Perovskit Probing, Gizil Faz Geçişi (Pm-3m <-> P4mm) ve 8-Perovskit Leave-One-Out
     Nedensel Lineer Yönlendirme (25M L4 & 200M L12) + rastgele dik yön kontrolü.
"""
import gc
import json
import os
import re
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from pymatgen.core import Composition
from crystallm._utils import get_atomic_props_block_for_formula
from ortak import model_yukle, batio3_prompt, kafes_prompt, deger_uret, kodla, kaynak_etiketi
from sdca_motor import ALANLAR, alan_maskeleri, ciftler_hazirla
from sdca_motor_hizli import hizli_batched_sdca_path

BURASI = os.path.dirname(os.path.abspath(__file__))
VERI_DIR = os.path.join(BURASI, "makale", "veriler")
os.makedirs(VERI_DIR, exist_ok=True)
os.makedirs(os.path.join(BURASI, "makale", "figures"), exist_ok=True)

CIFTLER = [(A, B) for A in range(3, 10) for B in range(3, 10) if A != B]
i_a, i_b = ALANLAR.index("cell_a"), ALANLAR.index("cell_b")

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
LOO_PEROVS = ["BaTiO3", "SrTiO3", "CaTiO3", "BaZrO3", "SrZrO3", "KNbO3", "LaAlO3", "BaSnO3"]


def bootstrap_ci(arr, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_stats(a, b, n_boot=10000):
    diff = np.asarray(a) - np.asarray(b)
    m, lo, hi = bootstrap_ci(diff, n_boot=n_boot)
    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    return {"mean_diff": m, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p}


def topk_recall(pred_score, true_score, k):
    p_top = set(np.argsort(-pred_score)[:k].tolist())
    t_top = set(np.argsort(-true_score)[:k].tolist())
    return float(len(p_top & t_top) / k)


def davranis_say(model, tok, device, prompt_fn, dA="1357", dB="2468"):
    say = dict(saf_a=0, saf_b=0, hib_ba=0, hib_ab=0, diger=0, tmax=0, tb=0)
    for A, B in CIFTLER:
        a_s, b_s = f"{A}.{dA}", f"{B}.{dB}"
        c = deger_uret(model, tok, prompt_fn(a_s, b_s), device)
        if len(c) != 6 or c[1] != ".":
            say["diger"] += 1
            continue
        et = kaynak_etiketi(c, a_s, b_s)
        tam, ond = et[0], et[2:6]
        say["tmax"] += (c[0] == str(max(A, B)))
        say["tb"] += (tam == "b")
        if tam == "a" and ond == "aaaa":
            say["saf_a"] += 1
        elif tam == "b" and ond == "bbbb":
            say["saf_b"] += 1
        elif tam == "b" and ond == "aaaa":
            say["hib_ba"] += 1
        elif tam == "a" and ond == "bbbb":
            say["hib_ab"] += 1
        else:
            say["diger"] += 1
    return {k: float(v / len(CIFTLER)) for k, v in say.items()}


def k2_batch_olustur(model, tok, device, prompt_fn, dA="1357", dB="2468"):
    ids_k1, _ = ciftler_hazirla(tok, prompt_fn, CIFTLER, device)
    with torch.no_grad():
        lg_k1, _ = model(ids_k1)
    c_ints = [tok.decode([tid]) for tid in lg_k1[:, -1, :].argmax(dim=-1).cpu().tolist()]
    gecerli = [(i, c, A, B) for i, (c, (A, B)) in enumerate(zip(c_ints, CIFTLER)) if c in (str(A), str(B))]
    k2_list = [tok.encode(tok.tokenize_cif(prompt_fn(f"{A}.{dA}", f"{B}.{dB}") + c + "."))
               for _, c, A, B in gecerli]
    assert len({len(x) for x in k2_list}) == 1
    ids_k2 = torch.tensor(k2_list, dtype=torch.long, device=device)
    m_k2 = alan_maskeleri(tok, ids_k2[0].cpu())
    is_hib = np.array([c == str(B) for _, c, _, B in gecerli])
    return ids_k2, m_k2, is_hib


def perov_prompt_ve_ozellik(formula):
    comp = Composition(formula)
    data_ad = comp.formula.replace(" ", "")
    props = re.sub(r"^[ \t]+|[ \t]+$", "", get_atomic_props_block_for_formula(data_ad), flags=re.MULTILINE)
    radii = []
    for line in props.splitlines():
        m = re.match(r"^\s*([A-Z][a-z]?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m and m.group(1) != "O":
            radii.append(float(m.group(3)))
    return f"data_{data_ad}\n{props}\n_symmetry_space_group_name_H-M Pm-3m_sg\n_cell_length_a ", float(np.mean(radii))


def model_tam_paket(boyut):
    t0 = time.time()
    model, tok, cfg, device = model_yukle(boyut=boyut)
    L, H, C = cfg.n_layer, cfg.n_head, cfg.n_embd
    HS = C // H
    last_l = L - 1
    T2I = tok.token_to_id
    id_1, id_2 = T2I["1"], T2I["2"]

    print(f"\n==================== DENEY P: {boyut.upper()} ({L}L, {H}H, d={C}) ====================")
    # 1. BaTiO3 Pm-3m_sg ana K2 SDCA-Path + Mean-Ablation + Kobayashi Value-Norm
    bto_fn = lambda a, b: batio3_prompt("Pm-3m_sg", float(a), float(b))
    dav_orig = davranis_say(model, tok, device, bto_fn, "1357", "2468")
    dav_swap = davranis_say(model, tok, device, bto_fn, "2468", "1357")
    print("BaTiO3 davranış (orijinal):", {k: round(v, 3) for k, v in dav_orig.items()})
    print("BaTiO3 davranış (takas)   :", {k: round(v, 3) for k, v in dav_swap.items()})

    ids_k2, m_k2, is_hib = k2_batch_olustur(model, tok, device, bto_fn, "1357", "2468")
    Bv = ids_k2.shape[0]
    res_bto = hizli_batched_sdca_path(
        model, tok, cfg, device, ids_k2, m_k2, [id_1] * Bv, [id_2] * Bv,
        gruplar={"all": np.ones(Bv, dtype=bool), "hibrit": is_hib, "c_int_A": ~is_hib},
        collect_last_mlp=True, compute_mean_ablation=True,
    )
    print(f"BaTiO3 K2 SDCA-Path: n_val={Bv}, n_hib={is_hib.sum()} | additivity={res_bto['max_hata']:.2e} | suffix_err={res_bto['fast_verify_err']:.2e}")

    sub_mask = is_hib if is_hib.sum() >= 5 else np.ones(Bv, dtype=bool)
    sub_ad = "hibrit" if is_hib.sum() >= 5 else "all"

    # 5-Baseline benchmark (hem alt küme hem tüm çiftler üzerinde)
    d_out_sub = res_bto["delta_out"][sub_mask].mean(axis=0)        # [L, H, 6]
    d_out_all = res_bto["delta_out"].mean(axis=0)
    S_tot_all = np.abs(d_out_all).sum(axis=-1)
    S_ab = np.abs(d_out_sub[:, :, i_a]) + np.abs(d_out_sub[:, :, i_b])
    ToW = np.where(d_out_sub[:, :, i_a] * d_out_sub[:, :, i_b] < 0,
                   np.minimum(np.abs(d_out_sub[:, :, i_a]), np.abs(d_out_sub[:, :, i_b])), 0.0)

    att_sub = res_bto["att_field"][sub_mask].mean(axis=0)
    vn_sub = res_bto["vnorm_field"][sub_mask].mean(axis=0)
    hdla_sub = np.abs(res_bto["head_dla"][sub_mask].mean(axis=0))
    za_sub = np.abs(res_bto["delta_za"][sub_mask].mean(axis=0))
    ma_sub = np.abs(res_bto["delta_ma"][sub_mask].mean(axis=0))

    baselines = {
        "Raw Attention (a+b)": (att_sub[:, :, i_a] + att_sub[:, :, i_b], np.minimum(att_sub[:, :, i_a], att_sub[:, :, i_b])),
        "Kobayashi Value-Norm (a+b)": (vn_sub[:, :, i_a] + vn_sub[:, :, i_b], np.minimum(vn_sub[:, :, i_a], vn_sub[:, :, i_b])),
        "Head DLA (|DLA|)": (hdla_sub, hdla_sub),
        "Zero-Ablation (|Δ_ZA|)": (za_sub, za_sub),
        "Mean-Ablation (|Δ_MA|)": (ma_sub, ma_sub),
    }
    bench_res = {}
    print(f"\n5-Taban Çizgisi Kıyaslaması ({sub_ad}, n={sub_mask.sum()}):")
    print(f"{'Yöntem':<28}{'ρ(S_ab)':>9}{'r(S_ab)':>9}{'Top8-Rec':>10}{'ρ(ToW)':>9}{'Top5-ToW':>10}")
    for b_ad, (sc_sum, sc_min) in baselines.items():
        rho_s = float(spearmanr(sc_sum.flatten(), S_ab.flatten()).statistic)
        r_s = float(pearsonr(sc_sum.flatten(), S_ab.flatten()).statistic)
        rec8 = topk_recall(sc_sum.flatten(), S_ab.flatten(), 8)
        rho_t = float(spearmanr(sc_min.flatten(), ToW.flatten()).statistic)
        rec5 = topk_recall(sc_min.flatten(), ToW.flatten(), 5)
        bench_res[b_ad] = {"rho_Sab": rho_s, "r_Sab": r_s, "top8_Sab": rec8, "rho_ToW": rho_t, "top5_ToW": rec5}
        print(f"{b_ad:<28}{rho_s:>9.3f}{r_s:>9.3f}{rec8:>10.2f}{rho_t:>9.3f}{rec5:>10.2f}")

    # 2. Asimetrik Kaynak-Alan Müdahalesi + Bootstrap CI + Wilcoxon
    def asimetrik_paket(ids_batch, z_full_b, z_alan_b, heads_list, pos_tok_id, neg_tok_id):
        Bh = ids_batch.shape[0]
        def eval_cond(mod_tip):
            hooks_m = []
            if mod_tip is not None:
                by_l = {}
                for l, h in heads_list:
                    by_l.setdefault(l, []).append(h)
                for l, hs_l in by_l.items():
                    st = z_full_b[l].to(device) if mod_tip == "za" else z_alan_b[mod_tip][l].to(device)
                    def mk(hs_cur, st_cur):
                        def ph(mod, inp):
                            x = inp[0].clone()
                            xh = x.view(Bh, -1, H, HS)
                            for h_i in hs_cur:
                                xh[:, -1, h_i, :] = xh[:, -1, h_i, :] - st_cur[:, h_i, :]
                            return (xh.view(Bh, -1, C),)
                        return ph
                    hooks_m.append(model.transformer.h[l].attn.c_proj.register_forward_pre_hook(mk(hs_l, st)))
            with torch.no_grad():
                lg, _ = model(ids_batch)
            for hk in hooks_m:
                hk.remove()
            s = lg[:, -1, :].detach().cpu()
            return (s[:, pos_tok_id] - s[:, neg_tok_id]).numpy()

        arrs = {k: eval_cond(v) for k, v in [("Base", None), ("ZA", "za"), ("-cell_a", "cell_a"), ("-cell_b", "cell_b")]}
        stats = {}
        for k, arr in arrs.items():
            m, lo, hi = bootstrap_ci(arr)
            stats[k] = {"mean": m, "ci_lo": lo, "ci_hi": hi, "flip_pct": float((arr < 0).mean() * 100.0)}
        stats["p_za_vs_base"] = paired_stats(arrs["ZA"], arrs["Base"])
        stats["p_a_vs_base"] = paired_stats(arrs["-cell_a"], arrs["Base"])
        stats["p_b_vs_base"] = paired_stats(arrs["-cell_b"], arrs["Base"])
        stats["p_b_vs_a"] = paired_stats(arrs["-cell_b"], arrs["-cell_a"])
        return stats

    kilit_cift = [(5, 1), (5, 7)] if boyut == "small" else [(12, 6), (10, 1)]
    zf_sub = {l: v[sub_mask] for l, v in res_bto["z_full"].items()}
    za_sub_d = {g: {l: v[sub_mask] for l, v in d.items()} for g, d in res_bto["z_alan"].items()}
    asim_bto = asimetrik_paket(ids_k2[sub_mask], zf_sub, za_sub_d, kilit_cift, id_1, id_2)
    print(f"\nAsimetrik Müdahale {kilit_cift} (BaTiO3, n={sub_mask.sum()}):")
    for k in ["Base", "ZA", "-cell_a", "-cell_b"]:
        st = asim_bto[k]
        print(f"  {k:<8}: {st['mean']:+6.3f} [{st['ci_lo']:+6.3f}, {st['ci_hi']:+6.3f}] | flip={st['flip_pct']:5.1f}%")
    print(f"  Wilcoxon p: (-cell_a vs Base)={asim_bto['p_a_vs_base']['wilcoxon_p']:.2e}, "
          f"(-cell_b vs Base)={asim_bto['p_b_vs_base']['wilcoxon_p']:.2e}, "
          f"(ZA vs Base)={asim_bto['p_za_vs_base']['wilcoxon_p']:.2e}")

    # 3. 4 Koşulda Çapraz-Aile & Ondalık Takas Evrenselliği
    kosul_tanim = [
        ("BaTiO3", bto_fn, "1357", "2468", id_1, id_2),
        ("BaTiO3_swap", bto_fn, "2468", "1357", id_2, id_1),
        ("NaCl", lambda a, b: kafes_prompt("Na4Cl4", "NaCl", "Fm-3m_sg", a, b), "1357", "2468", id_1, id_2),
        ("Si", lambda a, b: kafes_prompt("Si8", "Si", "Fd-3m_sg", a, b), "1357", "2468", id_1, id_2),
    ]
    cross_res = {"BaTiO3": {"d_all": d_out_all, "d_sub": d_out_sub, "asim": asim_bto, "dav": dav_orig}}
    for cad, pfn, dA, dB, pid, nid in kosul_tanim[1:]:
        dav_c = davranis_say(model, tok, device, pfn, dA, dB)
        ids_c, m_c, hib_c = k2_batch_olustur(model, tok, device, pfn, dA, dB)
        Bc = ids_c.shape[0]
        rc = hizli_batched_sdca_path(model, tok, cfg, device, ids_c, m_c, [pid] * Bc, [nid] * Bc, collect_last_mlp=False)
        sm_c = hib_c if (boyut == "small" and hib_c.sum() >= 5) else np.ones(Bc, dtype=bool)
        zf_c = {l: v[sm_c] for l, v in rc["z_full"].items()}
        za_c = {g: {l: v[sm_c] for l, v in d.items()} for g, d in rc["z_alan"].items()}
        asim_c = asimetrik_paket(ids_c[sm_c], zf_c, za_c, kilit_cift, pid, nid)
        cross_res[cad] = {
            "d_all": rc["delta_out"].mean(axis=0),
            "d_sub": rc["delta_out"][sm_c].mean(axis=0),
            "asim": asim_c,
            "dav": dav_c,
            "n_sub": int(sm_c.sum()),
        }
        print(f"  [{cad}] hib_ba={dav_c['hib_ba']:.2f}, hib_ab={dav_c['hib_ab']:.2f} | "
              f"Base={asim_c['Base']['mean']:+.2f}, ZA={asim_c['ZA']['mean']:+.2f}, "
              f"-a={asim_c['-cell_a']['mean']:+.2f}, -b={asim_c['-cell_b']['mean']:+.2f}")

    # Korelasyon matrisi (L*H x 2 [cell_a, cell_b])
    korelasyonlar = {}
    for c1 in ["BaTiO3", "BaTiO3_swap", "NaCl", "Si"]:
        for c2 in ["BaTiO3", "BaTiO3_swap", "NaCl", "Si"]:
            if c1 < c2:
                v1 = cross_res[c1]["d_all"][:, :, [i_a, i_b]].flatten()
                v2 = cross_res[c2]["d_all"][:, :, [i_a, i_b]].flatten()
                korelasyonlar[f"{c1}_vs_{c2}"] = float(pearsonr(v1, v2).statistic)
    print("Çapraz-koşul SDCA [cell_a, cell_b] korelasyonları:", {k: round(v, 3) for k, v in korelasyonlar.items()})

    # 4. Son-Blok Koşullu Ayrıştırma, SDCA-Path Top Kaynak/Nöron ve Top-k Seyreklik
    W_U = model.lm_head.weight.detach().cpu()
    ln_w = model.transformer.ln_f.weight.detach().cpu()
    bl = model.transformer.h[last_l]
    st_c = {}
    hks = [
        bl.register_forward_pre_hook(lambda m, i: st_c.__setitem__("pre", i[0][:, -1, :].detach().cpu())),
        bl.attn.register_forward_hook(lambda m, i, o: st_c.__setitem__("att", o[:, -1, :].detach().cpu())),
        bl.register_forward_hook(lambda m, i, o: st_c.__setitem__("post", o[:, -1, :].detach().cpu())),
    ]
    with torch.no_grad():
        model(ids_k2)
    for hk in hks:
        hk.remove()

    def lg_batch(v):
        sd = (v.var(dim=-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        vn = (v - v.mean(dim=-1, keepdim=True)) / sd * ln_w.unsqueeze(0)
        lg = vn @ W_U.T
        return (lg[:, id_1] - lg[:, id_2]).numpy()

    d_pre, d_att, d_post = lg_batch(st_c["pre"]), lg_batch(st_c["pre"] + st_c["att"]), lg_batch(st_c["post"])
    blok_override = {}
    for gad, gm in [("c_int==A", ~is_hib), ("c_int==B", is_hib)]:
        if np.any(gm):
            blok_override[gad] = [float(d_pre[gm].mean()), float(d_att[gm].mean()), float(d_post[gm].mean())]

    base_ndla_sub = res_bto["base_neuron_dla"][sub_mask].mean(axis=0)
    top_pos_n = np.argsort(-base_ndla_sub)[:8].tolist()
    top_neg_n = np.argsort(base_ndla_sub)[:5].tolist()
    sec_n = top_pos_n + top_neg_n
    kaynaklar = sorted(
        ((abs(d_out_sub[l, h, gi]), d_out_sub[l, h, gi], l, h, gi, f"{l}.{h}←{ALANLAR[gi]}")
         for l in range(L) for h in range(H) for gi in range(len(ALANLAR))),
        reverse=True,
    )[:10]
    gn = res_bto["group_neurons"][sub_ad]
    path_mat = np.array([[gn[l, h, gi, nid] for nid in sec_n] for _, _, l, h, gi, _ in kaynaklar])
    d_mlp_sub = res_bto["delta_mlp_sum"][sub_mask].mean(axis=0)
    med_out = np.array([x[1] for x in kaynaklar])
    med_mlp = np.array([d_mlp_sub[x[2], x[3], x[4]] for x in kaynaklar])

    # Top-k nöron seyreklik
    pos_sirali = np.argsort(-base_ndla_sub).tolist()
    ks = [0, 1, 3, 5, 10, 20, 40, 100]
    k_diffs, k_flips = [], []
    sub_ids = ids_k2[sub_mask]
    for k in ks:
        idx_t = torch.tensor(pos_sirali[:k], dtype=torch.long, device=device)
        def nhk(mod, inp):
            x = inp[0].clone()
            if len(idx_t) > 0:
                x[:, -1, idx_t] = 0.0
            return (x,)
        hk = bl.mlp.c_proj.register_forward_pre_hook(nhk)
        with torch.no_grad():
            lg, _ = model(sub_ids)
        hk.remove()
        s = lg[:, -1, :].detach().cpu()
        df = (s[:, id_1] - s[:, id_2]).numpy()
        k_diffs.append(float(df.mean())); k_flips.append(float((df < 0).mean() * 100.0))

    # 5. Gizil Faz Geçişi (Pm-3m <-> P4mm, a=b=8.8800)
    p_cub = batio3_prompt("Pm-3m_sg", 8.88, 8.88)
    p_tet = batio3_prompt("P4mm_sg", 8.88, 8.88)
    clean_ids = kodla(tok, p_cub, device)
    corr_ids = kodla(tok, p_tet, device)
    sg_pos = (clean_ids[0] != corr_ids[0]).nonzero(as_tuple=True)[0].item()
    id_8 = T2I["8"]
    with torch.no_grad():
        e1 = model.transformer.wte.weight[T2I["Pm-3m_sg"]].detach().clone()
        e2 = model.transformer.wte.weight[T2I["P4mm_sg"]].detach().clone()
    lamler = np.linspace(0.0, 1.0, 41)
    p8_curve = []
    for lam in lamler:
        e_mix = (1.0 - float(lam)) * e1 + float(lam) * e2
        hk = model.transformer.wte.register_forward_hook(
            lambda m, i, o: o.index_copy(1, torch.tensor([sg_pos], device=device), e_mix.view(1, 1, C)))
        with torch.no_grad():
            lg, _ = model(clean_ids)
        hk.remove()
        p8_curve.append(float(F.softmax(lg[0, -1, :].detach().cpu(), dim=-1)[id_8].item()))

    # 6. 45 Perovskit Probing & 8-Perovskit Leave-One-Out Steering
    pv_prompts, pv_ravg, pv_apred, pv_names = [], [], [], []
    for f in PEROV_FORMULAS:
        p, r_avg = perov_prompt_ve_ozellik(f)
        pv_prompts.append(p); pv_ravg.append(r_avg); pv_names.append(f)
        pv_apred.append(float(deger_uret(model, tok, p, device)))

    cache_pv = {}
    acts_pv = [[] for _ in range(L)]
    hks_pv = [model.transformer.h[l].register_forward_hook(lambda m, i, o, l=l: cache_pv.__setitem__(l, o[0, -1].detach().cpu()))
              for l in range(L)]
    with torch.no_grad():
        for p in pv_prompts:
            model(kodla(tok, p, device))
            for l in range(L):
                acts_pv[l].append(cache_pv[l].numpy())
    for hk in hks_pv:
        hk.remove()
    X_pv = np.stack([np.stack(acts_pv[l]) for l in range(L)])  # [L, 45, C]
    y_a, y_r = np.array(pv_apred), np.array(pv_ravg)

    alphas = np.logspace(-2, 5, 30)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2_a_list, r2_r_list = [], []
    for l in range(L):
        Xl = X_pv[l]
        oa, orr = np.zeros(len(pv_names)), np.zeros(len(pv_names))
        for tr, te in kf.split(Xl):
            oa[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xl[tr], y_a[tr]).predict(Xl[te])
            orr[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xl[tr], y_r[tr]).predict(Xl[te])
        r2_a_list.append(float(1.0 - np.sum((y_a - oa) ** 2) / np.sum((y_a - y_a.mean()) ** 2)))
        r2_r_list.append(float(1.0 - np.sum((y_r - orr) ** 2) / np.sum((y_r - y_r.mean()) ** 2)))

    # 8-Perovskit Leave-One-Out Steering (25M -> L4, 200M -> L12)
    steer_L = 4 if boyut == "small" else 12
    sigmalar = np.linspace(-4.0, 4.0, 17)
    rng = np.random.default_rng(123)
    loo_sonuc = {}
    print(f"\n8-Perovskit Leave-One-Out Steering (L{steer_L}):")
    for f_tgt in LOO_PEROVS:
        idx_t = pv_names.index(f_tgt)
        keep = [i for i in range(len(pv_names)) if i != idx_t]
        Xtr = X_pv[steer_L][keep]
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xtr, y_a[keep])
        w_raw = pipe.named_steps["ridgecv"].coef_ / pipe.named_steps["standardscaler"].scale_
        w_hat = w_raw / np.linalg.norm(w_raw)
        sigma = float((Xtr @ w_hat).std())
        w_dev = torch.tensor(w_hat, dtype=torch.float32, device=device)

        r_np = rng.standard_normal(C).astype(np.float32)
        r_np = r_np - (r_np @ w_hat) * w_hat
        r_dev = torch.tensor(r_np / np.linalg.norm(r_np), dtype=torch.float32, device=device)

        p_tgt = pv_prompts[idx_t]
        plen = kodla(tok, p_tgt, device).shape[1]

        def steer_run(vec, aval):
            def hf(mod, inp, out):
                x = out.clone()
                x[:, plen - 1:, :] = x[:, plen - 1:, :] + aval * vec
                return x
            hk = model.transformer.h[steer_L].register_forward_hook(hf)
            s = deger_uret(model, tok, p_tgt, device, max_tok=10)
            hk.remove()
            try:
                return float(s)
            except ValueError:
                return np.nan

        sv = [steer_run(w_dev, sm * sigma) for sm in sigmalar]
        rv = [steer_run(r_dev, sm * sigma) for sm in sigmalar]
        val_s = [(sm, v) for sm, v in zip(sigmalar, sv) if not np.isnan(v)]
        val_r = [(sm, v) for sm, v in zip(sigmalar, rv) if not np.isnan(v)]
        rho_s = float(spearmanr([x[0] for x in val_s], [x[1] for x in val_s]).statistic) if len(val_s) >= 5 else 0.0
        rho_r = float(spearmanr([x[0] for x in val_r], [x[1] for x in val_r]).statistic) if len(val_r) >= 5 and np.std([x[1] for x in val_r]) > 1e-8 else 0.0
        vs_arr = [x[1] for x in val_s]
        vr_arr = [x[1] for x in val_r]
        span_s = float(max(vs_arr) - min(vs_arr))
        span_r = float(max(vr_arr) - min(vr_arr))
        loo_sonuc[f_tgt] = {
            "base": float(y_a[idx_t]), "min": float(min(vs_arr)), "max": float(max(vs_arr)),
            "span": span_s, "rho": rho_s, "valid": len(val_s),
            "rand_span": span_r, "rand_rho": rho_r, "vals": sv, "rand_vals": rv,
        }
        print(f"  {f_tgt:<8}: base={y_a[idx_t]:.4f} | [{min(vs_arr):.4f}, {max(vs_arr):.4f}] (span={span_s:.3f} Å, ρ={rho_s:+.3f}) | "
              f"rand span={span_r:.3f} Å (ρ={rho_r:+.3f})")

    rhos_s = np.array([loo_sonuc[f]["rho"] for f in LOO_PEROVS])
    rhos_r = np.array([abs(loo_sonuc[f]["rand_rho"]) for f in LOO_PEROVS])
    spans_s = np.array([loo_sonuc[f]["span"] for f in LOO_PEROVS])
    spans_r = np.array([loo_sonuc[f]["rand_span"] for f in LOO_PEROVS])
    p_rho = float(wilcoxon(rhos_s - rhos_r).pvalue)
    p_span = float(wilcoxon(spans_s - spans_r).pvalue)
    print(f"8-Perovskit Özet (L{steer_L}): Ort ρ={rhos_s.mean():.3f}±{rhos_s.std():.3f} vs |ρ_rand|={rhos_r.mean():.3f}±{rhos_r.std():.3f} (Wilcoxon p={p_rho:.4f}) | "
          f"Ort span={spans_s.mean():.3f} vs {spans_r.mean():.3f} Å (p={p_span:.4f})")

    paket = {
        "L": L, "H": H, "C": C, "sub_ad": sub_ad, "n_val": int(Bv), "n_hib": int(is_hib.sum()),
        "bench": bench_res, "asim_bto": asim_bto, "korelasyonlar": korelasyonlar,
        "blok_override": blok_override, "ks": ks, "k_diffs": k_diffs, "k_flips": k_flips,
        "r2_a": r2_a_list, "r2_r": r2_r_list, "steer_L": steer_L,
        "loo_sonuc": {k: {kk: vv for kk, vv in d.items() if kk not in ("vals", "rand_vals")} for k, d in loo_sonuc.items()},
        "loo_summary": {"mean_rho": float(rhos_s.mean()), "std_rho": float(rhos_s.std()),
                        "mean_rand_abs_rho": float(rhos_r.mean()), "p_rho": p_rho,
                        "mean_span": float(spans_s.mean()), "mean_rand_span": float(spans_r.mean()), "p_span": p_span},
        "cross_ozet": {k: {"dav": v["dav"], "asim": v["asim"]} for k, v in cross_res.items()},
        "top_kaynak_labels": [x[5] for x in kaynaklar],
        "top_neuron_labels": [f"n{nid}(+)" for nid in top_pos_n] + [f"n{nid}(-)" for nid in top_neg_n],
        "n_pos_n": len(top_pos_n),
        "additivity": float(res_bto["max_hata"]), "suffix_err": float(res_bto["fast_verify_err"]),
        "sure_s": float(time.time() - t0),
    }
    diziler = {
        f"{boyut}_d_out_all": d_out_all,
        f"{boyut}_d_out_sub": d_out_sub,
        f"{boyut}_d_za_all": res_bto["delta_za"].mean(axis=0),
        f"{boyut}_d_za_sub": res_bto["delta_za"][sub_mask].mean(axis=0),
        f"{boyut}_katman_profil": S_tot_all.sum(axis=1),
        f"{boyut}_path_mat": path_mat,
        f"{boyut}_med_out": med_out,
        f"{boyut}_med_mlp": med_mlp,
        f"{boyut}_lamler": lamler,
        f"{boyut}_p8_curve": np.array(p8_curve),
        f"{boyut}_sigmalar": sigmalar,
        **{f"{boyut}_loo_vals_{f}": np.array(loo_sonuc[f]["vals"]) for f in LOO_PEROVS},
        **{f"{boyut}_loo_rvals_{f}": np.array(loo_sonuc[f]["rand_vals"]) for f in LOO_PEROVS},
    }

    del model, res_bto, cross_res
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return paket, diziler


p25, d25 = model_tam_paket("small")
p200, d200 = model_tam_paket("large")

ozet = {"small": p25, "large": p200}
with open(os.path.join(VERI_DIR, "makale_ozet.json"), "w") as f:
    json.dump(ozet, f, indent=2)
np.savez(os.path.join(VERI_DIR, "makale_verileri.npz"), **d25, **d200)
print(f"\nKaydedildi: {VERI_DIR}/makale_ozet.json ve makale_verileri.npz")
