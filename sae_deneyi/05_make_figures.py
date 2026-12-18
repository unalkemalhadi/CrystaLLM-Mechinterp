"""Step 5: Generate 3 clean, self-explanatory Turkish figures for RAPOR.md."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SAE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SAE_DIR, "results")
FIGURES_DIR = os.path.join(SAE_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})

with open(os.path.join(RESULTS_DIR, "train_metrics.json")) as f:
    train_m = json.load(f)
with open(os.path.join(RESULTS_DIR, "feature_analysis.json")) as f:
    feat_a = json.load(f)
with open(os.path.join(RESULTS_DIR, "causal_check.json")) as f:
    causal = json.load(f)


# ======================================================================
# FIGURE 1: SAE Training Quality + CIF Section Specialization
# ======================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

# Panel A: Training curve
hist = train_m["history"]
epochs = [h["epoch"] for h in hist]
r2s = [h["test_r2"] * 100 for h in hist]
coss = [h["test_cos"] * 100 for h in hist]

ax = axes[0]
ax.plot(epochs, r2s, "o-", color="#1f77b4", lw=2.2, ms=5, label="Açıklanan Varyans (Test R²)")
ax.plot(epochs, coss, "s--", color="#2ca02c", lw=2.0, ms=4.5, label="Kosinüs Benzerliği (×100)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Yüzde (%)")
ax.set_title("(a) TopK SAE Eğitim Kalitesi (Test Seti: 600 Kristal)")
ax.set_ylim(83, 98.5)
ax.grid(alpha=0.25)
ax.legend(loc="lower right", frameon=True)

live = train_m["live_model_fidelity"]
box_txt = (
    f"Canlı Model Sadakati (L5):\n"
    f"• Loss Recovered: %{live['loss_recovered_vs_mean_all']*100:.2f}\n"
    f"• Top-1 Uyum: %{live['top1_agreement_all']*100:.2f}\n"
    f"• Aktif Özellik: 2048/2048 (%100)\n"
    f"• Seyreklik: 16/2048 (%0.78)"
)
ax.text(
    0.36, 0.25, box_txt, transform=ax.transAxes, fontsize=9,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#f4f7fb", edgecolor="#9bb7d4"),
)

# Panel B: Section specialization
sec_labels_tr = {
    "atom_site_coords": "Atom Koordinatları (3B)",
    "atomic_props": "Atomik Özellik Tablosu",
    "cell_lengths": "Kafes Uzunlukları (a,b,c)",
    "sym_and_meta": "Hacim / Z / Tablo No",
    "cell_angles": "Kafes Açıları (α,β,γ)",
    "sym_ops": "Simetri İşlemleri",
    "formula_header": "Formül Başlığı",
    "atom_site_header": "Koordinat Başlıkları",
    "space_group": "Uzay Grubu Satırı",
}
sec_sum = feat_a["section_summary"]
order = sorted(sec_sum.keys(), key=lambda k: sec_sum[k]["n_dominant_features"])
y_pos = np.arange(len(order))
n_dom = [sec_sum[k]["n_dominant_features"] for k in order]
n_p70 = [sec_sum[k]["n_purity_ge_70"] for k in order]
labels = [sec_labels_tr[k] for k in order]

ax = axes[1]
ax.barh(y_pos, n_dom, color="#c6dbef", edgecolor="#6baed6", label="Baskın Özellik Sayısı")
ax.barh(y_pos, n_p70, color="#2171b5", label="Yüksek Saflıkta Uzman (≥ %70)")
ax.set_yticks(y_pos)
ax.set_yticklabels(labels)
ax.set_xlabel("SAE Özellik Sayısı (Toplam 2.048)")
ax.set_title("(b) 2.048 Özelliğin CIF Bölümlerine Dağılımı")
ax.grid(axis="x", alpha=0.25)
ax.legend(loc="lower right", frameon=True, fontsize=9)
for i, (tot, p70) in enumerate(zip(n_dom, n_p70)):
    ax.text(tot + 10, i, f"{tot}", va="center", fontsize=8.8, color="#222")
ax.set_xlim(0, max(n_dom) * 1.15)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig1_sae_kalite_ve_bolumler.png"), bbox_inches="tight")
plt.close()


# ======================================================================
# FIGURE 2: Discovered Crystallographic & Chemical Concepts (AUROC)
# ======================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

# Panel A: Crystal Systems + gamma=120
cs_map_tr = {
    "Cubic": "Kübik (n=194)",
    "Orthorhombic": "Ortorombik (n=153)",
    "Tetragonal": "Tetragonal (n=103)",
    "Monoclinic": "Monoklinik (n=80)",
    "Trigonal": "Trigonal (n=49)",
    "Hexagonal": "Hekzagonal (n=20)",
}
cs_items = []
for k, tr in cs_map_tr.items():
    top = feat_a["crystal_systems"][k]["struct_mean_top"][0]
    cs_items.append((tr, top["auroc"], f"F{top['feature_id']}"))
g120 = feat_a["geometry_regimes"]["is_gamma_120"]["at_gamma_top"][0]
cs_items.append(("γ = 120° Açısı (n=69)", g120["auroc"], f"F{g120['feature_id']}"))
cs_items.sort(key=lambda x: x[1])

ax = axes[0]
y_pos = np.arange(len(cs_items))
vals = [x[1] for x in cs_items]
colors = ["#2b8cbe" if v >= 0.95 else "#74a9cf" for v in vals]
ax.barh(y_pos, vals, color=colors, height=0.62)
ax.set_yticks(y_pos)
ax.set_yticklabels([x[0] for x in cs_items])
ax.set_xlim(0.5, 1.12)
ax.axvline(0.5, color="gray", ls=":", lw=1)
ax.set_xlabel("Tek Özellik AUROC Skoru (600 Test Kristali)")
ax.set_title("(a) Kristal Sistemi ve Açı Dedektörleri")
ax.grid(axis="x", alpha=0.25)
for i, (_, v, fid) in enumerate(cs_items):
    ax.text(v + 0.008, i, f"{v:.3f} ({fid})", va="center", fontsize=8.8)

# Panel B: Chemical Families (struct_mean vs at_sg BEFORE structure)
chem_map_tr = {
    "is_oxide": "Oksitler (O)",
    "is_halide": "Halojenürler (F/Cl/Br/I)",
    "has_alkali": "Alkali (Li-Cs)",
    "has_B_C_Si": "Hafif Ametaller (B/C/Si)",
    "has_lanthanide": "Lantanitler (La-Lu)",
    "is_chalcogenide": "Kalkojenürler (S/Se/Te)",
    "is_pnictide": "Pniktitler (N/P/As/Sb/Bi)",
    "has_alkaline_earth": "Toprak Alkali (Mg-Ba)",
    "has_transition_metal": "Geçiş Metalleri",
}
chem_items = []
for k, tr in chem_map_tr.items():
    d = feat_a["chemical_families"][k]
    st = d["struct_mean_top"][0]
    sg = d["at_sg_top"][0]
    chem_items.append((tr, st["auroc"], sg["auroc"], f"F{st['feature_id']}"))
chem_items.sort(key=lambda x: x[1])

ax = axes[1]
y_pos = np.arange(len(chem_items))
h = 0.36
ax.barh(y_pos + h / 2, [x[1] for x in chem_items], height=h, color="#d95f02", label="Yapısal Ortalama (struct)")
ax.barh(y_pos - h / 2, [x[2] for x in chem_items], height=h, color="#fdae6b", label="Uzay Grubu Öncesi (pos_sg)")
ax.set_yticks(y_pos)
ax.set_yticklabels([x[0] for x in chem_items])
ax.set_xlim(0.5, 1.16)
ax.set_ylim(-1.1, len(chem_items) - 0.3)
ax.set_xlabel("Tek Özellik AUROC Skoru (600 Test Kristali)")
ax.set_title("(b) Kimyasal Aile Dedektörleri")
ax.grid(axis="x", alpha=0.25)
ax.legend(loc="lower right", frameon=True, fontsize=8.8)
for i, (_, vs, vg, fid) in enumerate(chem_items):
    ax.text(vs + 0.008, i + h / 2, f"{vs:.3f} ({fid})", va="center", fontsize=8.2)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig2_kesfedilen_kavramlar.png"), bbox_inches="tight")
plt.close()


# ======================================================================
# FIGURE 3: 3 Simple Single-Feature Causal Verification Tests
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

# Panel A: Test 1 — 90 -> 120 deg steering
t1 = causal["test1_gamma_angle"]["steering_on_90_crystals"]
ax = axes[0]
for key, label, col, ls in [
    ("F702+F316_norm", "F702 + F316", "#d62728", "-"),
    ("F316", "Yalnızca F316", "#ff7f0e", "--"),
    ("F702", "Yalnızca F702", "#1f77b4", "-."),
    ("random_ctrl_mean", "Rastgele Kontrol (5 özellik)", "#7f7f7f", ":"),
]:
    xs = [r["alpha"] for r in t1[key]]
    ys = [r["mean_P_120"] for r in t1[key]]
    ax.plot(xs, ys, marker="o", lw=2.1, ms=5, color=col, ls=ls, label=label)
ax.set_xlabel("Müdahale Şiddeti (α)")
ax.set_ylabel("P('1') — 120° Tahmin Olasılığı")
ax.set_title("(a) Test 1: Dik Kristalde 90° → 120°")
ax.set_ylim(-0.05, 1.08)
ax.grid(alpha=0.25)
ax.legend(loc="upper left", fontsize=8.5, frameon=True)

# Panel B: Test 2 — Lattice a steering
t2 = causal["test2_lattice_a"]["steering"]
ax = axes[1]
for key, label, col, ls in [
    ("F946_small_a", "F946 (Küçük 'a' Özelliği)", "#2ca02c", "-"),
    ("F1753_large_vol", "F1753 (Büyük Hacim)", "#9467bd", "--"),
    ("random_ctrl_5", "Rastgele Kontrol (5 özellik)", "#7f7f7f", ":"),
]:
    xs = [r["alpha"] for r in t2[key]]
    ys = [r["mean_expected_digit"] for r in t2[key]]
    ax.plot(xs, ys, marker="o", lw=2.1, ms=5, color=col, ls=ls, label=label)
ax.axvline(0, color="#bbb", lw=1, ls="--")
ax.set_xlabel("Müdahale Şiddeti (α)")
ax.set_ylabel("Beklenen İlk Basamak E[d₁] (Å)")
ax.set_title("(b) Test 2: Kafes Sabiti 'a' Yönlendirme")
ax.set_ylim(4.0, 5.65)
ax.grid(alpha=0.25)
ax.legend(loc="lower left", fontsize=8.5, frameon=True)

# Panel C: Test 3 — Cubic b = a copying on non-cubic crystals
t3 = causal["test3_cubic_b_equals_a"]["steering"]
ax = axes[2]
for key, label, col, ls in [
    ("F624_cubic_b", "F624 (Kübik b=a Özelliği)", "#1f77b4", "-"),
    ("F1557_cubic", "F1557 (Genel Kübik)", "#17becf", "--"),
    ("random_ctrl_5", "Rastgele Kontrol (5 özellik)", "#7f7f7f", ":"),
]:
    xs = [r["alpha"] for r in t3[key]]
    ys = [r["mean_P_copy_a"] for r in t3[key]]
    ax.plot(xs, ys, marker="o", lw=2.1, ms=5, color=col, ls=ls, label=label)
ax.set_xlabel("Müdahale Şiddeti (α)")
ax.set_ylabel("P(b için a'yı kopyala)")
ax.set_title("(c) Test 3: Kübik Olmayan Kristalde b = a")
ax.set_ylim(-0.02, 0.50)
ax.grid(alpha=0.25)
ax.legend(loc="upper left", fontsize=8.5, frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig3_nedensel_dogrulama.png"), bbox_inches="tight")
plt.close()

print("Generated all 3 figures cleanly in", FIGURES_DIR)
