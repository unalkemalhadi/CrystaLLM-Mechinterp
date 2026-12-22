# CrystaLLM-200M (16L) vs. CrystaLLM-25M (8L) — Layer Role Comparison

This folder compares the internal functional organization of **CrystaLLM-large** (`201.74M` parameters, `16` layers, `16` heads/layer, `d_model = 1024`) against **CrystaLLM-small** (`25.36M` parameters, `8` layers, `8` heads/layer, `d_model = 512`) under identical deterministic settings (`eval()`, `dropout = 0.0`, official 4-decimal CIF prompts).

---

## Core Findings Summary

| Functional Role | CrystaLLM-25M (L0–L7) | CrystaLLM-200M (L0–L15) | What Changed? |
| :--- | :--- | :--- | :--- |
| **Space-Group Symmetry** | **L0 Attention** (`+99.7%` recovery; `L0` bypass collapses `0/20`) | **L0 Attention** (`+99.3%` recovery; `L0` bypass collapses `0/20`) | **Unchanged.** Layer 0 remains the sole hard structural & symmetry bottleneck. |
| **In-Context Copying (`a -> b`)** | **Early: L1 Attention** (`+47.3%`, 14% depth; sharp head `L1.H7 = +20.9%`) | **Late: L13 Attention** (`+43.8%`, 87% depth; distributed across `L13.H11/H6/H13/H3`) | **Major shift.** Copying moves from early depth (`14%`) to late depth (`87%`) and becomes multi-head. |
| **Middle-Layer Redundancy** | `L1–L6` bypass drift: `0.13–0.25 Å` (mean `0.19 Å`) | `L1–L13` bypass drift: `0.014–0.078 Å` (mean `0.04 Å`, peak `L14 = 0.12 Å`) | **~5× more redundant.** Deeper middle layers distribute chemistry much more smoothly. |
| **Chemistry Computation & Writing** | Residual rises `L3–L6`; **Pure Direct MLP = `98%`** (Attn `~0%`) | Residual rises `L7–L11`; **Pure Direct MLP = `102%`** (Attn `~0%`) | **Same division of labor.** Attention routes inputs; MLPs write final-token logits in both models. |
| **Output-Axis Alignment (`'.'` dot)** | Penultimate `L6` Raw `'.'` = `15%` → skipping `L7` collapses syntax (`5%` valid) | Penultimate `L14` Raw `'.'` = `95%` → skipping `L15` survives (`95%` valid, median drift `0.026 Å`) | **Shifts 1 layer earlier.** Alignment finishes by `L14` (skipping `L14+L15` drops validity to `40%`). |
| **Fine Decimals (`d1`, `d2`, `d3`)** | Tuned Lens at `L6`: `d1 = 50%`, `d2 = 10%`, `d3 = 25%` → finished in **L7** | Tuned Lens at `L14`: `d1 = 65%`, `d2 = 15%`, `d3 = 20%` → finished in **L15** | **Unchanged.** Fine decimal precision (`d2`, `d3`) still emerges only in the final layer (`L15`). |
| **Fake Space-Group Resistance** | `BaTiO3 Pm-3m -> Fm-3m`: `3.990 -> 5.780 Å` (fooled by fake SG) | `BaTiO3 Pm-3m -> Fm-3m`: `3.995 -> 4.024 Å` (L0 reacts `TVD=0.54`, later layers override!) | **Stronger chemistry override.** 200M still reads SG at `L0`, but deeper layers trust atomic properties over contradictory SG tags. |

---

## Slide-Ready Figures

1. **`fig1_ablation_25m_vs_200m.png`** — Layer-bypass valid CIF rate and physical drift (`|a_ablate - a_full|`) across 20 real crystals.
2. **`fig2_layer_jobs_25m_vs_200m.png`** — Causal activation patching comparing Space-Group Symmetry (`L0`), In-Context Copying (`L1 -> L13`), and Chemistry buildup (`L3–L6` vs. `L7–L11`).
3. **`fig3_decimals_and_alignment_25m_vs_200m.png`** — Digit-by-digit Tuned Lens emergence (`d0`, `d1`, `d2`) and Raw `'.'` alignment showing how `L14` absorbs alignment while `L15` retains fine decimals.
4. **`fig4_role_map_summary.png`** — One-slide master functional layer map comparing 25M (`L0–L7`) and 200M (`L0–L15`) across all four roles.

---

## CrystaLLM-200M Layer-11 TopK SAE Results (`exp4_sae_200m_train_eval.py`)

Trained an unsupervised **TopK Sparse Autoencoder** (`d_model = 1024 -> 4,096 features`, `TopK = 32`, `99.22%` sparsity, `AuxK` revival) on **Layer 11 (`75%` depth)** of CrystaLLM-200M using `1,200` train CIFs (`401,216` tokens) and evaluated strictly on `400` unseen test crystals (`135,486` tokens):

- **Fidelity:** Test $R^2 =$ **`96.21%`**, Cosine $=$ **`0.9366`**, **`4,096 / 4,096`** alive features (`0` dead), Live CE Loss Recovered $=$ **`98.20%`**, Top-1 Token Agreement $=$ **`93.10%`**.
- **Discovered Monosemantic Features (400 unseen crystals):** `F1304` (`γ = 120°`, AUROC `1.000`), `F2011` (Cubic `a=b=c`, `1.000`), `F3606` (Oxide, `1.000`), `F1394` (Halide, `0.999`), `F3592` (Hexagonal Wyckoff `(1/3, 2/3)`, `0.997`), `F1234` (Tetragonal `b = a`, `0.976`), `F1955` (Space Group No., `r = +0.90`), `F2592` (Lattice `a`, `r = -0.64`).
- **Live Single-Feature Causal Steering vs. Random Features:**
  - `F1304` (`γ = 120°`): Steer on `90°` crystals `0.0% -> 95.3%` (random `0.0%`); Ablate on `120°` crystals `100.0% -> 77.8%` (random `100.0%`).
  - `F2592` (Lattice `a`): `+steer = +0.82 Å`, `-steer = -1.14 Å` (random `+0.05 Å`).
  - `F1234` (`b = a` symmetry): Steer on Orthorhombic/Monoclinic (`b != a`) crystals `0.9% -> 50.0%` (random `0.4%`).

### 200M SAE Slide Figures
5. **`fig5_sae_architecture_200m.png`** — TopK SAE architecture schematic with live 200M fidelity numbers.
6. **`fig6_sae_200m_quality_and_sections.png`** — Live Layer-11 splice NLL & CIF section allocation across 4,096 features.
7. **`fig7_sae_200m_discovered_concepts.png`** — Top unsupervised binary AUROCs & continuous physical correlations (`|r|`).
8. **`fig8_sae_200m_causal_steering.png`** — Live single-feature causal steering & ablation vs. random features.

---

## Reproducing the Experiments

```bash
cd "Kemal's code/200M"
../../venv/bin/python exp1_layer_ablation_25m_vs_200m.py
../../venv/bin/python exp2_patching_25m_vs_200m.py
../../venv/bin/python exp3_digits_and_symmetry_lens.py   # caches tuned_lens_large.pt
../../venv/bin/python plot_slide_figures.py
../../venv/bin/python exp4_sae_200m_train_eval.py       # caches sae_200m_l11_top32.pt
../../venv/bin/python plot_sae_200m_figures.py
```
