# CrystaLLM Mechanistic Interpretability (MYZ310E)

Mechanistic interpretability experiments investigating how **CrystaLLM** (`crystallm_v1_small`, 25.36M parameters, 8-layer GPT-style Transformer) represents crystallographic symmetry, atomic chemistry, and lattice constants (`_cell_length_a`) during CIF generation.

---

## Presentation / Sunum

- **Sunum 1 (25M Model — Logit/Tuned Lens, Ablation, Activation Patching, 20 slayt):**
  - View in Browser (PDF): [presentation/MYZ310E_CrystaLLM_MechInterp_Sunum1.pdf](presentation/MYZ310E_CrystaLLM_MechInterp_Sunum1.pdf)
  - Download Editable Deck (PPTX): [presentation/MYZ310E_CrystaLLM_MechInterp_Sunum1.pptx](presentation/MYZ310E_CrystaLLM_MechInterp_Sunum1.pptx)
- **Sunum 2 (200M Scaling, TopK SAE & Natural Language Autoencoders, 23 slayt):**
  - View in Browser (PDF): [presentation/MYZ310E_CrystaLLM_MechInterp_Sunum2.pdf](presentation/MYZ310E_CrystaLLM_MechInterp_Sunum2.pdf)
  - Download Editable Deck (PPTX): [presentation/MYZ310E_CrystaLLM_MechInterp_Sunum2.pptx](presentation/MYZ310E_CrystaLLM_MechInterp_Sunum2.pptx)
- **İlk Yüklenen Sunum (Arşiv, 20 slayt):** [PDF](presentation/MYZ310E_CrystaLLM_MechInterp.pdf) · [PPTX](presentation/MYZ310E_CrystaLLM_MechInterp.pptx)

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `presentation/` | Course presentation slides (`.pdf` for direct GitHub viewing and `.pptx` source) |
| `ilk_deney.py`, `logit_lens_deneyi.py`, `logit_lens_2*.py` | Raw Logit Lens, unbiased general `mp_20` Tuned Lens (`logit_lens_2-2.py`), cross-swap and atomic-source attribution (`logit_lens_2-5.py`), and crystal-family attention analysis (`logit_lens_2-6.py`) |
| `layer7_ablation_deneyi.py`, `tum_katmanlar_ablation*.py` | Single-layer bypass ablation across rock-salts and 20 real crystals spanning 5 crystal families (`tum_katmanlar_ablation_2.py`) |
| `activation_patching_all_heads.py` | Full-model causal activation patching across all 64 attention heads (`L0–L7 × H0–H7`) on 5 controlled tasks |
| `activation_patching_attn_vs_mlp.py` | Layer-wise Attention vs. MLP activation patching and path-isolated Direct Attention vs. Direct MLP decomposition |
| `probing_layer_sweep.py` | Sub-layer linear probing sweep (`Embed`, `Attn`, `MLP`) across all 17 stages with selectivity controls |
| `sae_deneyi/` | Layer-5 TopK Sparse Autoencoder (`512 → 2048`, `k=16`) trained on 3,000 real crystals (2,400 train / 600 test), feature interpretation, 3 causal steering checks, figures, and step-by-step report ([RAPOR.md](sae_deneyi/RAPOR.md)) |
| `200M/` | CrystaLLM-large (200M, 16L) vs. 25M (8L) layer-role comparison (ablation, Attn vs. MLP patching, Tuned Lens digit emergence), 200M Layer-11 TopK SAE (`1024 → 4096`, `k=32`), Natural Language Autoencoder (`200M/nla_deneyi/`), slide figures, and summaries ([200M/README.md](200M/README.md)) |
| `antigravity_deneyler/` | Supplementary mechanistic interpretability experiments (conflicting lattice inputs, digit-level source tracing, induction/copying circuits, and 200M model comparisons) |

---

## Author

**Kemal Hadi Ünal** — MYZ310E
