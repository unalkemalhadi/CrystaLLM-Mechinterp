# Paper Package (`makale/`) — Overleaf & Conference Submission Guide

## Contents
- `main.tex` — Complete camera-ready manuscript (Abstract, Sections 1–6, References, Appendix A–D).
- `references.bib` — Verified BibTeX bibliography (14 entries).
- `figures/` — 5 publication-grade figures (`fig1_...` to `fig5_...`, 300-DPI `.pdf` + `.png`) generated directly from saved experiment outputs.
- `veriler/` — Raw exported arrays (`makale_verileri.npz`) and summary statistics (`makale_ozet.json`) from `../p_makale_istatistik_ve_kontroller.py`.
- `figurler_uret.py` — Deterministic figure generator reading `veriler/`.

## Compiling on Overleaf
1. Compress `makale/` (`main.tex`, `references.bib`, `figures/*.pdf`) into a `.zip` or upload the folder directly to [Overleaf](https://www.overleaf.com).
2. Set compiler to `pdfLaTeX` (default on Overleaf) and compile `main.tex`.
3. **Switching to NeurIPS / ICLR / ICML official templates:**
   - Upload the official style file (`iclr2026_conference.sty`, `neurips_2026.sty`, or `icml2026.sty`) into the Overleaf project root.
   - Replace `\usepackage[margin=1in]{geometry}` with the conference package (`\usepackage{iclr2026_conference}` / `\usepackage{neurips_2026}`).
   - Adjust `author` block formatting per the style guide (anonymize for double-blind review).

## Regenerating Data & Figures
From `antigravity_deneyler/`:
```bash
../venv/bin/python p_makale_istatistik_ve_kontroller.py
../venv/bin/python makale/figurler_uret.py
```
