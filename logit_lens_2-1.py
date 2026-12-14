"""
logit_lens_2-1.py — Hızlı Kontrol ve Teşhis Scripti
---------------------------------------------------
Bu script, BaTiO3 Logit Lens analizinde L2-L5 arasında 'P312' (ve 'P3c1')
çıkmasının sebebini iki hipotez altında test eder:
  1) Nadir Token Geometrisi: lm_head (W_U) ve etkin (W_U * ln_f.weight) ağırlık normları
     ile kosinüs benzerlikleri
  2) Girdi-Bağımlı Kontrol: Resmi CrystaLLM formatında uzay grubunu (Pm-3m -> P4mm / Fm-3m)
     ve bileşiği (BaTiO3 -> SrTiO3) değiştirerek 'P312' artefaktının neye bağlı olduğunu ölçer.
"""

import re
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from pymatgen.core import Composition

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from crystallm import GPT, GPTConfig, CIFTokenizer, get_atomic_props_block_for_formula

# --- 1. MODEL YÜKLEME VE DETERMINİSTİK AYAR ---
torch.manual_seed(42)
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
ckpt_path = ROOT_DIR / "crystallm_v1_small" / "ckpt.pt"

checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
model_args = dict(checkpoint["model_args"])
model_args["dropout"] = 0.0  # Eval-dropout hatasını baştan kapat
gptconf = GPTConfig(**model_args)
model = GPT(gptconf)

state_dict = checkpoint["model"]
for k in list(state_dict.keys()):
    if k.startswith("_orig_mod."):
        state_dict[k[len("_orig_mod."):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.to(device)
model.eval()
for block in model.transformer.h:
    block.attn.dropout = 0.0

tokenizer = CIFTokenizer()


def resmi_prompt_olustur(formul: str, space_group: str) -> str:
    comp_str = Composition(formul).formula.replace(" ", "")
    atom_blogu = get_atomic_props_block_for_formula(comp_str)
    metin = f"data_{comp_str}\n{atom_blogu}\n_symmetry_space_group_name_H-M {space_group}\n"
    metin = re.sub(r"^[ \t]+|[ \t]+$", "", metin, flags=re.MULTILINE)
    return metin + "_cell_length_a "


# ==============================================================================
# TEST A: lm_head (W_U) VE ETKİN (W_U * ln_f.weight) NORM / KOSİNÜS ANALİZİ
# ==============================================================================
print("=" * 78)
print("TEST A: lm_head (W_U) ve ETKİN (W_U * ln_f.weight) NORMLARI & KOSİNÜS BENZERLİKLERİ")
print("=" * 78)

W_U = model.lm_head.weight.detach().float()           # [vocab_size, d_model]
ln_w = model.transformer.ln_f.weight.detach().float() # [d_model]
W_eff = W_U * ln_w.unsqueeze(0)                       # LayerNorm ölçekli etkin çıkış matrisi

all_norms = torch.norm(W_U, dim=-1)
eff_norms = torch.norm(W_eff, dim=-1)
print(f"Ham W_U L2 normu   ({W_U.shape[0]} token) -> Ort: {all_norms.mean():.4f} | Std: {all_norms.std():.4f} | Min: {all_norms.min():.4f} | Max: {all_norms.max():.4f}")
print(f"Etkin W_U*ln_f     ({W_U.shape[0]} token) -> Ort: {eff_norms.mean():.4f} | Std: {eff_norms.std():.4f} | Min: {eff_norms.min():.4f} | Max: {eff_norms.max():.4f}")

kontrol_tokenlari = ["P312_sg", "P3c1_sg", "Pm-3m_sg", "P4mm_sg", "Fm-3m_sg", "y", " ", "3", "4", "5", "6"]
token_ids = {}

print("\nSeçili Tokenların Ham ve Etkin (ln_f ölçekli) L2 Normları:")
for tok in kontrol_tokenlari:
    tid = tokenizer.encode([tok])[0]
    decoded = tokenizer.decode([tid])
    token_ids[tok] = tid
    norm_val = all_norms[tid].item()
    eff_val = eff_norms[tid].item()
    percentile = (eff_norms < eff_val).float().mean().item() * 100.0
    print(f"  {tok:<10} (id={tid:3d}, dec={repr(decoded):<10}) | ||W_U||: {norm_val:.4f} | ||W_U*ln_f||: {eff_val:.4f} (Yüzdelik: %{percentile:5.1f})")


def cos_sim(mat, t1, t2):
    v1 = mat[token_ids[t1]]
    v2 = mat[token_ids[t2]]
    return F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()


print("\nKosinüs Benzerlikleri (Ham W_U vs. Etkin W_U*ln_f):")
ciftler = [
    ("P312_sg", "P3c1_sg"),
    ("P312_sg", "Pm-3m_sg"),
    ("P312_sg", "Fm-3m_sg"),
    ("P312_sg", "4"),
    ("y", "Fm-3m_sg"),
    ("y", "5"),
    ("4", "5"),
]

for a, b in ciftler:
    print(f"  cos({a:<9}, {b:<9}) -> Ham: {cos_sim(W_U, a, b):+.4f} | Etkin(ln_f): {cos_sim(W_eff, a, b):+.4f}")

# ==============================================================================
# TEST B: GİRDİ-BAĞIMLI KONTROL (Uzay Grubu ve Bileşik Değişimi — Resmi Format)
# ==============================================================================
print("\n" + "=" * 78)
print("TEST B: L0-L7 KATMAN ADAYLARI (UZAY GRUBU & BİLEŞİK KONTROLÜ — RESMİ FORMAT)")
print("=" * 78)

PROMPTLAR = [
    ("BaTiO3 | Pm-3m (Kübik)",      "BaTiO3", "Pm-3m"),
    ("BaTiO3 | P4mm (Tetragonal)",  "BaTiO3", "P4mm"),
    ("BaTiO3 | Fm-3m (Sahte SG)",   "BaTiO3", "Fm-3m"),
    ("SrTiO3 | Pm-3m (Kübik)",      "SrTiO3", "Pm-3m"),
]


def inspect_layers(prompt):
    tokens = tokenizer.tokenize_cif(prompt)
    assert "<unk>" not in tokens, f"Prompt içinde <unk> token bulundu: {tokens}"
    idx = torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)
    cache = {}
    handles = []

    for l, block in enumerate(model.transformer.h):
        def make_hook(li):
            def fn(mod, inp, out):
                cache[li] = out[:, -1, :].detach().clone()
            return fn
        handles.append(block.register_forward_hook(make_hook(l)))

    try:
        with torch.no_grad():
            _ = model(idx)
            out_lines = []
            for l in range(len(model.transformer.h)):
                logits = model.lm_head(model.transformer.ln_f(cache[l]))[0]
                probs = F.softmax(logits, dim=-1)
                tp, ti = torch.topk(probs, 2)
                t1 = repr(tokenizer.decode([ti[0].item()]))
                t2 = repr(tokenizer.decode([ti[1].item()]))
                out_lines.append(f"  L{l}: 1.{t1:<10} (%{tp[0]*100:5.1f}) | 2.{t2:<10} (%{tp[1]*100:5.1f})")
            return out_lines
    finally:
        for h in handles:
            h.remove()


for ad, formul, sg in PROMPTLAR:
    print(f"\n--- {ad} ---")
    for line in inspect_layers(resmi_prompt_olustur(formul, sg)):
        print(line)

