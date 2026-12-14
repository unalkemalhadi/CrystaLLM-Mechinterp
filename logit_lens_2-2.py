"""
logit_lens_2-2.py — Düzeltilmiş Tuned Lens (Belrose et al., 2023)
-----------------------------------------------------------------
Her katman l için sıfır başlangıçlı residual afin hizalama dönüşümü
T_l(h_l) = h_l + A_l h_l + b_l öğrenir.

Önceki sürüme göre düzeltilen temel hatalar:
  1) Aşırı öğrenme (overfitting) giderildi: 6 prompt (~514 token) yerine
     36 çeşitli resmi CIF (~4.600+ token) + ayrı doğrulama (validation) seti,
     güçlü L2 düzenlileştirme (weight_decay=0.5) ve val_KL tabanlı erken durdurma.
  2) Sınıf ezberleme kontrolü: Held-out testte hem BaTiO3 (a≈3.99, '3'/'4' sınırı)
     hem de BaZrO3 (a≈4.20, hedef='4') birlikte sınanır.
  3) Resmi CrystaLLM eğitim formatı, weights_only=False, deterministik seed ve
     held-out KL(P_L7 || P_raw) vs KL(P_L7 || P_tuned) doğrulaması eklendi.
"""

import re
import sys
from pathlib import Path
import torch
import torch.nn as nn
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
model_args["dropout"] = 0.0
gptconf = GPTConfig(**model_args)
model = GPT(gptconf)

state_dict = checkpoint["model"]
for k in list(state_dict.keys()):
    if k.startswith("_orig_mod."):
        state_dict[k[len("_orig_mod."):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.to(device).float()
model.eval()

for block in model.transformer.h:
    block.attn.dropout = 0.0
for param in model.parameters():
    param.requires_grad = False

tokenizer = CIFTokenizer()
n_layers = len(model.transformer.h)
d_model = gptconf.n_embd


def resmi_baslik_olustur(formul: str, space_group: str) -> str:
    comp_str = Composition(formul).formula.replace(" ", "")
    atom_blogu = get_atomic_props_block_for_formula(comp_str)
    metin = f"data_{comp_str}\n{atom_blogu}\n_symmetry_space_group_name_H-M {space_group}\n"
    return re.sub(r"^[ \t]+|[ \t]+$", "", metin, flags=re.MULTILINE)


@torch.no_grad()
def resmi_cif_tamamla(formul: str, space_group: str, max_new: int = 55) -> torch.Tensor:
    """Resmi başlangıçtan modelin kendi ürettiği dağılım içi CIF parçasını oluşturur."""
    baslik = resmi_baslik_olustur(formul, space_group)
    tokens = tokenizer.tokenize_cif(baslik)
    assert "<unk>" not in tokens, f"Beklenmeyen <unk>: {tokens}"
    idx = torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)
    for _ in range(max_new):
        lg, _ = model(idx[:, -gptconf.block_size:])
        nxt = torch.argmax(lg[0, -1, :]).view(1, 1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


# --- 2. ÇEŞİTLİ EĞİTİM, DOĞRULAMA VE HELD-OUT TEST SETLERİ ---
# BaTiO3 ve BaZrO3 eğitim ve doğrulama setlerinden KESİNLİKLE dışarıda tutulur.
TRAIN_CRYSTALS = [
    # Kaya tuzu (Fm-3m)
    ("Li4F4", "Fm-3m"), ("Li4Cl4", "Fm-3m"), ("Na4F4", "Fm-3m"), ("Na4Cl4", "Fm-3m"),
    ("Na4Br4", "Fm-3m"), ("K4F4", "Fm-3m"), ("K4Cl4", "Fm-3m"), ("K4Br4", "Fm-3m"),
    ("Rb4Cl4", "Fm-3m"), ("Mg4O4", "Fm-3m"), ("Ca4O4", "Fm-3m"), ("Sr4O4", "Fm-3m"),
    ("Ba4O4", "Fm-3m"),
    # Kübik perovskitler (a = 3..6 Å aralığı; BaTiO3 ve BaZrO3 hariç!)
    ("MgSiO3", "Pm-3m"), ("CaSiO3", "Pm-3m"), ("CaTiO3", "Pm-3m"), ("SrTiO3", "Pm-3m"),
    ("CaZrO3", "Pm-3m"), ("SrZrO3", "Pm-3m"), ("BaHfO3", "Pm-3m"), ("BaSnO3", "Pm-3m"),
    ("PbTiO3", "Pm-3m"), ("KNbO3", "Pm-3m"), ("NaNbO3", "Pm-3m"),
    ("CsPbCl3", "Pm-3m"), ("CsPbBr3", "Pm-3m"), ("CsPbI3", "Pm-3m"), ("CsSnI3", "Pm-3m"),
    # Diğer uzay grupları (sözdizimi ve geometri çeşitliliği için)
    ("PbTiO3", "P4mm"), ("KNbO3", "P4mm"), ("Si8", "Fd-3m"), ("Ge8", "Fd-3m"),
    ("Al4N4", "P6_3mc"), ("Zn2O2", "P6_3mc"), ("Ti2O4", "P4_2/mnm"),
]

VAL_CRYSTALS = [
    ("Na4I4", "Fm-3m"), ("BaCeO3", "Pm-3m"), ("SrHfO3", "Pm-3m"), ("CsGeI3", "Pm-3m"),
]

HELD_OUT_TESTS = [
    ("BaTiO3 (Pm-3m, DFT a≈3.99 Å)", "BaTiO3", "Pm-3m"),
    ("BaZrO3 (Pm-3m, DFT a≈4.20 Å)", "BaZrO3", "Pm-3m"),
]


# --- 3. TÜM KATMAN AKTİVASYONLARINI TOPLA ---
def collect_residuals(crystal_list):
    per_layer = {l: [] for l in range(n_layers)}
    target_probs_list = []

    for formul, sg in crystal_list:
        idx = resmi_cif_tamamla(formul, sg, max_new=55)
        cache = {}
        handles = []
        for l, block in enumerate(model.transformer.h):
            def make_hook(li):
                def fn(mod, inp, out):
                    cache[li] = out[0].detach().clone().float()  # [T, d_model]
                return fn
            handles.append(block.register_forward_hook(make_hook(l)))

        try:
            with torch.no_grad():
                _ = model(idx)
                for l in range(n_layers):
                    per_layer[l].append(cache[l])
                final_logits = model.lm_head(model.transformer.ln_f(cache[n_layers - 1]))
                target_probs_list.append(F.softmax(final_logits, dim=-1).detach())
        finally:
            for h in handles:
                h.remove()

    H = {l: torch.cat(per_layer[l], dim=0) for l in range(n_layers)}
    P_target = torch.cat(target_probs_list, dim=0)
    return H, P_target


print("Eğitim ve doğrulama aktivasyonları toplanıyor (BaTiO3 & BaZrO3 dışarıda tutuldu)...")
H_train, P_train = collect_residuals(TRAIN_CRYSTALS)
H_val, P_val = collect_residuals(VAL_CRYSTALS)
print(f"Eğitim token vektörü: {H_train[0].shape[0]} | Doğrulama token vektörü: {H_val[0].shape[0]}")


# --- 4. TUNED LENS MODÜLÜ (Sıfır Başlangıçlı Residual Afin Dönüşüm + Erken Durdurma) ---
class TunedTranslator(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h):
        return h + self.linear(h)


translators = {}
print("\nKatman bazlı Tuned Lens eğitiliyor (val_KL tabanlı erken durdurma ile)...")
for l in range(n_layers - 1):
    with torch.no_grad():
        raw_val_lg = model.lm_head(model.transformer.ln_f(H_val[l]))
        raw_val_kl = F.kl_div(F.log_softmax(raw_val_lg, dim=-1), P_val, reduction="batchmean").item()

    trans = TunedTranslator(d_model).to(device)
    opt = torch.optim.AdamW(trans.parameters(), lr=3e-3, weight_decay=0.5)
    best_val_kl = raw_val_kl
    best_state = {k: v.detach().clone() for k, v in trans.state_dict().items()}

    for step in range(120):
        opt.zero_grad()
        logits = model.lm_head(model.transformer.ln_f(trans(H_train[l])))
        loss = F.kl_div(F.log_softmax(logits, dim=-1), P_train, reduction="batchmean")
        loss.backward()
        opt.step()

        if (step + 1) % 10 == 0:
            with torch.no_grad():
                v_lg = model.lm_head(model.transformer.ln_f(trans(H_val[l])))
                v_kl = F.kl_div(F.log_softmax(v_lg, dim=-1), P_val, reduction="batchmean").item()
                if v_kl < best_val_kl:
                    best_val_kl = v_kl
                    best_state = {k: v.detach().clone() for k, v in trans.state_dict().items()}

    trans.load_state_dict(best_state)
    translators[l] = trans.eval()
    print(f"  L{l} | Val KL: {raw_val_kl:6.4f} (Ham) -> {best_val_kl:6.4f} (Tuned) | Train KL: {loss.item():.4f}")


# --- 5. HELD-OUT TESTLER: HAM LOGIT LENS vs. TUNED LENS ---
id_3 = tokenizer.encode(["3"])[0]
id_4 = tokenizer.encode(["4"])[0]

for ad, formul, sg in HELD_OUT_TESTS:
    prompt = resmi_baslik_olustur(formul, sg) + "_cell_length_a "
    tokens = tokenizer.tokenize_cif(prompt)
    assert "<unk>" not in tokens
    idx = torch.tensor([tokenizer.encode(tokens)], dtype=torch.long, device=device)

    # Modelin bu bileşik için ürettiği tam a değeri
    curr = idx.clone()
    with torch.no_grad():
        for _ in range(8):
            lg, _ = model(curr[:, -gptconf.block_size:])
            curr = torch.cat([curr, torch.argmax(lg[0, -1, :]).view(1, 1)], dim=1)
    uretilen_a = tokenizer.decode(curr[0].tolist()).split("_cell_length_a ")[-1].split("\n")[0].strip()

    print("\n" + "=" * 96)
    print(f"HELD-OUT {ad} | Model tahmini a = {uretilen_a} (T={len(tokens)})")
    print("=" * 96)

    cache = {}
    handles = []
    for l, block in enumerate(model.transformer.h):
        def make_hook(li):
            def fn(mod, inp, out):
                cache[li] = out[0].detach().clone().float()  # [T, d_model]
            return fn
        handles.append(block.register_forward_hook(make_hook(l)))

    try:
        with torch.no_grad():
            _ = model(idx)
            p_final_all = F.softmax(model.lm_head(model.transformer.ln_f(cache[n_layers - 1])), dim=-1)

            for l in range(n_layers):
                h_all = cache[l]

                # Ham Logit Lens (tüm pozisyonlarda KL + son pozisyon tahmini)
                raw_lg_all = model.lm_head(model.transformer.ln_f(h_all))
                raw_kl = F.kl_div(F.log_softmax(raw_lg_all, dim=-1), p_final_all, reduction="batchmean").item()
                raw_probs = F.softmax(raw_lg_all[-1], dim=-1)
                raw_tp, raw_ti = torch.topk(raw_probs, 1)
                raw_t1 = repr(tokenizer.decode([raw_ti[0].item()]))

                # Tuned Lens
                h_t_all = translators[l](h_all) if l < n_layers - 1 else h_all
                tun_lg_all = model.lm_head(model.transformer.ln_f(h_t_all))
                tun_kl = F.kl_div(F.log_softmax(tun_lg_all, dim=-1), p_final_all, reduction="batchmean").item()
                tun_probs = F.softmax(tun_lg_all[-1], dim=-1)
                tun_tp, tun_ti = torch.topk(tun_probs, 1)
                tun_t1 = repr(tokenizer.decode([tun_ti[0].item()]))

                print(
                    f"  L{l} | KL: {raw_kl:5.2f}->{tun_kl:5.2f} | "
                    f"HAM: 1.{raw_t1:<9}(%{raw_tp[0]*100:5.1f}) P(3)=%{raw_probs[id_3]*100:4.1f} P(4)=%{raw_probs[id_4]*100:4.1f} || "
                    f"TUNED: 1.{tun_t1:<9}(%{tun_tp[0]*100:5.1f}) P(3)=%{tun_probs[id_3]*100:4.1f} P(4)=%{tun_probs[id_4]*100:4.1f}"
                )
    finally:
        for h in handles:
            h.remove()

