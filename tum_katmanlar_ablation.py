import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from crystallm import CIFTokenizer
tokenizer = CIFTokenizer()
from crystallm import GPT, GPTConfig, CIFTokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"
ckpt_path = "../crystallm_v1_small/ckpt.pt"  # Kendi ckpt.pt yolunu buraya yaz

checkpoint = torch.load(ckpt_path, map_location=device)
gptconf = GPTConfig(**checkpoint["model_args"])
model = GPT(gptconf)

state_dict = checkpoint["model"]
unwanted_prefix = "_orig_mod."
for k, v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.eval()
model.to(device)

tokenizer = CIFTokenizer()


# ---------------------------------------------------------
# 1. MEVCUT KODUNDAN MODEL VE TOKENIZER YÜKLEME KISMINI BURAYA KOY
# (model, tokenizer, device zaten hazır olmalı)
# ---------------------------------------------------------

# Test edeceğimiz 3 kristal ve beklenen ilk rakamlar
kristaller = {
    "NaCl (5.64 Å)": ("""data_Na4Cl4
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Na 0.93 1.80 1.16
Cl 3.16 1.00 1.67
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """, "5"),

    "KBr (6.60 Å)": ("""data_K4Br4
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
K 0.82 2.20 1.52
Br 2.96 1.15 1.82
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """, "6"),

    "MgO (4.21 Å)": ("""data_Mg4O4
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Mg 1.31 1.50 0.86
O 3.44 0.60 1.26
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """, "4"),
}

@torch.no_grad()
def forward_with_ablation(model, idx, ablate_layer=None):
    """Belirtilen katmanı (0-7) tamamen atlayarak (bypass) forward pass yapar."""
    b, t = idx.size()
    pos = torch.arange(0, t, dtype=torch.long, device=idx.device)

    # Embedding (Token + Pozisyon)
    x = model.transformer.wte(idx) + model.transformer.wpe(pos)

    # 8 Katmanı sırayla dön; ablate_layer ise atla
    for i, block in enumerate(model.transformer.h):
        if i == ablate_layer:
            continue
        x = block(x)

    x = model.transformer.ln_f(x)
    logits = model.lm_head(x[:, [-1], :])  # Sadece son token'ın tahmini
    return logits[:, -1, :]

@torch.no_grad()
def generate_short(model, idx, ablate_layer=None, max_new_tokens=6):
    """Katman atlayarak 6 token devam üretir (örn. '5.5982' veya '5y,,,,')."""
    curr = idx.clone()
    for _ in range(max_new_tokens):
        logits = forward_with_ablation(model, curr, ablate_layer=ablate_layer)
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        curr = torch.cat([curr, next_token], dim=1)
    return curr[0, idx.shape[1]:].tolist()

# ---------------------------------------------------------
# 2. DENEYİ ÇALIŞTIR (Tam Model + Katman 0..7)
# ---------------------------------------------------------
katmanlar = [None, 0, 1, 2, 3, 4, 5, 6, 7]
etiketler = ["Tam Model"] + [f"L{i} Yok" for i in range(8)]
sonuclar = {isim: [] for isim in kristaller}

for isim, (prompt, hedef_rakam) in kristaller.items():
    print(f"\n=== {isim} (Hedef: '{hedef_rakam}') ===")

    # Eski hali:
    # token_ids = tokenizer.encode(prompt)

    # Yeni hali:
    token_ids = tokenizer.encode(tokenizer.tokenize_cif(prompt))
    device = next(model.parameters()).device


    idx = torch.tensor([token_ids], dtype=torch.long, device=device)
    hedef_id = tokenizer.encode(hedef_rakam)[0]

    for katman, etiket in zip(katmanlar, etiketler):
        logits = forward_with_ablation(model, idx, ablate_layer=katman)
        probs = F.softmax(logits, dim=-1)[0]
        hedef_olasilik = probs[hedef_id].item() * 100

        uretilen_ids = generate_short(model, idx, ablate_layer=katman, max_new_tokens=6)
        uretilen_metin = tokenizer.decode(uretilen_ids).replace("\n", "\\n")

        sonuclar[isim].append(hedef_olasilik)
        print(f"{etiket:<10} | P('{hedef_rakam}') = %{hedef_olasilik:5.1f} | Üretilen: {uretilen_metin}")

# ---------------------------------------------------------
# 3. SLAYT İÇİN GRAFİK ÇİZ VE KAYDET
# ---------------------------------------------------------
plt.figure(figsize=(10, 5))
for isim, olasiliklar in sonuclar.items():
    plt.plot(etiketler, olasiliklar, marker="o", linewidth=2.5, label=isim)

plt.title("Katman Bazlı Ablasyon (Layer Bypass) — Doğru İlk Rakam Olasılığı", fontsize=13)
plt.ylabel("Hedef Rakam Olasılığı (%)")
plt.ylim(-5, 105)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("tum_katmanlar_ablation.png", dpi=300, facecolor="white")

print("\nGrafik kaydedildi: tum_katmanlar_ablation.png")
