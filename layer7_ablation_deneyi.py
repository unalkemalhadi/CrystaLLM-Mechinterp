import torch
import torch.nn.functional as F
from crystallm import GPT, GPTConfig, CIFTokenizer

# 1. DONANIM VE MODEL KURULUMU
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
ckpt_path = '../crystallm_v1_small/ckpt.pt'
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

gptconf = GPTConfig(**checkpoint['model_args'])
model = GPT(gptconf)

state_dict = checkpoint['model']
for k, v in list(state_dict.items()):
    if k.startswith('_orig_mod.'):
        state_dict[k[len('_orig_mod.'):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.eval()
model.to(device)

tokenizer = CIFTokenizer()

# 2. TEST EDİLECEK FARKLI KÜBİK KRİSTALLER (Fm-3m_sg, Z=4)
test_kristalleri = {
    "NaCl (a_gercek = 5.64 Å)": """data_Na4Cl4
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Na 0.93 1.80 1.16
Cl 3.16 1.00 1.67
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """,

    "KBr (a_gercek = 6.60 Å)": """data_K4Br4
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
K 0.82 2.20 1.52
Br 2.96 1.15 1.82
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """,

    "MgO (a_gercek = 4.21 Å)": """data_Mg4O4
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Mg 1.31 1.50 0.86
O 3.44 0.60 1.26
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """
}

def kafes_sabiti_uret(aktif_model, cif_metni, adim_sayisi=8):
    parcalar = tokenizer.tokenize_cif(cif_metni)
    girdi_id = torch.tensor([tokenizer.encode(parcalar)], dtype=torch.long, device=device)

    with torch.no_grad():
        ilk_logits, _ = aktif_model(girdi_id)
        ilk_probs = F.softmax(ilk_logits[0, -1, :], dim=-1)
        en_iyi_prob, en_iyi_id = torch.max(ilk_probs, dim=-1)
        ilk_token = tokenizer.decode([en_iyi_id.item()])
        ilk_guven = en_iyi_prob.item() * 100

    uretilen = girdi_id.clone()
    with torch.no_grad():
        for _ in range(adim_sayisi):
            logits, _ = aktif_model(uretilen)
            yeni_tok = torch.argmax(logits[0, -1, :]).unsqueeze(0).unsqueeze(0)
            uretilen = torch.cat((uretilen, yeni_tok), dim=1)

    tam_metin = tokenizer.decode(uretilen[0].tolist())
    son_satir = tam_metin.split("_cell_length_a ")[-1].split("\n")[0].strip()
    return son_satir, ilk_token, ilk_guven

# 3. KARŞILAŞTIRMALI DENEY: TAM MODEL (8 KATMAN) vs BUDANMIŞ MODEL (7 KATMAN)
print("=== KATMAN 7 DEVRE DIŞI BIRAKMA (LAYER 7 BYPASS / ABLATION) DENEYİ ===\n")
print(f"{'Kristal (Deneysel)':<26} | {'Tam Model (Katman 0-7)':<24} | {'Katman 7 Yok (Katman 0-6)':<25}")
print("-" * 82)

tum_katmanlar = model.transformer.h

for isim, cif in test_kristalleri.items():
    model.transformer.h = tum_katmanlar
    tam_tahmin, tam_tok, tam_guven = kafes_sabiti_uret(model, cif)

    model.transformer.h = tum_katmanlar[:7]
    budanmis_tahmin, bud_tok, bud_guven = kafes_sabiti_uret(model, cif)

    print(f"{isim:<26} | {tam_tahmin:<10} ('{tam_tok}' %{tam_guven:.1f}) | {budanmis_tahmin:<10} ('{bud_tok}' %{bud_guven:.1f})")

model.transformer.h = tum_katmanlar
