# 1. GEREKLİ KÜTÜPHANELERİ İÇERİ AKTARMA
import re
from pathlib import Path
import torch
from pymatgen.core import Composition
from crystallm import GPT, GPTConfig, CIFTokenizer, get_atomic_props_block_for_formula

# 2. DONANIM SEÇİMİ VE DETERMINİZM
torch.manual_seed(42)
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Kullanılan donanım: {device}")

# 3. EĞİTİLMİŞ MODELİ (AĞIRLIKLARI) DİSKTEN YÜKLEME
ckpt_path = Path(__file__).resolve().parent.parent / 'crystallm_v1_small' / 'ckpt.pt'
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

# 4. MODEL MİMARİSİNİ İNŞA ETME
# Orijinal crystallm'deki eval() dropout hatasına karşı dropout'u açıkça 0.0 yapıyoruz
model_args = dict(checkpoint['model_args'])
model_args['dropout'] = 0.0
gptconf = GPTConfig(**model_args)
model = GPT(gptconf)

# 5. ÖĞRENİLMİŞ AĞIRLIKLARI İSKELETE YERLEŞTİRME
state_dict = checkpoint['model']
unwanted_prefix = '_orig_mod.'
for k, v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.eval()
model.to(device)

print(f"Model başarıyla yüklendi! Toplam Transformer Katmanı: {gptconf.n_layer}, Başlık (Head) Sayısı: {gptconf.n_head}")

# 6. MODELE VERİLECEK FİZİKSEL GİRDİYİ (RESMİ CRYSTALLM FORMATINDA) HAZIRLAMA
tokenizer = CIFTokenizer()

comp_str = Composition("Na4Cl4").formula.replace(" ", "")
atom_blogu = get_atomic_props_block_for_formula(comp_str)
kristal_metni = f"data_{comp_str}\n{atom_blogu}\n_symmetry_space_group_name_H-M Fm-3m\n_cell_length_a"
kristal_metni = re.sub(r"^[ \t]+|[ \t]+$", "", kristal_metni, flags=re.MULTILINE)

parcalar = tokenizer.tokenize_cif(kristal_metni)
assert '<unk>' not in parcalar, f"Beklenmeyen <unk> token bulundu: {parcalar}"
token_idleri = tokenizer.encode(parcalar)
girdi_tensoru = torch.tensor([token_idleri], dtype=torch.long, device=device)

# 7. MEKANİK YORUMLANABİLİRLİK: MODELİN İÇİNE "KANCA" (HOOK) ATMA
yakalanan_aktivasyonlar = {}

def kanca_olustur(katman_adi):
    def casus_fonksiyon(modul, girdi, cikti):
        yakalanan_aktivasyonlar[katman_adi] = cikti.detach().clone().cpu()
    return casus_fonksiyon

kancalar = []
for katman_no, blok in enumerate(model.transformer.h):
    kanca = blok.register_forward_hook(kanca_olustur(f"katman_{katman_no}_cikisi"))
    kancalar.append(kanca)

# 8. MODELİ ÇALIŞTIRMA (İLERİ BESLEME / FORWARD PASS)
try:
    with torch.no_grad():
        logits, _ = model(girdi_tensoru)
finally:
    for k in kancalar:
        k.remove()

# 9. SONUÇLARI İNCELEME
son_token_puanlari = logits[0, -1, :]
en_yuksek_puanli_id = torch.argmax(son_token_puanlari).item()
tahmin_edilen_karakter = tokenizer.decode([en_yuksek_puanli_id])

print("\n--- SONUÇLAR ---")
print(f"Girdi token sayısı: {len(parcalar)} | <unk> sayısı: {parcalar.count('<unk>')}")
print(f"Modelin '_cell_length_a' için ürettiği ilk karakter/token: {repr(tahmin_edilen_karakter)}")
print(f"İçeriden yakaladığımız katman sayısı: {len(yakalanan_aktivasyonlar)}")
print(f"0. Katman çıkış matrisinin boyutları: {tuple(yakalanan_aktivasyonlar['katman_0_cikisi'].shape)}")


