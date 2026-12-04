# 1. GEREKLİ KÜTÜPHANELERİ İÇERİ AKTARMA
import torch
from crystallm import GPT, GPTConfig, CIFTokenizer

# 2. DONANIM SEÇİMİ
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Kullanılan donanım: {device}")

# 3. EĞİTİLMİŞ MODELİ (AĞIRLIKLARI) DİSKTEN YÜKLEME
ckpt_path = '../crystallm_v1_small/ckpt.pt'



checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

# 4. MODEL MİMARİSİNİ İNŞA ETME
gptconf = GPTConfig(**checkpoint['model_args'])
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

# 6. MODELE VERİLECEK FİZİKSEL GİRDİYİ (KRİSTAL YAPISI) HAZIRLAMA
tokenizer = CIFTokenizer()

kristal_metni = """data_NaCl
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Na 0.93 1.80 1.16
Cl 3.16 1.00 1.67
_symmetry_space_group_name_H-M 'F m -3 m'
_cell_length_a"""

parcalar = tokenizer.tokenize_cif(kristal_metni)
token_idleri = tokenizer.encode(parcalar)
girdi_tensoru = torch.tensor([token_idleri], dtype=torch.long, device=device)

# 7. MEKANİK YORUMLANABİLİRLİK: MODELİN İÇİNE "KANCA" (HOOK) ATMA
yakalanan_aktivasyonlar = {}

def kanca_olustur(katman_adi):
    def casus_fonksiyon(modul, girdi, cikti):
        yakalanan_aktivasyonlar[katman_adi] = cikti.detach().cpu()
    return casus_fonksiyon

kancalar = []
for katman_no, blok in enumerate(model.transformer.h):
    kanca = blok.register_forward_hook(kanca_olustur(f"katman_{katman_no}_cikisi"))
    kancalar.append(kanca)

# 8. MODELİ ÇALIŞTIRMA (İLERİ BESLEME / FORWARD PASS)
with torch.no_grad():
    logits, _ = model(girdi_tensoru)

for k in kancalar:
    k.remove()

# 9. SONUÇLARI İNCELEME
son_token_puanlari = logits[0, -1, :]
en_yuksek_puanli_id = torch.argmax(son_token_puanlari).item()
tahmin_edilen_karakter = tokenizer.decode([en_yuksek_puanli_id])

print("\n--- SONUÇLAR ---")
print(f"Modelin '_cell_length_a' için ürettiği ilk karakter/token: '{tahmin_edilen_karakter}'")
print(f"İçeriden yakaladığımız katman sayısı: {len(yakalanan_aktivasyonlar)}")
print(f"0. Katman çıkış matrisinin boyutları: {yakalanan_aktivasyonlar['katman_0_cikisi'].shape}")


