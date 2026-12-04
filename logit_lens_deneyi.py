# 1. GEREKLİ KÜTÜPHANELER
import torch
import torch.nn.functional as F  # Olasılık hesaplamak için softmax fonksiyonunu buradan alacağız
from crystallm import GPT, GPTConfig, CIFTokenizer

# 2. DONANIM VE MODEL KURULUMU (Önceki dosyadaki ile aynı temel altyapı)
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

# 3. FİZİKSEL GİRDİYİ HAZIRLAMA (ÖNEMLİ DETAY: Sona boşluk ekliyoruz!)
# Az önce model '_cell_length_a'dan hemen sonra boşluk (' ') koymuştu.
# Şimdi doğrudan sayısal rakamı tahmin etmesini görmek için metnin sonuna o boşluğu biz ekliyoruz.
tokenizer = CIFTokenizer()

kristal_metni = """data_Na4Cl4
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Na 0.93 1.80 1.16
Cl 3.16 1.00 1.67
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """



parcalar = tokenizer.tokenize_cif(kristal_metni)
token_idleri = tokenizer.encode(parcalar)
girdi_tensoru = torch.tensor([token_idleri], dtype=torch.long, device=device)

# 4. HER KATMANIN ÇIKTISINI YAKALAMAK İÇİN KANCA (HOOK) YERLEŞTİRME
residual_stream = {}

def kanca_olustur(katman_no):
    def casus(modul, girdi, cikti):
        # Her katmanın işini bitirdikten sonraki (1, token_sayisi, 512) boyutundaki çıktısını kaydediyoruz.
        # Bu sefer .cpu() yapmıyoruz, çünkü birazdan modelin M6 GPU'daki parçalarından (ln_f, lm_head) geçireceğiz.
        residual_stream[katman_no] = cikti.detach()
    return casus

kancalar = []
for katman_no, blok in enumerate(model.transformer.h):
    kancalar.append(blok.register_forward_hook(kanca_olustur(katman_no)))

# Modeli çalıştırıp 8 katmanın tamamının verisini toplayalım
with torch.no_grad():
    logits, _ = model(girdi_tensoru)

for k in kancalar:
    k.remove()

# 5. LOGİT LENS ANALİZİ: HER KATMANIN TAHMİNİNİ AYRI AYRI OKUMA
print("\n=== NaCl KAFES UZUNLUĞU (_cell_length_a) İÇİN LOGİT LENS ANALİZİ ===")
print("(Not: NaCl'nin gerçek deneysel kafes sabiti a = 5.64 Å civarındadır)\n")

with torch.no_grad():
    for katman_no in range(gptconf.n_layer):
        # O katmanın ürettiği gizli temsil matrisini alıyoruz -> Boyut: (1, 63, 512)
        katman_ciktisi = residual_stream[katman_no]
        
        # KRİTİK ADIM 1 (LayerNorm): GPT-2/nanoGPT mimarisinde son tahminden önce mutlaka 
        # son katman normalizasyonu (ln_f) uygulanır. Ara katmanları da adil okumak için bundan geçiriyoruz.
        normalize_edilmis = model.transformer.ln_f(katman_ciktisi)
        
        # KRİTİK ADIM 2 (Unembedding / lm_head): 512 boyutlu fiziksel vektörü, 
        # sözlükteki tüm tokenların puanlarına (logits) dönüştüren son matrisle çarpıyoruz.
        katman_logits = model.lm_head(normalize_edilmis)
        
        # Sadece en son sıradaki token'ın (sayının geleceği yerin) puanlarını çekiyoruz
        son_pozisyon_logits = katman_logits[0, -1, :]
        
        # Puanları %0 ile %100 arasında gerçek olasılıklara (Softmax) çeviriyoruz
        olasiliklar = F.softmax(son_pozisyon_logits, dim=-1)
        
        # O katmanda en yüksek olasılığa sahip ilk 3 adayı (token'ı) buluyoruz
        en_iyi_3_olasilik, en_iyi_3_id = torch.topk(olasiliklar, k=3)
        
        # Ekrana temiz bir tablo formatında yazdıralım
        adaylar_metni = []
        for i in range(3):
            token_str = tokenizer.decode([en_iyi_3_id[i].item()])
            prob_yuzde = en_iyi_3_olasilik[i].item() * 100
            adaylar_metni.append(f"'{token_str}' (%{prob_yuzde:.1f})")
            
        print(f"Katman {katman_no}:  1. Aday: {adaylar_metni[0]:<14} | 2. Aday: {adaylar_metni[1]:<14} | 3. Aday: {adaylar_metni[2]}")

        # --- EK KONTROL: TOKEN LİSTESİ VE TAM SAYI ÜRETİMİ ---
print("\nSon 5 girdi token'ı:", parcalar[-5:])

# Modelin kendi kendine 12 token daha üretmesini (sayıyı tamamlamasını) izleyelim
uretilen_id = girdi_tensoru.clone()
with torch.no_grad():
    for _ in range(12):
        cikti_logits, _ = model(uretilen_id)
        yeni_token = torch.argmax(cikti_logits[0, -1, :]).unsqueeze(0).unsqueeze(0)
        uretilen_id = torch.cat((uretilen_id, yeni_token), dim=1)

print("Modelin tamamladığı devam metni:")
print(tokenizer.decode(uretilen_id[0].tolist())[-60:])

