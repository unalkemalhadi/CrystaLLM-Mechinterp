import math
import torch
import torch.nn.functional as F
from crystallm import GPT, GPTConfig, CIFTokenizer

# 1. DONANIM VE MODEL YÜKLEME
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

# 2. GİRDİ HAZIRLAMA (Z=4 Konvansiyonel Na4Cl4)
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

# Okunabilirlik için token listesini indeksleriyle görelim
print("=== GİRDİ TOKEN İNDEKSLERİ ===")
for idx, tok in enumerate(parcalar):
    temiz_tok = tok.replace('\n', '\\n')
    print(f"[{idx:02d}]: '{temiz_tok}'", end="  ")
    if (idx + 1) % 6 == 0:
        print()
print("\n")

# 3. KATMAN 5 VE KATMAN 6 İÇİN ATTENTION AĞIRLIKLARINI HESAPLAYAN KANCA
attention_haritalari = {}

def attn_kanca_olustur(katman_no, attn_modulu):
    def casus(modul, girdi, cikti):
        # c_attn katmanı (B, T, 3 * C) boyutunda birleşik Q, K, V üretir
        B, T, _ = cikti.shape
        n_head = attn_modulu.n_head
        head_dim = attn_modulu.n_embd // n_head

        q, k, v = cikti.split(attn_modulu.n_embd, dim=2)
        
        # (B, n_head, T, head_dim) şekline dönüştür
        q = q.view(B, T, n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, n_head, head_dim).transpose(1, 2)

        # Ölçeklenmiş nokta çarpımı (Scaled Dot-Product Attention)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        
        # Nedensel maske (Causal mask - gelecek token'lara bakmayı engeller)
        maske = torch.tril(torch.ones(T, T, device=cikti.device)).view(1, 1, T, T)
        att = att.masked_fill(maske == 0, float('-inf'))
        
        # Olasılık dağılımına çevir -> Boyut: (1, 8, T, T)
        att_probs = F.softmax(att, dim=-1)
        attention_haritalari[katman_no] = att_probs.detach().cpu()
    return casus

# Sadece Katman 5 ve Katman 6'nın c_attn projeksiyonlarına kanca takıyoruz
kancalar = []
for katman_no in [5, 6]:
    attn_mod = model.transformer.h[katman_no].attn
    kancalar.append(attn_mod.c_attn.register_forward_hook(attn_kanca_olustur(katman_no, attn_mod)))

with torch.no_grad():
    _ = model(girdi_tensoru)

for k in kancalar:
    k.remove()

# 4. SON POZİSYONUN ('5' TAHMİNİNİN YAPILDIĞI YER) DİKKAT DAĞILIMINI YAZDIRMA
for katman_no in [5, 6]:
    print(f"==================================================================")
    print(f"KATMAN {katman_no} DİKKAT BAŞLIKLARI (Son Token -> Önceki Token'lara Dikkat)")
    print(f"==================================================================")
    
    # (8, T, T) matrisinden sadece en son satırı (-1) alıyoruz -> Boyut: (8, T)
    son_token_dikkati = attention_haritalari[katman_no][0, :, -1, :]
    
    for head_no in range(gptconf.n_head):
        head_skorlari = son_token_dikkati[head_no]
        # En çok dikkat edilen ilk 5 token'ı bul
        en_yuksek_skorlar, en_yuksek_idx = torch.topk(head_skorlari, k=5)
        
        odak_listesi = []
        for i in range(5):
            idx = en_yuksek_idx[i].item()
            skor = en_yuksek_skorlar[i].item() * 100
            tok_adi = parcalar[idx].replace('\n', '\\n')
            odak_listesi.append(f"[{idx:02d}]'{tok_adi}' (%{skor:.1f})")
            
        print(f"Head {katman_no}.{head_no} -> " + " | ".join(odak_listesi))
    print()
