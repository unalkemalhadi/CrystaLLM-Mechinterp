import torch
import torch.nn.functional as F
from crystallm import GPT, GPTConfig, CIFTokenizer

# 1. DONANIM VE MODEL KURULUMU (Hardware & Model Setup)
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

# 2. TEMİZ (CLEAN: Z=4) VE BOZULMUŞ (CORRUPTED: Z=1) GİRDİLERİN HAZIRLANMASI
clean_cif = """data_Na4Cl4
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Na 0.93 1.80 1.16
Cl 3.16 1.00 1.67
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """

corrupted_cif = """data_NaCl
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
Na 0.93 1.80 1.16
Cl 3.16 1.00 1.67
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """

clean_ids = torch.tensor([tokenizer.encode(tokenizer.tokenize_cif(clean_cif))], dtype=torch.long, device=device)
corrupted_ids = torch.tensor([tokenizer.encode(tokenizer.tokenize_cif(corrupted_cif))], dtype=torch.long, device=device)

# Hedef token ID'leri ('5' ve '4')
id_5 = tokenizer.token_to_id['5']
id_4 = tokenizer.token_to_id['4']

# 3. ADIM 1: TEMİZ KOŞU (CLEAN RUN - data_Na4Cl4) VE HEAD ÇIKTILARINI KAYDETME
clean_head_outputs = {}

def clean_kayit_kancasi(katman_no):
    def pre_hook(modul, girdi):
        # girdi[0] boyutu: (B=1, T, n_embd=512) -> c_proj katmanına girmeden hemen önceki birleşik head çıktısı
        birlesik_cikti = girdi[0].detach()
        B, T, C = birlesik_cikti.shape
        n_head = gptconf.n_head
        head_dim = C // n_head
        # (1, T, 8, 64) olarak ayır ve sadece son token (-1) vektörünü sakla -> Boyut: (8, 64)
        ayrik_headler = birlesik_cikti.view(B, T, n_head, head_dim)
        clean_head_outputs[katman_no] = ayrik_headler[0, -1, :, :].clone()
    return pre_hook

kancalar = []
for katman_no in [5, 6]:
    kancalar.append(model.transformer.h[katman_no].attn.c_proj.register_forward_pre_hook(clean_kayit_kancasi(katman_no)))

with torch.no_grad():
    clean_logits, _ = model(clean_ids)

for k in kancalar:
    k.remove()

# Referans (Baseline) Skorlar
clean_probs = F.softmax(clean_logits[0, -1, :], dim=-1)
clean_logit_diff = (clean_logits[0, -1, id_5] - clean_logits[0, -1, id_4]).item()

with torch.no_grad():
    corrupted_logits, _ = model(corrupted_ids)

corrupted_probs = F.softmax(corrupted_logits[0, -1, :], dim=-1)
corrupted_logit_diff = (corrupted_logits[0, -1, id_5] - corrupted_logits[0, -1, id_4]).item()

print("=== REFERANS DURUMLAR (BASELINE) ===")
print(f"Temiz (data_Na4Cl4)    -> P('5'): %{clean_probs[id_5].item()*100:.2f} | P('4'): %{clean_probs[id_4].item()*100:.2f} | Logit Farkı ('5' - '4'): {clean_logit_diff:+.3f}")
print(f"Bozulmuş (data_NaCl)   -> P('5'): %{corrupted_probs[id_5].item()*100:.2f} | P('4'): %{corrupted_probs[id_4].item()*100:.2f} | Logit Farkı ('5' - '4'): {corrupted_logit_diff:+.3f}")
print(f"Kapatılması Gereken Toplam Logit Farkı (Total Effect): {clean_logit_diff - corrupted_logit_diff:+.3f}\n")

# 4. ADIM 2: TEK TEK HEAD YAMALAMA (SINGLE-HEAD ACTIVATION PATCHING)
def yamalama_kancasi(hedef_katman, hedef_head):
    def pre_hook(modul, girdi):
        birlesik_cikti = girdi[0].clone()
        B, T, C = birlesik_cikti.shape
        n_head = gptconf.n_head
        head_dim = C // n_head
        
        ayrik_headler = birlesik_cikti.view(B, T, n_head, head_dim)
        # NEDENSEL MÜDAHALE (Causal Intervention):
        # data_NaCl çalışırken sadece 'hedef_head' başlığının son token vektörünü data_Na4Cl4'ten gelenle değiştiriyoruz!
        ayrik_headler[0, -1, hedef_head, :] = clean_head_outputs[hedef_katman][hedef_head, :]
        
        return (ayrik_headler.view(B, T, C),)
    return pre_hook

print("=== KATMAN 5 VE KATMAN 6 TEKİL BAŞLIK YAMALAMA SONUÇLARI ===")
print(f"{'Başlık (Head)':<15} | {'Yeni P(5)':<12} | {'Yeni P(4)':<12} | {'Logit Farkı':<14} | {'Kazanılan Etki (Recovery)'}")
print("-" * 80)

toplam_fark = clean_logit_diff - corrupted_logit_diff
sonuclar = []

for katman_no in [5, 6]:
    for head_no in range(gptconf.n_head):
        kanca = model.transformer.h[katman_no].attn.c_proj.register_forward_pre_hook(
            yamalama_kancasi(katman_no, head_no)
        )
        
        with torch.no_grad():
            patched_logits, _ = model(corrupted_ids)
            
        kanca.remove()
        
        patched_probs = F.softmax(patched_logits[0, -1, :], dim=-1)
        p5 = patched_probs[id_5].item() * 100
        p4 = patched_probs[id_4].item() * 100
        patched_diff = (patched_logits[0, -1, id_5] - patched_logits[0, -1, id_4]).item()
        
        # Kurtarma Oranı (Normalized Patching Effect): %100 = tek başına tüm farkı kapattı
        kurtarma_yuzdesi = ((patched_diff - corrupted_logit_diff) / toplam_fark) * 100
        sonuclar.append((kurtarma_yuzdesi, katman_no, head_no, p5, p4, patched_diff))
        
        print(f"Head {katman_no}.{head_no:<9} | %{p5:<10.2f} | %{p4:<10.2f} | {patched_diff:<+14.3f} | %{kurtarma_yuzdesi:+.1f}")

# 5. EN GÜÇLÜ NEDENSEL BAŞLIKLARIN ÖZETİ
sonuclar.sort(reverse=True)
print("\n=== EN YÜKSEK NEDENSEL ETKİYE (CAUSAL EFFECT) SAHİP İLK 4 BAŞLIK ===")
for kurtarma, katman, head, p5, p4, diff in sonuclar[:4]:
    print(f"-> Head {katman}.{head}: Kurtarma Oranı = %{kurtarma:+.1f} (P('5') %{corrupted_probs[id_5].item()*100:.1f} -> %{p5:.1f})")
