import torch
import torch.nn.functional as F
from crystallm import GPT, GPTConfig, CIFTokenizer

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
n_head = gptconf.n_head
head_dim = gptconf.n_embd // n_head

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

id_5 = tokenizer.token_to_id['5']
id_4 = tokenizer.token_to_id['4']

def metrik_hesapla(logits):
    son = logits[0, -1, :]
    probs = F.softmax(son, dim=-1)
    return (son[id_5] - son[id_4]).item(), probs[id_5].item() * 100, probs[id_4].item() * 100

# 1. Temiz koşudan Katman 5 ve 6 son token head çıktılarını kaydet: [n_head, head_dim]
clean_cache = {}
def cache_hook(layer_idx):
    def pre_hook(module, inputs):
        x = inputs[0].detach()  # [1, seq_len, 512]
        B, T, C = x.shape
        clean_cache[layer_idx] = x.view(B, T, n_head, head_dim)[0, -1, :, :].clone()
    return pre_hook

handles = [model.transformer.h[l].attn.c_proj.register_forward_pre_hook(cache_hook(l)) for l in [5, 6]]
with torch.no_grad():
    clean_logits, _ = model(clean_ids)
for h in handles:
    h.remove()

clean_diff, clean_p5, clean_p4 = metrik_hesapla(clean_logits)

with torch.no_grad():
    corr_logits, _ = model(corrupted_ids)
corr_diff, corr_p5, corr_p4 = metrik_hesapla(corr_logits)

# 2. Katmanlar arası çoklu başlık yamalama
def cross_layer_patch(layer_heads_dict):
    def make_patch_hook(layer_idx, heads):
        def pre_hook(module, inputs):
            x = inputs[0].clone()  # [1, seq_len, 512]
            B, T, C = x.shape
            x_h = x.view(B, T, n_head, head_dim)
            for h_idx in heads:
                x_h[0, -1, h_idx, :] = clean_cache[layer_idx][h_idx, :]
            return (x_h.view(B, T, C),)
        return pre_hook

    patch_handles = [
        model.transformer.h[l].attn.c_proj.register_forward_pre_hook(make_patch_hook(l, hs))
        for l, hs in layer_heads_dict.items()
    ]
    with torch.no_grad():
        patched_logits, _ = model(corrupted_ids)
    for h in patch_handles:
        h.remove()

    diff, p5, p4 = metrik_hesapla(patched_logits)
    rec = ((diff - corr_diff) / (clean_diff - corr_diff)) * 100
    return diff, p5, p4, rec

print("=== KATMAN 5 -> 6 ÇOKLU BAŞLIK YAMALAMA (CIRCUIT SUFFICIENCY) ===\n")
print(f"Temiz (Na4Cl4, Z=4) -> Logit Farkı: {clean_diff:+.3f} | P('5'): %{clean_p5:.2f} | P('4'): %{clean_p4:.2f}")
print(f"Bozuk (NaCl,   Z=1) -> Logit Farkı: {corr_diff:+.3f} | P('5'): %{corr_p5:.2f} | P('4'): %{corr_p4:.2f}\n")

print(f"{'Yamalanan Devre':<34} | {'Logit Farkı':<12} | {'Kurtarma (%)':<13} | {'P(5)':<8} | {'P(4)':<8}")
print("-" * 86)

deneyler = [
    ("Top-2 Çekirdek (5.4 + 6.7)",        {5: [4], 6: [7]}),
    ("Top-4 Devre (5.1,5.4,5.6 + 6.7)",   {5: [1, 4, 6], 6: [7]}),
    ("Negatif Kontrol (5.2,5.5 + 6.4,6.5)", {5: [2, 5], 6: [4, 5]}),
    ("Tüm Katman 5 + 6 (16 Başlık)",      {5: list(range(8)), 6: list(range(8))}),
]

for ad, hedef in deneyler:
    diff, p5, p4, rec = cross_layer_patch(hedef)
    print(f"{ad:<34} | {diff:+12.3f} | {rec:+12.1f}% | %{p5:<7.2f} | %{p4:<7.2f}")
