import torch
import torch.nn as nn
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

# 2. 16 FARKLI KÜBİK KRİSTAL VERİ SETİ (Fm-3m_sg, Z=4, Deneysel a [Å])
# (isim, katyon, en1, r1, ir1, anyon, en2, r2, ir2, gercek_a)
kristaller = [
    ("Li4F4",  "Li", 0.98, 1.45, 0.90, "F",  3.98, 0.50, 1.19, 4.03),
    ("Li4Cl4", "Li", 0.98, 1.45, 0.90, "Cl", 3.16, 1.00, 1.67, 5.13),
    ("Li4Br4", "Li", 0.98, 1.45, 0.90, "Br", 2.96, 1.15, 1.82, 5.50), # TEST
    ("Na4F4",  "Na", 0.93, 1.80, 1.16, "F",  3.98, 0.50, 1.19, 4.63),
    ("Na4Cl4", "Na", 0.93, 1.80, 1.16, "Cl", 3.16, 1.00, 1.67, 5.64), # TEST
    ("Na4Br4", "Na", 0.93, 1.80, 1.16, "Br", 2.96, 1.15, 1.82, 5.97),
    ("Na4I4",  "Na", 0.93, 1.80, 1.16, "I",  2.66, 1.40, 2.06, 6.47),
    ("K4F4",   "K",  0.82, 2.20, 1.52, "F",  3.98, 0.50, 1.19, 5.35),
    ("K4Cl4",  "K",  0.82, 2.20, 1.52, "Cl", 3.16, 1.00, 1.67, 6.29),
    ("K4Br4",  "K",  0.82, 2.20, 1.52, "Br", 2.96, 1.15, 1.82, 6.60), # TEST
    ("K4I4",   "K",  0.82, 2.20, 1.52, "I",  2.66, 1.40, 2.06, 7.07),
    ("Rb4Cl4", "Rb", 0.82, 2.35, 1.66, "Cl", 3.16, 1.00, 1.67, 6.58),
    ("Mg4O4",  "Mg", 1.31, 1.50, 0.86, "O",  3.44, 0.60, 1.26, 4.21), # TEST
    ("Ca4O4",  "Ca", 1.00, 1.80, 1.14, "O",  3.44, 0.60, 1.26, 4.81),
    ("Sr4O4",  "Sr", 0.95, 2.00, 1.32, "O",  3.44, 0.60, 1.26, 5.16),
    ("Ba4O4",  "Ba", 0.89, 2.15, 1.49, "O",  3.44, 0.60, 1.26, 5.54),
]

def cif_olustur(isim, k, en1, r1, ir1, a, en2, r2, ir2):
    return f"""data_{isim}
loop_
_atom_type_symbol
_atom_type_electronegativity
_atom_type_radius
_atom_type_ionic_radius
{k} {en1:.2f} {r1:.2f} {ir1:.2f}
{a} {en2:.2f} {r2:.2f} {ir2:.2f}
_symmetry_space_group_name_H-M Fm-3m_sg
_cell_length_a """

# 3. TEST A: KATMAN 6 ATTENTION SIFIRLAMA (SADECE KATMAN 6 MLP KALSIN)
def zero_attn_hook(module, inputs, output):
    return torch.zeros_like(output)

print("=== TEST A: KATMAN 6 ATTENTION ABLATION (Na4Cl4) ===")
nacl_cif = cif_olustur(*kristaller[4][:-1])
nacl_ids = torch.tensor([tokenizer.encode(tokenizer.tokenize_cif(nacl_cif))], dtype=torch.long, device=device)
id_5 = tokenizer.token_to_id['5']

with torch.no_grad():
    base_logits, _ = model(nacl_ids)
    base_p5 = F.softmax(base_logits[0, -1, :], dim=-1)[id_5].item() * 100

h_ablate = model.transformer.h[6].attn.register_forward_hook(zero_attn_hook)
with torch.no_grad():
    no_attn_logits, _ = model(nacl_ids)
    no_attn_p5 = F.softmax(no_attn_logits[0, -1, :], dim=-1)[id_5].item() * 100
h_ablate.remove()

print(f"Tam Model P('5'): %{base_p5:.2f}  -->  Katman 6 Attention Yokken (Sadece MLP) P('5'): %{no_attn_p5:.2f}\n")

# 4. TEST B: KATMAN 5 ÇIKIŞINDAN ATTENTION OLMADAN MLP / LINEER SONDA EĞİTİMİ
# Katman 5 çıkışı shape: [1, seq_len, 512] -> son token: [512]
layer5_cache = {}
def layer5_hook(module, inputs, output):
    layer5_cache['out'] = output[0, -1, :].detach().clone()

h_l5 = model.transformer.h[5].register_forward_hook(layer5_hook)

X_list, y_list, names = [], [], []
with torch.no_grad():
    for item in kristaller:
        cif = cif_olustur(*item[:-1])
        ids = torch.tensor([tokenizer.encode(tokenizer.tokenize_cif(cif))], dtype=torch.long, device=device)
        model(ids)
        X_list.append(layer5_cache['out'].cpu())
        y_list.append(item[-1])
        names.append(item[0])
h_l5.remove()

X = torch.stack(X_list)                # [16, 512]
y = torch.tensor(y_list).unsqueeze(1)  # [16, 1]

test_isimleri = {"Li4Br4", "Na4Cl4", "K4Br4", "Mg4O4"}
train_idx = [i for i, n in enumerate(names) if n not in test_isimleri]
test_idx  = [i for i, n in enumerate(names) if n in test_isimleri]

X_train, y_train = X[train_idx], y[train_idx]
X_test,  y_test  = X[test_idx],  y[test_idx]

# Normalizasyon (sadece train istatistikleriyle - data leakage yok)
mean = X_train.mean(dim=0, keepdim=True)
std = X_train.std(dim=0, keepdim=True) + 1e-6
X_train_n = (X_train - mean) / std
X_test_n  = (X_test - mean) / std

torch.manual_seed(42)

# Model 1: 2 Katmanlı MLP (Attention olmadan doğrusal olmayan çözümleyici)
mlp = nn.Sequential(
    nn.Linear(512, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)
opt_mlp = torch.optim.Adam(mlp.parameters(), lr=1e-2, weight_decay=1e-2)

# Model 2: Lineer Sonda (Kontrol grubu)
linear_probe = nn.Linear(512, 1)
opt_lin = torch.optim.Adam(linear_probe.parameters(), lr=1e-2, weight_decay=1e-1)

for _ in range(400):
    opt_mlp.zero_grad()
    loss_m = F.mse_loss(mlp(X_train_n), y_train)
    loss_m.backward()
    opt_mlp.step()

    opt_lin.zero_grad()
    loss_l = F.mse_loss(linear_probe(X_train_n), y_train)
    loss_l.backward()
    opt_lin.step()

mlp.eval()
linear_probe.eval()
with torch.no_grad():
    pred_mlp = mlp(X_test_n).squeeze(1)
    pred_lin = linear_probe(X_test_n).squeeze(1)

print("=== TEST B: KATMAN 5 ÇIKIŞINDAN ATTENTION OLMADAN KAFES SABİTİ TAHMİNİ (GÖRÜLMEMİŞ 4 TEST KRİSTALİ) ===")
print(f"{'Kristal':<10} | {'Gerçek a (Å)':<13} | {'MLP Tahmini':<13} | {'MLP Hata':<10} | {'Lineer Tahmin':<14} | {'Lineer Hata'}")
print("-" * 85)

mlp_hatalar, lin_hatalar = [], []
for idx_pos, orig_idx in enumerate(test_idx):
    gercek = y_test[idx_pos].item()
    m_tahmin = pred_mlp[idx_pos].item()
    l_tahmin = pred_lin[idx_pos].item()
    m_hata = abs(gercek - m_tahmin)
    l_hata = abs(gercek - l_tahmin)
    mlp_hatalar.append(m_hata)
    lin_hatalar.append(l_hata)
    print(f"{names[orig_idx]:<10} | {gercek:<13.2f} | {m_tahmin:<13.2f} | {m_hata:<10.2f} | {l_tahmin:<14.2f} | {l_hata:.2f}")

print("-" * 85)
print(f"Ortalama Mutlak Hata (MAE) -> MLP: {sum(mlp_hatalar)/len(mlp_hatalar):.3f} Å | Lineer Sonda: {sum(lin_hatalar)/len(lin_hatalar):.3f} Å")
