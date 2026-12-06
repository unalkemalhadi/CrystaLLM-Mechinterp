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
n_layers = gptconf.n_layer  # 8

# 2. 16 KÜBİK KRİSTAL VERİ SETİ (Fm-3m_sg, Z=4)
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

# 3. TEST A: TÜM KATMANLARDA (0-7) ATTENTION ABLATION TARAMASI (Na4Cl4)
def zero_attn_hook(module, inputs, output):
    return torch.zeros_like(output)

nacl_ids = torch.tensor([tokenizer.encode(tokenizer.tokenize_cif(cif_olustur(*kristaller[4][:-1])))], dtype=torch.long, device=device)
id_5 = tokenizer.token_to_id['5']

with torch.no_grad():
    base_logits, _ = model(nacl_ids)
    base_p5 = F.softmax(base_logits[0, -1, :], dim=-1)[id_5].item() * 100

attn_ablation_p5 = {}
for l in range(n_layers):
    h = model.transformer.h[l].attn.register_forward_hook(zero_attn_hook)
    with torch.no_grad():
        logits, _ = model(nacl_ids)
        attn_ablation_p5[l] = F.softmax(logits[0, -1, :], dim=-1)[id_5].item() * 100
    h.remove()

# 4. TEST B: TÜM KATMANLARDAN (0-7) SON TOKEN AKTİVASYONLARINI TOPLA
layer_acts = {l: [] for l in range(n_layers)}
def make_cache_hook(l_idx):
    def hook(module, inputs, output):
        # output shape: [1, seq_len, 512] -> son token: [512]
        layer_acts[l_idx].append(output[0, -1, :].detach().cpu().clone())
    return hook

handles = [model.transformer.h[l].register_forward_hook(make_cache_hook(l)) for l in range(n_layers)]
y_list, names = [], []
with torch.no_grad():
    for item in kristaller:
        ids = torch.tensor([tokenizer.encode(tokenizer.tokenize_cif(cif_olustur(*item[:-1])))], dtype=torch.long, device=device)
        model(ids)
        y_list.append(item[-1])
        names.append(item[0])
for h in handles:
    h.remove()

y = torch.tensor(y_list).unsqueeze(1)  # [16, 1]
test_isimleri = {"Li4Br4", "Na4Cl4", "K4Br4", "Mg4O4"}
train_idx = [i for i, n in enumerate(names) if n not in test_isimleri]
test_idx  = [i for i, n in enumerate(names) if n in test_isimleri]
y_train, y_test = y[train_idx], y[test_idx]

print(f"=== KATMAN BAZLI TARAMA (KATMAN 0 -> 7) | Baseline P('5'): %{base_p5:.2f} ===\n")
print(f"{'Katman':<10} | {'Attn Yokken P(5)':<18} | {'MLP Probe MAE (Å)':<18} | {'Lineer Probe MAE (Å)'}")
print("-" * 76)

for l in range(n_layers):
    X = torch.stack(layer_acts[l])  # [16, 512]
    X_train, X_test = X[train_idx], X[test_idx]

    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True) + 1e-6
    X_train_n = (X_train - mean) / std
    X_test_n  = (X_test - mean) / std

    torch.manual_seed(42)
    mlp = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, 1))
    lin = nn.Linear(512, 1)
    opt_m = torch.optim.Adam(mlp.parameters(), lr=1e-2, weight_decay=1e-2)
    opt_l = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-1)

    for _ in range(400):
        opt_m.zero_grad(); F.mse_loss(mlp(X_train_n), y_train).backward(); opt_m.step()
        opt_l.zero_grad(); F.mse_loss(lin(X_train_n), y_train).backward(); opt_l.step()

    mlp.eval(); lin.eval()
    with torch.no_grad():
        mae_mlp = torch.mean(torch.abs(mlp(X_test_n) - y_test)).item()
        mae_lin = torch.mean(torch.abs(lin(X_test_n) - y_test)).item()

    print(f"Katman {l:<3} | %{attn_ablation_p5[l]:<17.2f} | {mae_mlp:<18.3f} | {mae_lin:.3f}")
