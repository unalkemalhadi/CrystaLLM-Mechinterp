import torch
import torch.nn.functional as F
from crystallm import GPT, GPTConfig, CIFTokenizer

# 1. Model ve Tokenizer Yükleme
device = "mps" if torch.backends.mps.is_available() else "cpu"
ckpt_path = "../crystallm_v1_small/ckpt.pt"  # Kendi ckpt.pt yolunu buraya yaz

checkpoint = torch.load(ckpt_path, map_location=device)
gptconf = GPTConfig(**checkpoint["model_args"])
model = GPT(gptconf)
state_dict = {k.replace("_orig_mod.", ""): v for k, v in checkpoint["model"].items()}
model.load_state_dict(state_dict)
model.eval().to(device)

tokenizer = CIFTokenizer()
n_layer = gptconf.n_layer
n_head = gptconf.n_head
head_dim = gptconf.n_embd // n_head

# 2. Tam CIF Formatında Sahte Değer (8.88) Promptu
def make_prompt(space_group):
    return (
        "data_Na4Cl4\n"
        "loop_\n"
        "_atom_type_symbol\n"
        "_atom_type_electronegativity\n"
        "_atom_type_radius\n"
        "_atom_type_ionic_radius\n"
        "Na 0.93 1.80 1.16\n"
        "Cl 3.16 1.00 1.67\n"
        f"_symmetry_space_group_name_H-M {space_group}\n"
        "_cell_length_a 8.88\n"
        "_cell_length_b 8.88\n"
        "_cell_length_c "
    )

tok_8 = tokenizer.encode(["8"])[0]
tok_5 = tokenizer.encode(["5"])[0]

def get_probs(prompt, ablate_layer=None, ablate_head=None):
    token_ids = tokenizer.encode(tokenizer.tokenize_cif(prompt))
    idx = torch.tensor([token_ids], dtype=torch.long, device=device)  # [1, seq_len]

    handle = None
    if ablate_layer is not None and ablate_head is not None:
        def hook_fn(module, inputs):
            # inputs[0] shape: [1, seq_len, n_embd]
            x = inputs[0].clone()
            B, T, C = x.shape
            x_heads = x.view(B, T, n_head, head_dim)
            x_heads[:, :, ablate_head, :] = 0.0
            return (x_heads.view(B, T, C),)

        handle = model.transformer.h[ablate_layer].attn.c_proj.register_forward_pre_hook(hook_fn)

    try:
        with torch.no_grad():
            logits, _ = model(idx)  # [1, 1, vocab_size]
            probs = F.softmax(logits[0, -1, :], dim=-1)
            return probs[tok_8].item() * 100, probs[tok_5].item() * 100
    finally:
        if handle is not None:
            handle.remove()

# 3. Baseline: Kübik (a=b=c) vs Tetragonal (a=b!=c)
prompt_cubic = make_prompt("Fm-3m_sg")
prompt_tetra = make_prompt("P4/mmm_sg")

p8_cub, p5_cub = get_probs(prompt_cubic)
p8_tet, p5_tet = get_probs(prompt_tetra)

print("=== BASELINE: SAHTE DEĞER (a = b = 8.88) KOPYALAMA TESTİ ===")
print(f"Kübik (Fm-3m_sg)       -> P('8' Kopya): %{p8_cub:5.2f} | P('5' Ezber): %{p5_cub:5.2f}")
print(f"Tetragonal (P4/mmm_sg) -> P('8' Kopya): %{p8_tet:5.2f} | P('5' Ezber): %{p5_tet:5.2f}")

# 4. Tüm 64 Başlıkta Tekil Sıfırlama (Zero-Ablation)
print("\n=== KOPYALAMA BAŞLIĞI TARAMASI (Kübik Koşulda P('8') Düşüşü) ===")
results = []
for l in range(n_layer):
    for h in range(n_head):
        p8_new, _ = get_probs(prompt_cubic, ablate_layer=l, ablate_head=h)
        drop = p8_cub - p8_new
        results.append((drop, l, h, p8_new))

results.sort(reverse=True)
for drop, l, h, p8_new in results[:10]:
    print(f"Head {l}.{h} kapatıldığında -> Yeni P('8'): %{p8_new:5.2f} | Düşüş: -{drop:5.2f}%")
    # 5. Kontrol: Tetragonal'de ve Head 0.5 Kapalıyken En Yüksek 5 Token
def print_top_k(prompt, title, ablate_layer=None, ablate_head=None, k=5):
    token_ids = tokenizer.encode(tokenizer.tokenize_cif(prompt))
    idx = torch.tensor([token_ids], dtype=torch.long, device=device)  # [1, seq_len]

    handle = None
    if ablate_layer is not None and ablate_head is not None:
        def hook_fn(module, inputs):
            x = inputs[0].clone()  # [1, seq_len, n_embd]
            B, T, C = x.shape
            x_heads = x.view(B, T, n_head, head_dim)
            x_heads[:, :, ablate_head, :] = 0.0
            return (x_heads.view(B, T, C),)

        handle = model.transformer.h[ablate_layer].attn.c_proj.register_forward_pre_hook(hook_fn)

    try:
        with torch.no_grad():
            logits, _ = model(idx)  # [1, 1, vocab_size]
            probs = F.softmax(logits[0, -1, :], dim=-1)
            top_probs, top_ids = torch.topk(probs, k)
    finally:
        if handle is not None:
            handle.remove()

    print(f"\n=== {title} (İlk {k} Token) ===")
    for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
        tok_str = repr(tokenizer.decode([tid]))
        print(f"  Token {tok_str:<12} -> %{p * 100:5.2f}")

print_top_k(prompt_tetra, "Tetragonal (P4/mmm_sg) — Normal")
print_top_k(prompt_cubic, "Kübik (Fm-3m_sg) — Head 0.5 KAPALI", ablate_layer=0, ablate_head=5)

