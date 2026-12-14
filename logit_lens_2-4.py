# Bu kod perovskitlerin uç değerli örneklerini resmi CrystaLLM formatında deneyerek
# modelin ara katmanlarda aile ortalaması ('4') tahmini yapıp yapmadığını sınar.
import re
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from pymatgen.core import Composition

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from crystallm import GPT, GPTConfig, CIFTokenizer, get_atomic_props_block_for_formula

torch.manual_seed(42)
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
ckpt_path = ROOT_DIR / "crystallm_v1_small" / "ckpt.pt"
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

model_args = dict(checkpoint["model_args"])
model_args["dropout"] = 0.0
gptconf = GPTConfig(**model_args)
model = GPT(gptconf)

state_dict = checkpoint["model"]
for k in list(state_dict.keys()):
    if k.startswith("_orig_mod."):
        state_dict[k[len("_orig_mod."):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.to(device)
model.eval()
for block in model.transformer.h:
    block.attn.dropout = 0.0

tokenizer = CIFTokenizer()


def resmi_prompt_olustur(formul: str, space_group: str = "Pm-3m") -> str:
    comp_str = Composition(formul).formula.replace(" ", "")
    atom_blogu = get_atomic_props_block_for_formula(comp_str)
    metin = f"data_{comp_str}\n{atom_blogu}\n_symmetry_space_group_name_H-M {space_group}\n"
    metin = re.sub(r"^[ \t]+|[ \t]+$", "", metin, flags=re.MULTILINE)
    return metin + "_cell_length_a "


# --- UÇ DEĞERLİ KÜBİK PEROVSKİTLER (Pm-3m, Resmi Eğitim Formatı) ---
BILESIKLER = [
    ("SrTiO3 (Referans, a=3.91, hedef='3')", "SrTiO3",  "3"),
    ("CsPbCl3 (a=5.60, hedef='5')",          "CsPbCl3", "5"),
    ("CsPbBr3 (a=5.87, hedef='5')",          "CsPbBr3", "5"),
    ("CsPbI3 (a=6.29, hedef='6')",           "CsPbI3",  "6"),
]


@torch.no_grad()
def greedy_a_uret(idx: torch.Tensor, max_new: int = 8) -> str:
    curr = idx.clone()
    for _ in range(max_new):
        lg, _ = model(curr[:, -gptconf.block_size:])
        nxt = torch.argmax(lg[0, -1, :]).view(1, 1)
        curr = torch.cat([curr, nxt], dim=1)
    metin = tokenizer.decode(curr[0].tolist())
    return metin.split("_cell_length_a ")[-1].split("\n")[0].strip()


def run_logit_lens(model, tokenizer, prompt, target_str, device):
    tokens = tokenizer.tokenize_cif(prompt)
    assert "<unk>" not in tokens, f"Prompt içinde <unk> token tespit edildi: {tokens}"

    token_ids = tokenizer.encode(tokens)
    target_id = tokenizer.encode([target_str])[0]
    four_id = tokenizer.encode(["4"])[0]
    idx = torch.tensor([token_ids], dtype=torch.long, device=device)

    layer_residuals = {}
    handles = []

    def make_hook(layer_idx):
        def hook_fn(module, inputs, output):
            layer_residuals[layer_idx] = output[:, -1, :].detach().clone()
        return hook_fn

    for l, block in enumerate(model.transformer.h):
        handles.append(block.register_forward_hook(make_hook(l)))

    try:
        with torch.no_grad():
            _ = model(idx)
            results = []
            for l in range(len(model.transformer.h)):
                h_l = layer_residuals[l]
                logits = model.lm_head(model.transformer.ln_f(h_l))[0]
                probs = F.softmax(logits, dim=-1)

                p_target = probs[target_id].item() * 100.0
                p_four = probs[four_id].item() * 100.0
                top_p, top_i = torch.topk(probs, 2)
                top1 = (repr(tokenizer.decode([top_i[0].item()])), top_p[0].item() * 100.0)
                top2 = (repr(tokenizer.decode([top_i[1].item()])), top_p[1].item() * 100.0)
                results.append((l, p_target, p_four, top1, top2))
    finally:
        for h in handles:
            h.remove()

    return results, greedy_a_uret(idx)


for ad, formul, hedef in BILESIKLER:
    prompt = resmi_prompt_olustur(formul)
    res, uretilen_a = run_logit_lens(model, tokenizer, prompt, hedef, device)
    print(f"\n=== {ad} | Model tahmini a = {uretilen_a} ===")
    for l, p_t, p_4, (t1, p1), (t2, p2) in res:
        print(f"  L{l} | P('{hedef}'): %{p_t:5.1f} | P('4'): %{p_4:5.1f} | 1. {t1:<10} (%{p1:5.1f}) | 2. {t2:<10} (%{p2:5.1f})")

