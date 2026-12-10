"""Ortak yardımcılar: model yükleme (dropout düzeltmeli), prompt üretimi, iç durum yakalama."""
import os
import re
import torch
import torch.nn.functional as F
from crystallm import GPT, GPTConfig, CIFTokenizer
from crystallm._utils import get_atomic_props_block_for_formula

BURASI = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(BURASI, "..", "crystallm_v1_small", "ckpt.pt")
CKPT_YOLLARI = {
    "small": CKPT,
    "large": os.path.join(BURASI, "..", "crystallm_v1_large", "ckpt.pt"),
}


def model_yukle(device=None, boyut="small"):
    if boyut not in CKPT_YOLLARI:
        raise ValueError(f"Geçersiz boyut='{boyut}'. 'small' veya 'large' olmalı.")
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(CKPT_YOLLARI[boyut], map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["model_args"])
    model = GPT(cfg)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()})
    model.eval()
    # Eval modunda attention dropout'u kapalı (crystallm/_model.py'de de düzeltildi; burada ek güvence).
    for blok in model.transformer.h:
        blok.attn.dropout = 0.0
    model.to(device)
    return model, CIFTokenizer(), cfg, device


def _temizle(s):
    """Resmi bin/make_prompt_file.py ile uyumlu: satır başı/sonu boşlukları temizler."""
    return re.sub(r"^[ \t]+|[ \t]+$", "", s, flags=re.MULTILINE)


PROPS_BATIO3 = _temizle(get_atomic_props_block_for_formula("Ba1Ti1O3"))


def batio3_prompt(sg, a=None, b=None):
    s = f"data_Ba1Ti1O3\n{PROPS_BATIO3}\n_symmetry_space_group_name_H-M {sg}\n_cell_length_a "
    if a is None:
        return s
    s += f"{a:.4f}\n_cell_length_b "
    if b is None:
        return s
    return s + f"{b:.4f}\n_cell_length_c "


def kafes_prompt(data_ad, formul, sg, a, b):
    """Genel bileşik için a, b verilmiş ve '_cell_length_c ' ile biten resmi biçimli prompt."""
    props = _temizle(get_atomic_props_block_for_formula(formul))
    return (f"data_{data_ad}\n{props}\n_symmetry_space_group_name_H-M {sg}\n"
            f"_cell_length_a {a}\n_cell_length_b {b}\n_cell_length_c ")


def kaynak_etiketi(c, a_s, b_s):
    """c'nin her karakteri için kaynak: a / b / * (ikisi de) / ? (hiçbiri) / = (nokta)."""
    e = ""
    for i, ch in enumerate(c):
        ea = i < len(a_s) and ch == a_s[i]
        eb = i < len(b_s) and ch == b_s[i]
        e += "=" if ch == "." else ("*" if ea and eb else "a" if ea else "b" if eb else "?")
    return e


def kodla(tok, metin, device):
    return torch.tensor([tok.encode(tok.tokenize_cif(metin))], dtype=torch.long, device=device)


@torch.no_grad()
def deger_uret(model, tok, metin, device, max_tok=10):
    """Greedy olarak satır sonuna kadar bir sayı üretir (örn. '4.0123')."""
    ids = kodla(tok, metin, device)
    nl = tok.token_to_id["\n"]
    cikti = []
    for _ in range(max_tok):
        logits, _ = model(ids)
        nxt = int(logits[0, -1].argmax())
        if nxt == nl:
            break
        cikti.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
    return tok.decode(cikti)


class IcDurum:
    """Attention desenlerini, head çıktılarını (W_O sonrası) ve MLP çıktılarını yakalar."""

    def __init__(self, model, cfg):
        self.m, self.cfg = model, cfg
        self.nh, self.hs = cfg.n_head, cfg.n_embd // cfg.n_head
        self.att, self.head_out, self.mlp_out, self.resid_final = {}, {}, {}, None
        self._h = []

    def __enter__(self):
        for l, blok in enumerate(self.m.transformer.h):
            self._h.append(blok.attn.register_forward_pre_hook(self._att_hook(l)))
            self._h.append(blok.attn.c_proj.register_forward_pre_hook(self._z_hook(l)))
            self._h.append(blok.mlp.register_forward_hook(self._mlp_hook(l)))
        self._h.append(self.m.transformer.ln_f.register_forward_pre_hook(self._final_hook))
        return self

    def __exit__(self, *a):
        for h in self._h:
            h.remove()

    def _att_hook(self, l):
        def f(mod, inp):
            x = inp[0]
            B, T, C = x.shape
            q, k, _ = mod.c_attn(x).split(C, dim=2)
            q = q.view(B, T, self.nh, self.hs).transpose(1, 2)
            k = k.view(B, T, self.nh, self.hs).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / self.hs ** 0.5
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            self.att[l] = F.softmax(att.masked_fill(mask, float("-inf")), -1)[0].cpu()
        return f

    def _z_hook(self, l):
        def f(mod, inp):
            z = inp[0][0]  # [T, C]
            W = mod.weight  # [C_out, C_in]
            outs = [z[:, h * self.hs:(h + 1) * self.hs] @ W[:, h * self.hs:(h + 1) * self.hs].T
                    for h in range(self.nh)]
            self.head_out[l] = torch.stack(outs).cpu()  # [nh, T, C]
        return f

    def _mlp_hook(self, l):
        def f(mod, inp, out):
            self.mlp_out[l] = out[0].cpu()
        return f

    def _final_hook(self, mod, inp):
        self.resid_final = inp[0][0].cpu()


def dla(model, resid_final_pos, vektor, yon):
    """Direct logit attribution: vektörün (bileşen çıktısı) 'yon' (W_U farkı) üzerindeki katkısı.
    ln_f ölçeği son residual'dan dondurulur (standart yaklaşım)."""
    ln = model.transformer.ln_f
    std = (resid_final_pos.var(unbiased=False) + 1e-5).sqrt()  # CrystaLLM LayerNorm: F.layer_norm(eps=1e-5)
    v = (vektor - vektor.mean(-1, keepdim=True)) / std * ln.weight.detach().cpu()
    return v @ yon
