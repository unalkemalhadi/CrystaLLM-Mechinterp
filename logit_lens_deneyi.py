# 1. GEREKLİ KÜTÜPHANELER
import re
from pathlib import Path
import torch
import torch.nn.functional as F
from pymatgen.core import Composition
from crystallm import GPT, GPTConfig, CIFTokenizer, get_atomic_props_block_for_formula

# 2. DONANIM, DETERMINİZM VE MODEL KURULUMU
torch.manual_seed(42)
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
ckpt_path = Path(__file__).resolve().parent.parent / 'crystallm_v1_small' / 'ckpt.pt'
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

# Orijinal crystallm'deki eval() dropout hatasına karşı dropout'u açıkça 0.0 yapıyoruz
model_args = dict(checkpoint['model_args'])
model_args['dropout'] = 0.0
gptconf = GPTConfig(**model_args)
model = GPT(gptconf)

state_dict = checkpoint['model']
for k, v in list(state_dict.items()):
    if k.startswith('_orig_mod.'):
        state_dict[k[len('_orig_mod.'):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.eval()
model.to(device)

tokenizer = CIFTokenizer()
rakam_idleri = [tokenizer.token_to_id[str(d)] for d in range(10)]


# 3. RESMİ CRYSTALLM EĞİTİM FORMATINDA PROMPT OLUŞTURUCU
def resmi_prompt_olustur(formul: str, space_group: str = "Fm-3m") -> str:
    comp_str = Composition(formul).formula.replace(" ", "")
    atom_blogu = get_atomic_props_block_for_formula(comp_str)
    metin = f"data_{comp_str}\n{atom_blogu}\n_symmetry_space_group_name_H-M {space_group}\n"
    metin = re.sub(r"^[ \t]+|[ \t]+$", "", metin, flags=re.MULTILINE)
    return metin + "_cell_length_a "


def gizli_durumlari_topla(girdi_tensoru: torch.Tensor):
    """
    Embed (pre-L0), her katmandaki Attention sonrası (L_i.attn) ve
    blok çıkışı / MLP sonrası (L_i.out) artık akım (residual stream) tensörlerini yakalar.
    """
    durumlar = []
    kancalar = []

    def embed_kancasi(modul, girdi, cikti):
        durumlar.append(("Embed(pre-L0)", cikti.detach().clone()))

    def attn_sonrasi_kanca(katman_no):
        # Block.forward: x = x + attn(ln_1(x)); x = x + mlp(ln_2(x))
        # Dolayısıyla ln_2 girişi tam olarak Attention sonrası artık akımdır.
        def pre_hook(modul, girdi):
            durumlar.append((f"L{katman_no}.attn", girdi[0].detach().clone()))
        return pre_hook

    def blok_cikis_kancasi(katman_no):
        def post_hook(modul, girdi, cikti):
            durumlar.append((f"L{katman_no}.out", cikti.detach().clone()))
        return post_hook

    kancalar.append(model.transformer.drop.register_forward_hook(embed_kancasi))
    for katman_no, blok in enumerate(model.transformer.h):
        kancalar.append(blok.ln_2.register_forward_pre_hook(attn_sonrasi_kanca(katman_no)))
        kancalar.append(blok.register_forward_hook(blok_cikis_kancasi(katman_no)))

    try:
        with torch.no_grad():
            son_logits, _ = model(girdi_tensoru)
    finally:
        for k in kancalar:
            k.remove()

    return durumlar, son_logits


def tek_pozisyon_logit_lens(vektor: torch.Tensor):
    """Sadece hedef tek pozisyon vektörünü ln_f -> lm_head'den geçirir."""
    with torch.no_grad():
        normlu = model.transformer.ln_f(vektor)
        logits = model.lm_head(normlu)
        olasiliklar = F.softmax(logits, dim=-1)
    return logits, olasiliklar


def logit_lens_raporla(formul: str, gercek_a: float, hedef_rakam: str):
    metin = resmi_prompt_olustur(formul)
    parcalar = tokenizer.tokenize_cif(metin)
    assert '<unk>' not in parcalar, f"Beklenmeyen <unk> token bulundu: {parcalar}"
    token_idleri = tokenizer.encode(parcalar)
    girdi_tensoru = torch.tensor([token_idleri], dtype=torch.long, device=device)

    durumlar, son_logits = gizli_durumlari_topla(girdi_tensoru)

    # Tutarlılık kontrolü: L7.out Logit Lens == model() çıktısı
    l7_logits, _ = tek_pozisyon_logit_lens(durumlar[-1][1][0, -1, :])
    max_fark = (l7_logits - son_logits[0, -1, :]).abs().max().item()

    print(f"\n=== {formul} (Deneysel a ≈ {gercek_a:.2f} Å, Hedef İlk Rakam: '{hedef_rakam}') ===")
    print(f"Token sayısı T={len(parcalar)} | <unk>=0 | L7 vs forward max_diff={max_fark:.2e}")
    print(f"{'Aşama':<14} | {'1. Aday':<18} | {'2. Aday':<18} | {'3. Aday':<18} | {'P(hedef|0-9)':<12} | {'‖h‖'}")
    print("-" * 100)

    for asama_adi, tensor in durumlar:
        son_vektor = tensor[0, -1, :]
        vektor_norm = son_vektor.norm().item()
        logits, olasiliklar = tek_pozisyon_logit_lens(son_vektor)

        en_iyi_3_prob, en_iyi_3_id = torch.topk(olasiliklar, k=3)
        adaylar = []
        for i in range(3):
            tok_str = repr(tokenizer.decode([en_iyi_3_id[i].item()]))
            adaylar.append(f"{tok_str} (%{en_iyi_3_prob[i].item() * 100:4.1f})")

        # Sadece 0-9 rakamları arasındaki koşullu olasılık (weight-tying / 'y' artefaktını ayrıştırmak için)
        rakam_probs = F.softmax(logits[rakam_idleri], dim=-1)
        hedef_rakam_prob = rakam_probs[int(hedef_rakam)].item() * 100

        print(f"{asama_adi:<14} | {adaylar[0]:<18} | {adaylar[1]:<18} | {adaylar[2]:<18} | %{hedef_rakam_prob:10.1f} | {vektor_norm:5.1f}")

    return parcalar, girdi_tensoru


# 4. ÇOKLU KRİSTAL LOGİT LENS (ÖNSEL DAĞILIM '5' İLE FİZİKSEL AYRIŞMAYI AYIRMAK İÇİN)
print("Not: Erken katmanlarda ' ' görülmesi weight tying (wte == lm_head) özdeşlik artefaktıdır;")
print("     Katman 4-5'teki 'y' / 'P6_122' ise ham Logit Lens'in ara-katman baz kayması (representation drift) etkisidir.")

test_kristalleri = [
    ("Na4Cl4", 5.64, "5"),
    ("Li4F4",  4.03, "4"),
    ("K4Br4",  6.60, "6"),
]

nacl_parcalar, nacl_girdi = None, None
for formul, gercek_a, hedef_rakam in test_kristalleri:
    parcalar, girdi_t = logit_lens_raporla(formul, gercek_a, hedef_rakam)
    if formul == "Na4Cl4":
        nacl_parcalar, nacl_girdi = parcalar, girdi_t


# 5. Na4Cl4 İÇİN TAM SAYI ÜRETİMİ VE BASAMAK BAZLI (TAM SAYI + ONDALIK) LOGİT LENS
print("\n=== Na4Cl4 OTOREGRESİF TAMAMLAMA VE BASAMAK BAZLI LOGİT LENS ===")
print("Son 5 girdi token'ı:", nacl_parcalar[-5:])

uretilen_id = nacl_girdi.clone()
with torch.no_grad():
    for _ in range(12):
        # block_size (1024) sınırını koruyarak ileri besleme yap
        girdi_kirpilmis = uretilen_id[:, -gptconf.block_size:]
        cikti_logits, _ = model(girdi_kirpilmis)
        yeni_token = torch.argmax(cikti_logits[0, -1, :]).view(1, 1)
        uretilen_id = torch.cat((uretilen_id, yeni_token), dim=1)

tam_metin = tokenizer.decode(uretilen_id[0].tolist())
uretilen_a = tam_metin.split("_cell_length_a ")[-1].split("\n")[0].strip()
print(f"Üretilen _cell_length_a değeri: {uretilen_a}")
print("Devam metni:\n" + tam_metin[-60:])

# Üretilen sayının her basamağı (örn. '5', '.', '5', '6', '9', '2') için katman çıkışları
basamak_tokenlari = tokenizer.tokenize_cif(resmi_prompt_olustur("Na4Cl4") + uretilen_a)
basamak_girdi = torch.tensor([tokenizer.encode(basamak_tokenlari)], dtype=torch.long, device=device)
basamak_durumlar, _ = gizli_durumlari_topla(basamak_girdi)
katman_cikislari = [(ad, t) for ad, t in basamak_durumlar if ad.endswith(".out")]

baslangic_pos = len(nacl_parcalar) - 1  # '_cell_length_a ' sonundaki boşluk pozisyonu
print("\nBasamak Bazlı Katman Çıkış Tahminleri (L0.out -> L7.out):")
for adim in range(len(basamak_tokenlari) - len(nacl_parcalar)):
    pos = baslangic_pos + adim
    hedef_karakter = basamak_tokenlari[pos + 1]
    satir = []
    for ad, t in katman_cikislari:
        _, probs = tek_pozisyon_logit_lens(t[0, pos, :])
        p_val, tid = torch.max(probs, dim=-1)
        tok = repr(tokenizer.decode([tid.item()]))
        satir.append(f"{ad[:-4]}:{tok}({p_val.item()*100:3.0f}%)")
    print(f"  Hedef {repr(hedef_karakter):<5} | " + " | ".join(satir))


