# CrystaLLM: Çelişkili Kafes Girdileri Deneyleri (Antigravity)

Bu klasördeki kodlar **Antigravity** tarafından yazıldı ve `Kemal's code/` klasöründen bağımsızdır.
Model: `crystallm_v1_small` (8 katman (layer), 8 head, d_model = 512, 25M parametre). Donanım: Apple Silicon (MPS).

Çalıştırma (proje kökünden):
```bash
cd antigravity_deneyler
../venv/bin/python <script>.py        # grafikler sonuclar/ klasörüne yazılır
```

---

## 0. Düzeltilen hata: eval modunda açık kalan attention dropout'u

`crystallm/_model.py` içindeki `CausalSelfAttention.forward`, `scaled_dot_product_attention` fonksiyonunu
`dropout_p=self.dropout` (= 0.1) ile çağırıyordu. Bu yüzden **`model.eval()` kullanılsa bile dropout açık kalıyordu**
ve aynı girdi farklı çıktılar veriyordu: aynı prompt'ta P('3') bir koşuda 0.955, diğerinde 0.963 çıktı.

Düzeltme (tek satır, kütüphanede):
```python
dropout_p=self.dropout if self.training else 0.0
```
Kütüphane editable (düzenlenebilir) modda kurulu olduğu için bu düzeltme `Kemal's code/` altındaki **tüm scriptleri** kapsar.
Düzeltmeden sonra model deterministik çalışıyor. Ek güvence olarak `ortak.py` dropout'u ayrıca kapatıyor.

> Önceki patching ve ablation sonuçlarında küçük farklar (örneğin "%0.01 düşüş") gürültü olabilir; bu deneyleri yeniden çalıştırmak önerilir.

---

## 0.5. Kod Denetimi ve Düzeltmeler (Code Audit & Fixes)

Tüm kodlar (`crystallm/_model.py`, `ortak.py` ve A–O deneyleri) satır satır denetlendi ve 200M modelde dropout hatası olmadığı doğrulandı:

- **200M Dropout Kontrolü:** `crystallm_v1_large` aynı [crystallm/_model.py](file:///Users/kemal/Desktop/bitirme_projesi/CrystaLLM/crystallm/_model.py) dosyasını kullanır (`dropout_p=self.dropout if self.training else 0.0`). Hem 25M hem 200M için aktif dropout modülü sayısı **`0`** ve iki ardışık forward pass **`torch.equal == True`**.
- **Düzeltilen 7 Hata / Eksik:**
  1. **`ortak.py` resmi prompt formatı:** Resmi `bin/make_prompt_file.py` ile uyumlu olacak şekilde `get_atomic_props_block_for_formula` çıktısındaki satır başı/sonu boşluklar temizlendi (`re.sub(r"^[ \t]+|[ \t]+$", "", ..., flags=re.MULTILINE)`). Bu düzeltme sonrası 25M BaTiO₃ kübik `a` tahmini `4.0374 → 3.9904 Å` oldu (deneysel `3.996 Å`'ya çok yakın).
  2. **`e_basamak_logit_lens.py` sahte `a == b` kontrolü:** Eski kod yalnızca `A == B` koşulunu kontrol ettiği için ondalıklar farklıydı (`.1357 != .2468`). Gerçek `a == b` kontrolü (`A.1357 == A.1357` ve `A.2468 == A.2468`, n=14) eklendi ve 3. ondalıkta çelişkinin karar katmanını `5.79 → 7.02`'ye ertelediği görüldü.
  3. **`b_basamak_kaynak.py` sınıflandırma ve ondalık takas kontrolü (Decimal Swap Control):** İki haneli sayılar (`39.4000`, `11.2357`) ve boş kümeler için `len(c) == 6 and c[1] == '.'` kontrolü eklendi; ayrıca `.1357` ↔ `.2468` takas testi eklenerek hibrit davranışın rakam tercihi değil konum etkisi olduğu doğrulandı.
  4. **`c_hibrit_mekanizma.py` & `f_induction_head_testi.py`:** `poz()` dinamik `'.'` aramasıyla düzeltildi ve K1 etkisinden izole **Sadece K2 (K2-only)** davranışsal ablasyon eklendi.
  5. **`d_ayrisma_noktasi.py`:** Tam sayı aralığı `3..9` olarak eşitlendi ve `c[1] == '.'` koruması eklendi.
  6. **`k_duzeltilmis_probing_ve_yonlendirme.py` & `o_200m_faz_ve_yonlendirme.py`:** 45 perovskit formülü resmi `comp.formula.replace(" ", "")` (elektronegatiflik sırası + boşluksuz `props`) formatına geçirildi (`6/45` formüldeki sıralama farkı giderildi).
  7. **`b`–`g` scriptleri:** Bağımsız çalıştırmada hata vermemesi için `os.makedirs(CIKTI, exist_ok=True)` eklendi (`l_sdca_path_42cift.py`'ye de geçerli `{A, B}` filtresi eklendi).

---

## Terimler sözlüğü (Glossary)

| Türkçe | İngilizce | Anlamı |
|---|---|---|
| Hibrit çıktı | hybrid / chimeric output | c'nin bir kısmı a'dan, bir kısmı b'den kopyalanmış sayı (örn. a=3.1357, b=6.2468 → c=**6.1357**) |
| Kaynak takibi | source tracing | Çıktının her basamağının hangi girdiden geldiğini etiketleme |
| Ayrışma noktası | divergence point | a ve b'nin ilk farklılaştığı basamak |
| Doğrudan logit katkısı | direct logit attribution (DLA) | Bir bileşen çıktısının, ara katmanlardan geçmeden doğrudan logit farkına katkısı |
| Sıfırlama ablasyonu | zero-ablation | Bir head'in çıktısını 0 yapıp etkisini ölçmek |
| Logit merceği | logit lens | Ara katman residual'ını ln_f + unembedding'den geçirerek "o an ne tahmin ediyor" diye okumak |
| Karar katmanı | decision layer | Top-1 tahminin son cevaba eşitlenip bir daha değişmediği ilk katman |
| Kopyalama / indüksiyon head'i | induction head | "Daha önce X'ten sonra Y gelmişti; şimdi X var, o halde Y" kalıbını uygulayan head |
| Geç devralma | late override | Ara katmanlarda öne çıkan cevabın son katmanda tersine çevrilmesi |
| Kaynak ayrıştırmalı nedensel atıf | Source-Decomposed Causal Attribution (SDCA) | Bir head'in çıktısını anlamsal kaynak alanlarına göre ayrıştırıp yalnızca hedef alanın alt akış etkisini ölçmek |
| Halat çekme başlığı | tug-of-war head | Tek bir head içinde farklı kaynak alanlarının (`cell_a` vs `cell_b`) zıt yönlerde nedensel itki uygulaması |
| Rakam yazıcı nöron | digit-writer neuron | Çelişkiye özgü olmayan, belirli bir rakamı doğrudan logit'e yazan MLP nöronu |
| Simetri anahtarı devresi | symmetry-gating circuit | Uzay grubu token'ının modeli "kopyalama modu" ile "prior modu" arasında anahtarlaması |
| Gizil faz geçişi | latent phase transition | Embedding interpolasyonu boyunca model çıktısının kritik bir eşikte ($\lambda_c$) keskin biçimde faz değiştirmesi |
| Lineer temsil hipotezi | Linear Representation Hypothesis (LRH) | Fiziksel/anlamsal özelliklerin residual stream'de doğrusal yönler olarak kodlanması |
| Nedensel lineer yönlendirme | causal linear steering | Öğrenilmiş bir fiziksel yön vektörünü residual stream'e ekleyerek model çıktısını sürekli kaydırmak |
| Sönümleme indeksi | Cancellation Index (CI) | $1 - |\Delta_{\text{ZA}}| / \sum_g |\Delta_g|$: bir head içindeki zıt kaynakların zero-ablation'da birbirini ne oranda gizlediği |
| Asimetrik kaynak-alan müdahalesi | asymmetric source-field ablation | Aynı head'den yalnızca tek bir alanın (`cell_a` veya `cell_b`) çıktısını seçici olarak çıkarıp zıt davranışsal kaymayı doğrulamak |
| Devre evrenselliği | circuit universality | Farklı bileşik ve uzay gruplarında aynı başlık/alan rollerinin korunması |
| SDCA-Path | Source-Decomposed Causal Attribution to Downstream Neurons | $(\text{head} \leftarrow \text{alan})$ müdahalesinin alt akış MLP nöronlarının DLA katkısında oluşturduğu değişimi ölçmek |

Notasyon: `[b=aaaa]` → tam sayı b'den, dört ondalık a'dan gelmiş. `*` = iki kaynakta da aynı, `?` = hiçbirinde yok.

---

## Önceki Deneylerin Değerlendirmesi (`Kemal's code/`)

`Kemal's code/` klasöründeki scriptler dropout düzeltmesinden sonra (hiçbir dosyaya dokunulmadan) deterministik olarak yeniden çalıştırıldı ve metodolojik açıdan incelendi. Öne çıkan 5 bulgu:

1. **Dropout hatasının `activation_patching_deneyi.py`, `patching_heat_map.py` ve `multi_head_patching.py` üzerindeki etkisi:**
   - Hata öncesi `patching_heat_map.py` Head 5.7 = **+25.4%**, Head 6.6 = **-19.8%**, Head 5.2 = **+18.0%** gösteriyordu.
   - Deterministik yeniden çalıştırmada Katman 5–6'daki **tüm 16 başlığın tekil kurtarma oranları `-4.0%` ile `+4.8%` arasında** çıktı (Head 5.7 = `-0.2%`, Head 6.6 = `+1.8%`, en yüksek 6.4 = `+4.8%`).
   - `multi_head_patching.py` içinde negatif kontrol (`+5.2%`), Top-4 devreyi (`+2.8%`) geçti; 16 başlığın tamamını yamalamak bile yalnızca `+15.2%` kurtarma sağladı. Bunun iki nedeni var: (i) hata öncesi %10 eval dropout'u karar sınırındaki gürültüyü abartmıştı; (ii) `data_Na4Cl4` vs `data_NaCl` (`Z=4` vs `Z=1`) bilgisi daha Katman 0'da (L0 attention ablation `P('5')`'i `%99.84`'ten `%5.97`'ye düşürüyor) ve MLP'lerde residual stream'e yazılıyor, ayrıca iki prompt arasında 2 token'lık uzunluk farkı (length mismatch) var.
2. **Lineer sonda (linear probe) optimizasyon hatası (`layer5_mlp_deneyi.py`, `layer_sweep_probing.py`):**
   - `nn.Linear(512, 1)` tüm katmanlarda `MAE = 2.23–2.33 Å` (ortalama tahminden bile kötü), 2 katmanlı MLP ise `0.32–0.77 Å` vermişti.
   - Bu sonuç "kafes sabiti doğrusal kodlanmıyor" izlenimi doğuruyordu; oysa hata `y` merkezlenmeden `Adam(lr=1e-2, weight_decay=1e-1)` kullanılmasından kaynaklanıyordu (`weight_decay=0.1` bias'ı sıfıra çekiyordu; öte yandan 32,832 parametreli MLP yalnızca 12 eğitim örneğine aşırı uyum sağlıyordu). **Deney K** bu hatayı `RidgeCV` ile düzelttiğinde doğrusal MAE `0.045 Å`'ya düşüyor.
3. **Olasılık doygunluğu (probability saturation) ve çift kaynak yedekliliği (`kopyalama_devresi_deneyi.py`):**
   - Hem `a=8.88` hem `b=8.88` verilip softmax olasılığı `P('8')` izlendiğinde, iki kaynak birbirini yedeklediği ve softmax doygunluğa ulaştığı için tüm 64 head için düşüş `%0.00–%0.01` görünüyordu. Çelişkili (`a != b`) girdiler ve logit-farkı metriği (Deney C/F/H) gerçek kopyalama devresini (`5.0`, `5.4`, `5.6`, `4.3`) ortaya çıkardı.
4. **Uzay grubu tokenizasyon hatası (`ilk_deney.py`):**
   - `_symmetry_space_group_name_H-M 'F m -3 m'` iki adet `<unk>` token'ı üretiyor; CrystaLLM `Fm-3m_sg` biçimini bekliyor (sonraki scriptlerde düzeltilmiş).
5. **Ezberlenmiş fizik (`_cell_length_a`) vs bağlam içi kopyalama (`_cell_length_c`) ayrımı:**
   - `layer7_ablation_deneyi.py` ve `tum_katmanlar_ablation.py`, Katman 7 atlandığında `_cell_length_a` ilk rakamının `%86–%99.8` korunduğunu (ancak sonraki token'ların `5y,,,,,,` şeklinde bozulduğunu) gösterdi. Deney C ve I ise `_cell_length_c` üzerinde MLP7'nin belirleyici olduğunu gösterdi.

---

## A. Davranış haritası (behavioral map) — `a_davranis_haritasi.py`

Yalnızca uzay grubu verildiğinde (resmi boşluksuz prompt ile) model kendiliğinden şunları üretiyor:

| Uzay grubu | a | b | c |
|---|---|---|---|
| Pm-3m | **3.9904** | **3.9904** | **3.9904** |
| P4mm | 3.5223 | 3.5223 | **6.0932** (gerçek: 3.99 / 4.03) |
| P4/mmm | 4.0832 | 4.0832 | 4.8722 |
| Amm2 | 3.9442 | 5.5562 | 5.5566 |
| R3m | 5.5442 | 5.5442 | 5.2222 |

Çelişkili (a, b) çiftlerinde üretilen c:

| (a, b) | Pm-3m | P4mm | P4/mmm | Amm2 | R3m |
|---|---|---|---|---|---|
| (3.99, 3.99) | 3.9900 | 4.0104 | 4.0102 | 6.2122 | 6.9822 |
| (3.99, 4.03) | 3.9900 | 4.0104 | 4.8512 | 6.1268 | 6.9922 |
| (4.00, 6.00) | 6.0000 | 4.7992 | 3.9002 | 6.0003 | 6.9912 |
| (6.00, 4.00) | 6.0000 | 4.7662 | 3.7442 | 6.0002 | 5.6972 |
| (4.00, 8.88) | 8.8800 | 3.9444 | 3.9042 | 5.2012 | 7.2622 |
| (8.88, 4.00) | 8.8800 | 4.7562 | 30.1044 | 3.5022 | 4.0001 |
| (8.88, 8.88) | 8.8800 | 44.4000 | 31.8444 | 3.6402 | 3.6902 |

- **Kübik:** c daima girdilerden biri; model **kopyalıyor (copying)**.
- **P4mm:** normal aralıkta girdileri büyük ölçüde yok sayıp c ≈ 4.0–4.8'e dönüyor (memorized prior); `a=b=8.88` gibi uç OOD girdide `44.4000` olarak kırılıyor.
- **P4/mmm:** a=8.88 olduğunda c ≈ 30–32 Å gibi saçma değerler (out-of-distribution failure).

![A](sonuclar/A_c_tarama.png)

---

## B. Basamak bazında kaynak takibi (digit-wise source tracing) — `b_basamak_kaynak.py`

a = A.1357, b = B.2468 olarak verildi; böylece her basamağın kaynağı okunabiliyor. Örnek satırlar (Pm-3m):

```
A=3:  3.1357[*=aaaa]  4.2357[b=baaa]  5.2468[b=bbbb]  6.1357[b=aaaa]  7.1357[b=aaaa] ...
A=6:  6.1357[a=aaaa]  6.1357[a=aaaa]  5.1357[b=aaaa]  6.1357[*=aaaa]  6.1357[a=aaaa]  11.2357[??=????] ...
```

**Ana bulgu:** model çoğunlukla **hibrit çıktı (hybrid output)** üretiyor: tam sayı bir kaynaktan, ondalık kısım neredeyse her zaman **a'dan**.
**Ondalık Takas Kontrolü (Decimal Swap Control, 42 A≠B çifti):**
- Orijinal (`a=.1357, b=.2468`): `saf a=0.429`, `saf b=0.048`, **`hib_ba=0.357`**, `hib_ab=0.000`, `diğer=0.167`
- Terslenmiş (`a=.2468, b=.1357`): `saf a=0.429`, `saf b=0.119`, **`hib_ba=0.333`**, `hib_ab=0.000`, `diğer=0.119`
Bu kontrol, hibrit çıktının belirli rakamlardan değil `a`/`b` konumundan kaynaklandığını doğrular.

![B](sonuclar/B_kaynak_Pm-3m_sg.png)

P4mm'de ise kopyalama neredeyse hiç yok (`?` etiketleri baskın): model kendi prior'ını üretiyor.

---

## C. İki karar noktasının mekanizması — `c_hibrit_mekanizma.py`

Örnek: a=3.1357, b=6.2468 → c=6.1357.

| Karar noktası | Metrik | DLA'nın büyük kısmı | Önemli head'ler (tüm pos. zero-ablation) |
|---|---|---|---|
| K1 (tam sayı) | logit('6') − logit('3') = +9.69 | **MLP7: +8.28**, MLP6: +1.58 | 2.3 (+4.60, karşı çalışıyor), 1.1 (+3.10), 0.5 (−2.73), 5.6 (−2.61) |
| K2 (1. ondalık) | logit('1') − logit('2') = +2.14 | **MLP7: +3.17**, MLP6: +0.54 | **5.0 (+6.77, b'yi itiyor)**, **5.6 (−3.13, a'yı itiyor)**, 5.4 (+2.48) |

- **Rakamı yazan MLP7.** Head'lerin doğrudan katkısı küçük; head'ler bilgiyi **taşıyor (move)**, MLP7 rakamı **yazıyor (write)**.

![C1](sonuclar/C_K1_tamsayi_3.1357_6.2468.png)
![C2](sonuclar/C_K2_ondalik_3.1357_6.2468.png)

---

## D. Ayrışma noktası deneyi (divergence point) — `d_ayrisma_noktasi.py`

a ve b'nin ilk k basamağı aynı, k. basamakta ayrışıyor (N = 60 rastgele çift / k, tam sayı `3..9`, Pm-3m):

| ayrışma basamağı | a kazanır | b kazanır | büyük rakam kazanır | sonrası kazananı izler | sonrası a |
|---|---|---|---|---|---|
| tam sayı | 0.48 | 0.50 | **0.75** | **0.58** | 0.86 |
| 1. ondalık | **0.92** | 0.08 | 0.53 | 0.95 | 0.90 |
| 2. ondalık | 0.87 | 0.13 | 0.62 | 1.00 | 0.87 |
| 3. ondalık | 0.75 | 0.25 | 0.43 | 1.00 | 0.75 |
| 4. ondalık | 0.70 | 0.30 | 0.52 | — | — |

Sonuçlar:
1. **Büyüklük kuralı yalnızca tam sayıda geçerli:** tam sayıda büyük olan %75 kazanıyor, ondalıklarda bu oran ≈ %50 (şans düzeyi). Model tam sayıyı "değer" olarak, ondalıkları "dizi" olarak işliyor gibi.
2. **Ondalıklarda a'ya güçlü bir öncelik (a-preference) var** ve sayının derinliklerine indikçe zayıflıyor (0.92 → 0.70).
3. **Hibrit çıktılar yalnızca tam sayı → ondalık geçişinde oluşuyor.** Ondalıkta ayrışma olduğunda model kazananı %95–100 tutarlılıkla izliyor; tam sayıda ayrışma olduğunda ise yalnızca %58.

![D](sonuclar/D_ayrisma_noktasi_Pm-3m_sg.png)

---

## E. Basamak bazlı logit lens (digit-wise logit lens) — `e_basamak_logit_lens.py`

41 geçerli çelişkili çift (`A≠B`, Pm-3m) vs **gerçek `a == b` tutarlı kontrolü** (`n=14`). Karar katmanı (decision layer) ortalamaları:

| Basamak | Karar katmanı (çelişki, `A≠B`) | Karar katmanı (tutarlı, `a==b`) |
|---|---|---|
| tam sayı | `7.73` | `7.57` |
| 1. ondalık | **`7.68`** | `7.07` |
| 2. ondalık | **`6.98`** | `6.14` |
| 3. ondalık | **`7.02`** | **`5.79`** |
| 4. ondalık | `6.00` | `6.00` |

Katman başına ortalama olasılıklar (`L0 = embedding, L8 = son çıktı`):
```
1. ond.  a: 0.00 0.00 0.00 0.00 0.00 0.00 0.01 0.14 0.83 | b: 0.00 0.00 0.00 0.00 0.01 0.01 0.09 0.44 0.17
3. ond.  a: 0.00 0.00 0.01 0.01 0.08 0.16 0.27 0.32 0.88 | b: 0.00 0.00 0.00 0.01 0.05 0.11 0.43 0.09 0.12
```

- **Çelişki kararı geciktiriyor:** Düzeltilmiş `a == b` kontrolüyle görülüyor ki çelişki altında karar özellikle 1., 2. ve 3. ondalıklarda **0.6–1.2 katman erteleniyor** (`5.79 → 7.02`).
- **Geç devralma (late override):** 1. ve 3. ondalıkta ara katmanlarda **b'nin rakamı önde** (`L7`: `0.44`'e `0.14`), ama **son blok kararı a lehine çeviriyor** (`0.83`'e `0.17`).

![E](sonuclar/E_basamak_logit_lens_Pm-3m_sg.png)

---

## F. Induction head hipotezinin tüm ızgarada testi — `f_induction_head_testi.py`

c'nin tam sayısı yazıldıktan sonra (`c = X.` konumunda) ölçülen attention (`n=41` geçerli çift):

| Skor | En yüksek head'ler |
|---|---|
| induction skoru = att(eşleşen kaynak) − att(eşleşmeyen) | **5.0: 0.48**, 5.4: 0.15, 5.6: −0.09, 5.7: 0.09 |
| a-yanlılığı (a-bias) = att(a) − att(b) | **4.3: 0.54**, **5.6: 0.44**, 5.4: −0.31 |

Davranışsal ablation (`[K1+K2]` tam üretim vs K1 sabit tutulmuş **`[Sadece K2]`** ondalık ablasyonu, 42 çift):

| Koşul | `[K1+K2]` (`a / b / k.d.`) | `[Sadece K2]` (`a / b / k.d.`) |
|---|---|---|
| Tam model | `0.79 / 0.05 / 0.17` | `0.79 / 0.05 / 0.17` |
| 5.0 kapalı | `0.21 / 0.00 / 0.79` | **`0.21 / 0.00 / 0.79`** |
| 5.4 kapalı | `0.55 / 0.05 / 0.40` | `0.57 / 0.05 / 0.38` |
| **5.0 + 5.4 kapalı** | **`0.00 / 0.00 / 1.00`** | **`0.00 / 0.00 / 1.00`** |
| 5.6 kapalı | `0.67 / 0.12 / 0.21` | `0.69 / 0.12 / 0.19` |
| 4.3 kapalı | `0.60 / 0.07 / 0.33` | `0.69 / 0.07 / 0.24` |
| 5.6 + 4.3 kapalı | `0.45 / 0.14 / 0.40` | `0.52 / 0.12 / 0.36` |

- `5.0 + 5.4` sadece K2 aşamasında kapatıldığında bile kopyalama %100 çöküyor (`0.00 / 0.00 / 1.00`).

![F](sonuclar/F_induction_head_testi.png)

---

## G. Genelleme (generalization) — `g_genelleme.py`

42 çelişkili çift, kübik gruplar (resmi boşluksuz prompt ile):

| bileşik | tam = max | tam = b | ond = a | saf a | saf b | **hibrit** | diğer |
|---|---|---|---|---|---|---|---|
| BaTiO3 Pm-3m | 0.76 | 0.55 | 0.79 | 0.43 | 0.05 | **0.36** | 0.17 |
| SrTiO3 Pm-3m | 0.74 | 0.50 | 0.69 | 0.43 | 0.07 | **0.26** | 0.24 |
| CsCl Pm-3m | 0.60 | 0.57 | 0.64 | 0.40 | 0.19 | 0.24 | 0.17 |
| NaCl Fm-3m | 0.57 | 0.74 | 0.74 | 0.26 | 0.05 | **0.48** | 0.21 |
| MgO Fm-3m | 0.50 | 0.69 | 0.38 | 0.24 | 0.10 | 0.14 | 0.52 |
| Si Fd-3m | 0.50 | 0.52 | 0.81 | 0.45 | 0.12 | **0.38** | 0.05 |
| Cu Fm-3m | 0.45 | 0.40 | 0.52 | 0.48 | 0.17 | 0.07 | 0.29 |

![G](sonuclar/G_genelleme.png)

---

## H. Kaynak Ayrıştırmalı Nedensel Atıf (Source-Decomposed Causal Attribution, SDCA) — `h_kaynak_ayristirmali_atif.py`

Yapılandırılmış CIF formatında bir attention head'in `c_proj` öncesi çıktısı, 6 anlamsal kaynak alanı ($g \in \{\text{formula}, \text{props}, \text{sg}, \text{cell\_a}, \text{cell\_b}, \text{cell\_c}\}$) boyunca doğrusal olarak ayrışır:
$$z_{\ell, h}^{(g)}[-1] = (\alpha_{\ell, h}[-1, :] \odot \mathbf{1}_g) V_{\ell, h}$$
`c_proj` katmanında bias olmadığı için $z_{\ell, h}^{(g)}[-1]$ vektörünü çıkarmak, yalnızca $g$ alanından $(\ell, h)$ üzerinden akan bilginin **tüm doğrusal olmayan (nonlinear) alt akış etkilerini** kapsayan tam cerrahi müdahaledir.

- **Doğruluk (Additivity) kontrolü:** $\max \|\sum_g z_g - z_{\text{full}}\|_\infty = 5.96 \times 10^{-7}$ (K1) ve $9.54 \times 10^{-7}$ (K2).
- **Örnek:** BaTiO₃ `Pm-3m_sg`, `a=3.1357`, `b=6.2468` → `c=6.1357`. ($\Delta = \text{temel} - \text{ablasyon}$.)

| Karar noktası | Öne çıkan (Head ← Alan) nedensel etkileri ($\Delta$) |
|---|---|
| **K1** (`'6'` vs `'3'`, temel = +9.686) | `2.3 ← cell_a`: **-5.393**, `5.6 ← cell_b`: **+2.478**, `5.0 ← cell_b`: **+1.989**, `2.3 ← cell_b`: **+1.760**, `5.7 ← cell_b`: **+1.439**, `7.7 ← sg`: **+1.324** |
| **K2** (`'1'` vs `'2'`, temel = +2.144) | `5.0 ← cell_b`: **-7.106**, `5.6 ← cell_a`: **+4.096**, `5.7 ← cell_b`: **-3.887**, `5.1 ← cell_a`: **+3.585**, `5.7 ← cell_a`: **+3.371**, `5.1 ← cell_b`: **-3.354**, `5.4 ← cell_b`: **-3.202** |

**Ana keşif — Standart sıfırlama ablasyonunun (zero-ablation) kör noktası olan "Halat Çekme Başlıkları" (Tug-of-War Heads):**
- K2'de tam head ablasyonu `Head 5.7` için yalnızca `-0.549`, `Head 5.1` için yalnızca `+0.328` veriyordu.
- Oysa SDCA gösterdi ki **aynı head içinde `cell_a` ve `cell_b` birbirine yakın büyüklükte ve zıt işaretli itki uygulayarak birbirini sönümlüyor (cancellation)**:
  - `Head 5.7`: $\Delta(\text{cell\_a}) = +3.371$, $\Delta(\text{cell\_b}) = -3.887$.
  - `Head 5.1`: $\Delta(\text{cell\_a}) = +3.585$, $\Delta(\text{cell\_b}) = -3.354$.
  - `Head 2.3` (K1): $\Delta(\text{cell\_a}) = -5.393$, $\Delta(\text{cell\_b}) = +1.760$.

![H](sonuclar/H_kaynak_ayristirmali_atif.png)

---

## I. MLP7 Nöron Anatomisi ve Geç Devralma (Neuron Anatomy & Late Override) — `i_mlp7_noron_ve_gec_devralma.py`

41 geçerli çelişkili BaTiO₃ `Pm-3m_sg` çiftinde K2 konumunda Blok-7 analizi ve 2048 MLP7 nöronunun tam DLA ayrıştırması (hata: `4.89e-06`).

**1. Koşullu Blok-7 Ayrıştırması (Conditional Block-7 Decomposition):**

| Grup | Aşama | Ort. `logit('1') − logit('2')` | `P('1')` | `P('2')` |
|---|---|---|---|---|
| `c_int == A` (n=18) | `pre_L7` → `post_Attn7` → `post_MLP7` | `-0.44` → `-0.51` → **`+8.07`** | `0.224` → `0.191` → **`0.990`** | `0.373` → `0.327` → `0.010` |
| `c_int == B` (n=23, hibrit) | `pre_L7` → `post_Attn7` → `post_MLP7` | **`-2.19`** → **`-2.13`** → **`+2.29`** | `0.075` → `0.064` → **`0.701`** | **`0.488`** → `0.395` → `0.299` |

**2. Nöron Kimliği — "Rakam Yazıcılar" (Digit-Writer Neurons):**
- En güçlü `'1'`-itici nöron `n1296` (ort. DLA = `+1.974`, `Ctrl1(.1357)` = `5.139`, `Ctrl2(.2468)` = `1.663`, `'1': +0.90`).
- En güçlü `'2'`-itici nöron `n530` (ort. DLA = `-2.683`, `Ctrl1` = `-0.089`, `Ctrl2` = `5.338`, `'2': +1.19`).

**3. Seyreklik (Sparsity) — Top-k Nöron Zero-Ablation (n=23 hibrit çift):**

| Sıfırlanan `k` | Top-k (+) Ort. $\Delta$Logit | `'2'`ye Dönen Hibrit (%) | Top-k (-) Ort. $\Delta$Logit | `'2'`ye Dönen (%) |
|---|---|---|---|---|
| `0` (Baseline) | `+2.288` | `30.4%` | `+2.288` | `30.4%` |
| `1` (`n1296`) | `+0.347` | `39.1%` | `+4.917` | `17.4%` |
| `3` | `-1.448` | `65.2%` | `+7.395` | `0.0%` |
| `5` | `-3.125` | `78.3%` | `+9.521` | `0.0%` |
| **`10` (%0.5 MLP7)** | **`-6.723`** | **`95.7%`** | `+12.477` | `0.0%` |
| `20` (%1.0 MLP7) | `-11.821` | **`100.0%`** | `+14.914` | `0.0%` |

![I](sonuclar/I_mlp7_noron_analizi.png)

---

## J. Simetri Anahtarı Devresi ve Gizil Faz Geçişi (Symmetry-Gating Circuit & Latent Phase Transition) — `j_simetri_anahtari_devresi.py`

Sıfır uzunluk uyumsuzluğu (zero length mismatch) olan çift: BaTiO₃ `a=b=8.8800`, yalnızca token 89 (`sg_pos`) değişiyor (`T=111`):
- **Temiz (`Pm-3m_sg`):** `c = 8.8800` (`P('8') = 1.0000`, `logit('8') − logit('4') = +14.538`) — **kopyalama modu**.
- **Bozulmuş (`P4mm_sg`):** `c = 44.4000` (`P('4') = 0.7616`, `logit('8') − logit('4') = -5.721`) — **prior/OOD modu**.

**1. Pozisyon × Katman Residual Patching ve Bileşen Patching:**
- `emb` aşamasında sinyalin **%100.0'ı** `89:Pm-3m_sg` token'ında; **daha Katman 0 çıkışında (`L0out`) sinyalin %98.7'si doğrudan son pozisyona (`110: ' '`) taşınıyor** ve L1–L7 boyunca hep `pos 110` üzerinde kalıyor (`%98.7 → %120.7 → %100.0`).
- Tekil head etkileri dağılmış (`6.4: +9.4%`, `7.7: +9.1%`, `0.4: +8.5%`, `7.3: -8.2%`), buna karşın **`MLP0` tek başına son pozisyonda `%61.3` (tüm pozisyonlarda `%81.0`)** ve **`MLP7` `%65.9`** kurtarma sağlıyor.

**2. Gizil Faz Geçişi (Latent Phase Transition — Embedding Interpolation):**
- **`Pm-3m → P4mm`:** $\lambda \le 0.40$ boyunca `c = 8.8800` kilitli kalıyor; **$\lambda_c \approx 0.500$'de $\max |dP('8')/d\lambda| = 16.21$ dikliğinde** $\lambda = 0.5$'te `4.6190`'a, $\lambda = 0.6$'da `4.5001`'e, $\lambda \ge 0.7$'de `44.4000`'a kırılıyor.
- **`Pm-3m → Amm2`:** $\lambda \le 0.4$ `8.8800`, $\lambda = 0.5$ `3.6622`, $\lambda \ge 0.6$ `3.6402` ($\max |dP('8')/d\lambda| = 13.43$).

![J](sonuclar/J_simetri_anahtari_ve_faz_gecisi.png)

---

## K. Düzeltilmiş Lineer Probing ve Nedensel Fiziksel Yönlendirme (Corrected Linear Probing & Causal Physical Steering) — `k_duzeltilmis_probing_ve_yonlendirme.py`

**1. `Kemal's code` Lineer Sonda Hatasının Çözümü (16 Kaya Tuzu, `Fm-3m_sg`):**

| Katman | Eski Adam MAE (12/4) | Düzeltilmiş `RidgeCV` MAE (12/4) | `RidgeCV` LOOCV MAE (16 kristal) |
|---|---|---|---|
| L0 | `2.215 Å` | `0.198 Å` | `0.152 Å` |
| L1 | `2.217 Å` | `0.128 Å` | `0.083 Å` |
| L2 | `2.302 Å` | `0.052 Å` | `0.097 Å` |
| L3 | `2.265 Å` | `0.064 Å` | `0.083 Å` |
| **L4** | `2.328 Å` | **`0.045 Å`** | **`0.086 Å`** |
| L5 | `2.304 Å` | `0.084 Å` | `0.084 Å` |
| L6 | `2.331 Å` | `0.077 Å` | `0.096 Å` |
| L7 | `2.353 Å` | `0.129 Å` | `0.136 Å` |

**2. 45 Kübik Perovskit (`ABO3`, `Pm-3m_sg`, resmi elektronegatiflik sırası + boşluksuz prompt) 5-Katlı CV `RidgeCV`:**
- `a_pred` (`[3.403, 4.183]` Å): L0 `R² = 0.890` (`MAE = 0.0447 Å`) → L5 **`R² = 0.979`** → L7 **`R² = 0.981` (`MAE = 0.0199 Å`)**.
- Ortalama katyon atomik yarıçapı `(r_A + r_B)/2`: L0 `R² = 0.984` (`MAE = 0.0081 Å`), L6 `R² = 0.971`.

**3. BaTiO₃ Üzerinde Nedensel Lineer Yönlendirme (Causal Linear Steering):**
BaTiO₃ dışarıda bırakılarak 44 perovskitten L4 çıkışında öğrenilen birim yön $\hat{w}$ ile BaTiO₃ itildiğinde ($\sigma = 1.70$, baseline `3.9904 Å`):
- **21/21 geçerli CIF sayısı**, pürüzsüz ve monotonik kayma (**Spearman $\rho = +0.996$**; L5'te $\rho = +0.995$):
  - $\alpha = -5\sigma \to \mathbf{3.9066}$ Å, $-2\sigma \to \mathbf{3.9632}$ Å, $0 \to \mathbf{3.9904}$ Å, $+2\sigma \to \mathbf{4.0254}$ Å, $+5\sigma \to \mathbf{4.0692}$ Å.
- **Rastgele dik yön (kontrol):** dar bant (`3.9688 – 3.9984 Å`).

![K](sonuclar/K_probing_ve_yonlendirme.png)

---

## L. Geçerli Çiftler Üzerinde SDCA-Path (Source-Decomposed Causal Attribution to Downstream Neurons) — `l_sdca_path_42cift.py`

BaTiO₃ `Pm-3m_sg` için 41 geçerli çelişkili çift (`A=6, B=8` hariç çünkü `'11.2357'` üretiyor; 23 hibrit `c_int==B`, 18 `c_int==A`) üzerinde [sdca_motor.py](file:///Users/kemal/Desktop/bitirme_projesi/CrystaLLM/antigravity_deneyler/sdca_motor.py) ile toplu SDCA + MLP7 nöron yolu atfı (`additivity max hata`: K1 = `1.19e-06`, K2 = `9.54e-07`).

**1. Sönümleme İndeksi (Cancellation Index, CI) (K2, hibrit n=23 & tüm n=41):**
- `|Δ_ZA|` ile `S_total` korelasyonu `r = 0.620`; **en aktif Top-8 başlığın 4'ü (`5.1`, `5.7`, `5.4`, `2.7`) `CI > 0.70`**:

| Head | `S_total` | `|Δ_ZA|` | `CI` | `Δ(cell_a)` | `Δ(cell_b)` | `ToW` | `Attn_a` | `Attn_b` | `Head DLA` |
|---|---|---|---|---|---|---|---|---|---|
| `5.0` | `6.63` | `3.81` | `0.43` | `+1.35` | **`-5.24`** | `1.35` | `0.22` | `0.74` | `-0.28` |
| **`5.1`** | **`6.46`** | `0.85` | **`0.87`** | **`+3.59`** | **`-2.86`** | **`2.86`** | `0.51` | `0.47` | `-0.14` |
| **`5.7`** | **`5.90`** | **`0.41`** | **`0.93`** | **`+2.79`** | **`-3.10`** | **`2.79`** | `0.43` | `0.54` | `+0.15` |
| `5.6` | `4.42` | `3.13` | `0.29` | **`+3.73`** | `-0.67` | `0.67` | `0.71` | `0.24` | `+0.14` |
| **`5.4`** | `3.71` | `0.91` | **`0.75`** | `+1.43` | `-2.26` | `1.43` | `0.26` | `0.68` | `-0.37` |
| `4.3` | `2.55` | `1.67` | `0.34` | `+2.10` | `-0.44` | `0.44` | `0.67` | `0.21` | `-0.17` |

**2. Kesin Nedensel Doğrulama — `{5.1, 5.7}` Asimetrik Kaynak-Alan Müdahalesi (n=23 Hibrit Çift):**

| Koşul | Ort. `logit('1') − logit('2')` | `P('1')` | `P('2')` | `'2'`ye Dönen Hibrit (%) |
|---|---|---|---|---|
| 1) Baseline (müdahale yok) | `+2.288` | `0.701` | `0.299` | `30.4%` |
| 2) `{5.1, 5.7}` Tam Zero-Ablation | `+2.044` | `0.660` | `0.340` | `30.4%` |
| **3) `{5.1, 5.7}` YALNIZCA `cell_a` çıkar** | **`-4.243`** | `0.184` | **`0.816`** | **`87.0%`** |
| **4) `{5.1, 5.7}` YALNIZCA `cell_b` çıkar** | **`+8.586`** | **`0.947`** | `0.053` | **`4.3%`** |

Standart zero-ablation `'2'`ye dönme oranını hiç değiştirmezken (`%30.4 → %30.4`), seçici kaynak müdahalesi tek başına **`12.83` logit'lik iki yönlü salınım (`-4.243` ↔ `+8.586`)** üretiyor.

![L1](sonuclar/L1_sdca_42cift_ve_iptal.png)

**3. Uçtan Uca SDCA → MLP7 Nöron Yolu Atfı (SDCA-Path):**
- Tüm baskın `(head ← alan)` etkilerinin **`%76.4` ile `%86.1` arası MLP7 üzerinden** akıyor (`5.0←cell_b`: `%80.7`, `5.6←cell_a`: `%82.8`, `5.1←cell_a`: `%81.7`, `5.7←cell_b`: `%84.4`). Nöron seviyesinde `5.0←cell_b` (`-1.12`) ve `5.1←cell_b` (`-0.71`) `n530`'u `'2'`ye iterken, `5.6←cell_a` (`+0.64`) ve `5.1←cell_a` (`+0.50`) bastırıyor.

![L2](sonuclar/L2_sdca_mlp7_devre_haritasi.png)

---

## M. Bileşikler Arası SDCA Genellemesi ve Simetri-Anahtarı SDCA — `m_sdca_genelleme.py`

**1. 3 Farklı Kristal Ailesinde Devre Evrenselliği (Circuit Universality):**
BaTiO₃ (`Pm-3m_sg`, `41/42` geçerli, 23 hibrit), NaCl (`Fm-3m_sg`, `42/42`, 31 hibrit) ve Si (`Fd-3m_sg`, `42/42`, 22 hibrit) üzerinde K2 SDCA taraması:

| Bileşik çifti | `(64 × 2)` `[cell_a, cell_b]` Pearson `r` (tüm) | Spearman `ρ` (tüm) | Pearson `r` (hibrit) |
|---|---|---|---|
| BaTiO₃ vs NaCl | **`0.866`** | `0.823` | `0.854` |
| BaTiO₃ vs Si | **`0.922`** | `0.802` | `0.913` |
| NaCl vs Si | **`0.909`** | `0.769` | `0.913` |

`{5.1, 5.7}` asimetrik müdahalesi üç bileşiğin tamamında aynı biçimde geçerli (`Base → Tam ZA → -cell_a → -cell_b`):
- **BaTiO₃:** `+2.29 ('2':30%) → +2.04 ('2':30%) → -4.24 ('2':87%) / +8.59 ('2':4%)`
- **NaCl:** `+2.54 ('2':35%) → +1.65 ('2':39%) → -3.87 ('2':81%) / +8.02 ('2':3%)`
- **Si:** `+2.86 ('2':32%) → +0.45 ('2':59%) → -4.91 ('2':86%) / +8.05 ('2':14%)`

**2. Simetri-Anahtarı SDCA (Deney J, BaTiO₃ `a=b=8.8800`, metrik `logit('8') − logit('4')`):**
- **`Pm-3m_sg` (Kopyalama modu, `c=8.8800`, temel = `+14.538`):** `sg` alanını okuyan 3 belirgin başlık: **`7.7 ← sg` (`+2.90`)**, **`0.4 ← sg` (`+1.35`)** ve **`0.1 ← sg` (`+1.26`)**.
- **`P4mm_sg` (Prior/OOD modu, `c=44.4000`, temel = `-5.721`):** `0.1 ← sg` (`-0.59`) ve `0.4 ← sg` (`-0.19`) kopyalamayı bastırırken, `7.1 ← props` (`-0.74`) ve `7.3 ← props` (`-0.63`) atomik özelliklerden prior çekiyor.

![M](sonuclar/M_sdca_genelleme.png)

---

## N. 25M (`small`) vs 200M (`large`) Karşılaştırması: Davranış, SDCA-Path ve Son-MLP — `n_200m_sdca_path_karsilastirma.py`

200M model (`crystallm_v1_large`: 16 katman, 16 başlık = 256 head, `d_model = 1024`, MLP gizli boyutu `4096`) üzerinde tam doğru KV-önbellekli [sdca_motor_hizli.py](file:///Users/kemal/Desktop/bitirme_projesi/CrystaLLM/antigravity_deneyler/sdca_motor_hizli.py) ile yürütüldü (`additivity = 2.38e-06`, `suffix_err = 3.62e-05`, toplam süre `38.4 s`).

**1. Kendiliğinden BaTiO₃ Üretimi ve 42 Çelişkili Çiftte Davranış Tersine Dönmesi:**
- **Fizik doğruluğu:** 25M `P4mm_sg` `a=3.5223, c=6.0932` üretirken, **200M `a=3.9690, c=4.0696`** üreterek deneysel tetragonal BaTiO₃'e (`3.99 / 4.03 Å`) çok yaklaşıyor (`Pm-3m_sg`: `3.9947 Å`).
- **Hibrit yönünün tersine dönmesi:**
  - **25M:** Tam sayıda `b` sıklıkla kazanır (`tb = 0.548`, 23/41), ondalıkta `a` (`0.786`) → **hibrit (`%35.7`): `b` tam + `a` ondalık**.
  - **200M:** Tam sayıda **`42/42` (%100) `a` kazanır** (`tb = 0.000`), **`%50.0` (21/42) hibrit üretir** — yani her iki çiftin birinde **`b` ondalığı kazanır (`a` tam + `b` ondalık)**!

**2. 200M (256 Head) SDCA-Path ve Gizli Halat Çekme Başlıkları (`CI`):**
- 200M'de `|Δ_ZA|` ile `S_total` korelasyonu `r = 0.707`; **en aktif Top-8 başlığın 5'i (`12.6`, `10.1`, `13.13`, `12.7`, `13.6`) `CI > 0.70`**:

| Head (200M) | `S_total` | `|Δ_ZA|` | `CI` | `Δ(cell_a)` | `Δ(cell_b)` | `ToW` | 25M Homoloğu |
|---|---|---|---|---|---|---|---|
| **`12.6`** | **`8.82`** | **`0.12`** | **`0.99`** | **`+4.37`** | **`-4.44`** | **`4.37`** | `5.1` (tam kör nokta!) |
| **`11.10`** | `8.21` | `8.21` | `0.00` | `-0.20` | **`-8.00`** | `0.00` | `5.0` (saf `cell_b` induction) |
| **`10.1`** | `5.79` | `1.47` | **`0.75`** | `+2.18` | `-3.60` | `2.18` | `5.4` (halat çekme) |
| `12.8` | `5.30` | `2.24` | `0.58` | `+3.79` | `-1.50` | `1.50` | `5.6` (`a`-yanlı) |
| **`13.13`** | `4.80` | `0.84` | **`0.82`** | `+1.90` | `-2.83` | `1.90` | `5.7` (halat çekme) |
| `12.7` | `4.53` | `1.02` | **`0.77`** | `+1.79` | `-2.73` | `1.79` | `5.4` |

- **200M `{12.6, 10.1}` Asimetrik Kaynak-Alan Müdahalesi (`n=42`):**
  - Baseline: `-1.595` (`'2'`: `%50.0`) → Tam Zero-Ablation: `+0.113` (`'2'`: `%40.5`) → **`-cell_a` ONLY: `-8.435` (`'2'`: `%66.7`)** vs **`-cell_b` ONLY: `+6.661` (`'2'`: `%31.0`)** (`15.10` logit'lik iki yönlü salınım!).

**3. Son-Blok (`MLP7` vs `MLP15`) Geç Devralma Yönünün Tersine Dönmesi:**
- **25M (`L7`):** Hibrit çiftlerde `pre_L7 = -2.19` → `post_MLP7 = +2.29` (`MLP7` kararı **`a`'ya** çeviriyor; aracılık payı `%76–86`).
- **200M (`L15`):** `pre_L15 = +13.53` → `post_Attn15 = +11.32` → **`post_MLP15 = -1.60`** (`MLP15` tam tersine **`b`'ye doğru** çekip çiftlerin `%50`'sini hibrit yapıyor; aracılık payı `%52–71`). Top-100 `MLP15` nöronu sıfırlandığında `'2'` oranı `%50 → %98` oluyor.

![N1](sonuclar/N1_25m_vs_200m_sdca_ve_iptal.png)
![N2](sonuclar/N2_200m_sdca_path_ve_mlp15.png)

---

## O. 25M vs 200M: Simetri Faz Geçişi, Lineer Probing ve Nedensel Yönlendirme — `o_200m_faz_ve_yonlendirme.py`

**1. Simetri Anahtarı ve Gizil Faz Geçişi (`BaTiO₃`, `a=b=8.8800`, `Pm-3m_sg ↔ P4mm_sg`):**
- **Simetri kapısı:** 25M'de `MLP0` (`%61.3`) + `MLP7` (`%65.9`) ve `0.1/0.4/7.7 ← sg` iken; 200M'de giriş kapısı ilk katmanlara yayılıyor (`MLP0: %24.4`, `MLP1: %32.8`, `MLP2: %19.1`; çıkış `MLP13: %28.0`, `MLP15: %55.6`) ve `L0`'da `sg` alanını `0.3 (-1.04)`, `0.6 (-0.80)`, `0.15 (-0.72)` başlıkları okuyor.
- **Daha keskin gizil faz geçişi:** Embedding interpolasyonunda (`λ: 0 → 1`) 25M `λ_c = 0.500`'de `max|dP8/dλ| = 16.21` ile kırılırken, **200M `λ_c = 0.575`'te `max|dP8/dλ| = 20.00`** (`Pm-3m → Amm2`: `λ_c = 0.425`, `max|dP8/dλ| = 20.00`) sergiliyor.

**2. 45 Kübik Perovskit Probing ve BaTiO₃ Nedensel Lineer Yönlendirme:**
- **45 Perovskit (5-fold CV `RidgeCV`):** 200M katyon yarıçapını `R² = 0.980`, `a_pred`'i **`R² = 0.971` @ `L14` (`MAE = 0.0250 Å`)** ile okuyor (25M `R² = 0.981` @ `L7`, `MAE = 0.0199 Å`).
- **BaTiO₃ Causal Linear Steering (`α ∈ [-5σ, +5σ]`):**
  - **25M (`L4`):** `[3.9066, 4.0692] Å` (`0.163 Å` genişlik), **`ρ = +0.996`** (`21/21` geçerli CIF).
  - **200M (`L12`, göreceli derinlik `0.80`):** **`[3.7567, 4.1888] Å` (`0.432 Å` genişlik — 2.65× daha geniş aralık!)**, **`Spearman ρ = +0.999`** (`L10`: `[3.7470, 4.1879] Å`, `ρ = +0.997`).

![O](sonuclar/O_25m_vs_200m_faz_ve_yonlendirme.png)

---

## 25M vs 200M Ölçekleme Özeti (Scaling Summary)

| Boyut / Özellik | 25M (`crystallm_v1_small`, 8L×8H) | 200M (`crystallm_v1_large`, 16L×16H) |
|---|---|---|
| BaTiO₃ `Pm-3m` / `P4mm` kendiliğinden | `3.990` / `a=3.522, c=6.093` | `3.995` / **`a=3.969, c=4.070`** (gerçeğe çok yakın) |
| Çelişkili 42 çiftte hibrit oranı ve yönü | `%35.7` (**`b` tam + `a` ondalık**) | **`%50.0`** (**`a` tam + `b` ondalık** — tersine dönmüş!) |
| Kaynak yarışı göreceli derinliği | `L5 / 7` (`%71`) | `L10–L13 / 15` (`%67–%87`, pik `%80`) |
| Top-8 içinde gizli (`CI > 0.70`) head sayısı | `4 / 8` (`5.1`, `5.7`, `5.4`, `2.7`) | **`5 / 8`** (`12.6` CI=0.99, `10.1`, `13.13`, `12.7`, `13.6`) |
| Asimetrik `{ToW}` müdahale salınımı | `{5.1, 5.7}`: **`12.83` logit** (`-4.24 ↔ +8.59`) | `{12.6, 10.1}`: **`15.10` logit** (`-8.44 ↔ +6.66`) |
| Son-MLP geç devralma yönü ve aracılık | `MLP7`: `b → a` (`-2.19 → +2.29`), `%76–86` | `MLP15`: `a → b` (`+13.53 → -1.60`), `%52–71` |
| Gizil faz geçişi dikliği (`max|dP8/dλ|`) | `16.21` (`λ_c = 0.500`) | **`20.00`** (`λ_c = 0.575`, daha keskin) |
| BaTiO₃ Lineer Yönlendirme (Steering) | `L4`: `[3.907, 4.069]` Å (`ρ = +0.996`) | **`L12`: `[3.757, 4.189]` Å (`ρ = +0.999`, 2.65× aralık)** |

---

## Güncellenmiş Çalışma Hipotezi ve SDCA-Path Yöntem Özeti

```
1. Simetri Anahtarı (L0, L7)  : 0.1, 0.4 -> MLP0 (%61.3) ve 7.7 <- sg modu seçer (Pm-3m kopyala vs P4mm props-prior)
2. Fiziksel Temsil (L1-L5)    : Kafes sabiti ve katyon yarıçapı doğrusal yön (w_hat) olarak kodlanır (R² = 0.98+; BaTiO3 yönlendirme 25M ρ=+0.996, 200M ρ=+0.999)
3. Evrensel Kaynak Yarışı (L5): 5.0 (b-baskın induction), 5.6/4.3 (a-bias), 5.1/5.7/5.4 (halat çekme, 3 ailede r ≈ 0.87–0.92)
4. Seyrek Nöron Yazımı (L7)   : Etkilerin %76–86'sı MLP7'den geçer; 10 nöron (%0.5) geç devralmanın %95.7'sini taşır (n1296, n1080 vs n530)
```

> [!TIP]
> **SDCA-Path Yöntem Özeti (Makale / Tez Katkısı İçin):**
> Yapılandırılmış bilimsel dil modellerinde (CIF, SMILES, FASTA, JSON) her attention head'in ön-projeksiyon vektörü anlamsal kaynak alanları boyunca tam doğrusal olarak ayrışır ($z_{\ell,h} = \sum_g z_{\ell,h}^{(g)}$). **SDCA-Path**, $z_{\ell,h}^{(g)}$ bileşenlerini tek tek çıkararak hem çıktı logit farkını ($\Delta_{\text{out}}$) hem de alt akış MLP nöronlarının DLA değişimini ($\Delta_{\text{MLP}}$) ölçer; **Sönümleme İndeksi ($CI$)** ile standart sıfırlama ablasyonunun (zero-ablation) kör olduğu *halat çekme başlıklarını* (`5.1`, `5.7`) yakalar ve **Asimetrik Kaynak-Alan Müdahalesi** ile nedenselliği kesin olarak doğrular.
>
> 📄 **Tam ICML/ICLR/NeurIPS Makale Paketi:** [makale/main.tex](file:///Users/kemal/Desktop/bitirme_projesi/CrystaLLM/antigravity_deneyler/makale/main.tex), [makale/references.bib](file:///Users/kemal/Desktop/bitirme_projesi/CrystaLLM/antigravity_deneyler/makale/references.bib), [makale/README.md](file:///Users/kemal/Desktop/bitirme_projesi/CrystaLLM/antigravity_deneyler/makale/README.md), doğrulama verileri [p_makale_istatistik_ve_kontroller.py](file:///Users/kemal/Desktop/bitirme_projesi/CrystaLLM/antigravity_deneyler/p_makale_istatistik_ve_kontroller.py) ve 5 adet 300-DPI İngilizce figür (`makale/figures/`).

---

## Q. İsim mi, Sayılar mı? (Kimyasal Sembol vs. Atomik Özellik Tablosu) — `q_sembol_mu_ozellik_mi.py`

**Soru:** CrystaLLM `_cell_length_a` tahmin ederken prompt'taki fiziksel sayıları (`_atom_type_electronegativity`, `_atom_type_radius`, `_atom_type_ionic_radius`) gerçekten okuyup hesap mı yapıyor, yoksa element isimlerinden (`Li`, `Na`, `Ba`, `K`...) ezberleyip sayıları görmezden mi geliyor?

- **Bölüm 1 — 2×2 Sahte Kimlik (Counterfactual Chemistry Swap):** 6 kristal çiftinde (3 kaya tuzu + 3 kübik perovskit) isimlerle fiziksel sayıları çaprazlar (`A adı + B sayıları` ve `B adı + A sayıları`) ve **Sayı Ağırlığı Skoru** hesaplar (`0.0 = sadece isimden ezber`, `1.0 = sadece sayılardan hesap`). Ayrıca 2 çiftte `data_...` başlığı, tablo sembolleri ve sayılar ayrı ayrı değiştirilir.
- **Bölüm 2 — Tek Sütun Taraması:** `Na4Cl4` ve `BaTiO3`'te isimler sabitken yalnızca katyonun atomik yarıçapı, iyonik yarıçapı veya elektronegatifliği kademeli olarak değiştirilir.
- **Bölüm 3 — Katman Katman Dikkat Payı:** `_cell_length_a ` konumunda her katmanın ortalama dikkatini formül, element sembolleri, fiziksel sayılar ve uzay grubu arasında bölüştürür.

Çalıştırma (çıktı: `sonuclar/Q_sembol_mu_ozellik_mi.png`):
```bash
cd antigravity_deneyler
../venv/bin/python q_sembol_mu_ozellik_mi.py              # 25M (varsayılan)
../venv/bin/python q_sembol_mu_ozellik_mi.py --boyut large  # 200M
```

---

## R. Kristal Açıları (`90°` vs `120°`) ve Açı Çatışması — `r_aci_kurallari_ve_celiski.py`

**Soru:** Önceki tüm deneyler kenar uzunluklarını (`a, b, c`) inceledi; peki model `_cell_angle_alpha`, `_cell_angle_beta`, `_cell_angle_gamma` açılarını nasıl üretiyor?

- **Bölüm 1 — Doğal Açı Haritası & Yanlış Açı Çatışması:** Farklı kristal sistemlerinde (kübik, tetragonal, ortorombik, hekzagonal, trigonal, monoklinik, triklinik) doğal açıları ölçer; ardından bilerek yanlış `alpha, beta` (örn. `75°`, `120°`, `60°`) vererek modelin uzay grubu kuralına mı uyduğunu yoksa yanlış açıyı mı kopyaladığını test eder.
- **Bölüm 2 — Katman Katman Logit Lens (`90°` vs `120°`):** Yalnızca uzay grubu token'ında farklılaşan `Pm-3m_sg` (`γ = 90°`) vs hekzagonal (`γ = 120°`) çiftinde, `P('9')` ve `P('1')` olasılıklarının katmanlar boyunca nasıl ayrıştığını izler.
- **Bölüm 3 — Basit Katman Patching (Attention vs. MLP):** Hekzagonal (`120°`) koşulunun her katmandaki Attention ve MLP çıktısını tek tek kübik (`90°`) koşuluna yamalayarak `90° → 120°` anahtarını hangi bileşenin taşıdığını ölçer.

Çalıştırma (çıktı: `sonuclar/R_aci_kurallari_ve_celiski.png`):
```bash
cd antigravity_deneyler
../venv/bin/python r_aci_kurallari_ve_celiski.py              # 25M (varsayılan)
../venv/bin/python r_aci_kurallari_ve_celiski.py --boyut large  # 200M
```


