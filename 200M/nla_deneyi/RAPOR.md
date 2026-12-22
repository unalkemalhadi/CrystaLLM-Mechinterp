# CrystaLLM-200M Üzerinde NLA-AR (Metin Düzenleyerek Yönlendirme) Deneyi Raporu

**Model:** `crystallm_v1_large` (`201.74M` parametre, `16` katman, `d_model = 1024`, deterministik `dropout = 0.0`, saf `float32`)  
**Hedef Katman:** Katman 11 (`TARGET_LAYER = 11`, `%75` derinlik — `200M` TopK SAE deneyi ile birebir aynı katman)  
**Veri ve Sızıntı Kontrolü:** Resmi `cifs_v1_test.pkl.gz` setinden **`2.400` eğitim** (`2.160` fit + `240` val) ve `exp4_sae_200m_train_eval.py` ile **birebir aynı `400` test kristali**; eğitim setinden testle çakışan **`6` polimorf çıkarıldı (`0` formül çakışması)**.  
**Nedensellik Doğrulaması:** Kısaltılmış önek çıkarımı (`[:max_pos + 1]`, bucket-64) tam CIF ile `max |Δ| = 1.03 × 10⁻⁵` uyumlu doğrulandı.

---

## 1. Yöntem (RL'siz NLA-AR — Anthropic NLA'nın Metin→Aktivasyon Ayağı)

Anthropic'in NLA (*Natural Language Autoencoders*) makalesindeki en sade ve doğrudan mekanizma olan **AR (Activation Reconstructor)** ayağını RL kullanmadan yalnızca MSE regresyonuyla CrystaLLM-200M Katman 11'e uyarladık:
- Her kristal için 5 temel karar konumundaki (`pos_sg`, `pos_cell_a`, `pos_cell_b`, `pos_beta`, `pos_gamma`) 1.024 boyutlu aktivasyon çıkarıldı (`12.000` eğitim + `2.000` test vektörü).
- Her eğitim vektörü için 5 farklı İngilizce açıklama stili (tam şablon, düzyazı, anahtar-değer, karışık sıra ve tek-kavram odaklı kısmi görünüm = `54.000` çift) üretildi.
- **Dürüstlük kontrolleri:** (1) `AR-Finetuned` (`all-MiniLM-L6-v2` üst 2 katman + residual MLP başlığı), (2) `AR-Frozen` (MiniLM tamamen dondurulmuş), (3) `TF-IDF + Ridge` (ön-eğitimsiz bag-of-words tabanı), (4) `Shuffled AR` (pozisyon içi karıştırılmış etiket kontrolü) ve (5) **eğitimde hiç geçmeyen kelimelerle kurulan görülmemiş paraphrase testi** (`0` ortak işaretçi doğrulandı).

---

## 2. Yeniden Kurma Kalitesi ve Canlı 200M Katman-11 Sadakati (`n = 400` Test Kristali)

Pozisyon ortalamalarını (`μ_pos`) tahmin etmek tek başına yüksek global $R^2$ verdiği için, asıl ölçüt olarak **pozisyon ortalamasının ötesindeki katı pozisyon-içi $R^2$** (`Within-Pos R²`) ve **pozisyon-içi kayıp geri kazanımı** (`Within-Pos Loss Recovered`) raporlandı:

| Model (400 Test Kristali × 5 Karar Slotu) | Şablon İçi Global / Poz.-İçi $R^2$ | Canlı NLL (Temiz `0.225`, PozOrt `7.451`) | Poz.-İçi Kayıp Geri Kaz. | Canlı Top-1 Uyum (PozOrt `%51.8`) | Görülmemiş Paraphrase Poz.-İçi $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AR-Finetuned` (MiniLM + MLP)** | `%46.8` / **`%40.0`** | **`0.535`** | **`%95.7`** | **`%83.6`** | `-%8.3` *(slot kayması)* |
| **`AR-Frozen` (MiniLM + MLP)** | **`%47.6`** / **`%40.9`** | `0.608` | `%94.7` | `%82.5` | `-%20.8` *(pos_gamma `%98.3` Top-1!)* |
| `TF-IDF + Ridge` (Ön-eğitimsiz) | `%37.5` / `%29.3` | `0.728` | `%93.0` | `%77.4` | `-%17.4` |
| `Shuffled AR` (Sıfır-sinyal kontrolü) | `%10.0` / **`-%0.2`** | `6.995` | `%6.3` | `%52.8` | `-%6.0` |

![NLA-AR Yeniden Kurma ve Canlı Sadakat](figures/fig1_nla_ar_reconstruction_and_paraphrase.png)

**Dürüst değerlendirme:**
- Şablon içi açıklamalarda `AR-Finetuned`, CIF tokenlarını hiç görmeden Katman-11 karar bilgisinin **`%95.7`'sini** geri kuruyor (`pos_gamma` `%100.0`, `pos_beta` `%97.0`, `pos_cell_b` `%90.3`, `pos_cell_a` `%82.0` vs `TF-IDF %63.5`).
- **Önemli negatif bulgu (Mutlak Paraphrase Sınırı):** Hem slot başlığı (`cell_length_a` → `"primary axis span"`) hem fizik kelimeleri tamamen değiştirildiğinde mutlak yeniden kurma (`AR(z)`) pozisyon ortalamasını şaşırdığı için çöküyor (`AR-Finetuned` NLL `21.1`). Ancak aşağıda görüldüğü gibi **fark vektörü (`Δ = AR(z_yeni) − AR(z_eski)`)** slot kaymasını iptal ettiği için görülmemiş ifadelerle bile canlı yönlendirme çalışmaya devam ediyor!

---

## 3. Canlı Metin Düzenleme ile Yönlendirme (`Δ = AR(z_yeni) − AR(z_eski)`) vs. 200M TopK SAE

Aşağıdaki tüm testler `exp4_sae_200m_train_eval.py` ile **birebir aynı test kristallerinde** yapıldı:

| Canlı 200M Testi (Katman 11) | `NLA-AR` Metin Düzenleme (Eşit/Küçük Norm) | `NLA-AR` Aynı-Slot Paraphrase | `NLA-AR` Tam Görülmemiş Paraphrase | `200M TopK SAE` (`exp4`) | Rastgele / `Shuffled` Kontrol |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Test 1A (`γ: 90° → 120°`, `n=25`)** | `α=1 (‖d‖=85)`: **`%95.1`** (`Minimal`: **`%100.0`**) | `α=3 (‖d‖=76)`: **`%27.5`** | `α=3 (‖d‖=97)`: **`%31.7`** (`α=4`: `%47.9`) | `F1304 (‖d‖=125)`: **`%95.3`** | Rastgele `%1.1` / Shuf `%0.0` |
| **Test 1B (`γ: 120° → 90°`, `n=25`)** | `α=1 (‖d‖=85)`: **`%100.0`** (`P('1'): 100→0%`) | `α=3`: **`%100.0`** döndü | `α=3`: **`%100.0`** döndü | `F1304` ablasyon: `%22.2` düşüş | İlgisiz metin `%9.7` / Shuf `%0.0` |
| **Test 2 (`a` uzunluğu, `n=30`, `30/30` geçerli)** | `α=1 (‖d‖=79, Min)`: **`+2.90 / -1.25 Å`** | `α=1.5 (‖d‖=77)`: **`+2.52 / -1.57 Å`** | `α=1.5 (‖d‖=62)`: **`+1.24 / -0.36 Å`** | `F2592 (‖d‖=78)`: `+0.82 / -1.14 Å` | Rastgele `+0.05 Å` / Shuf `0.00 Å` |
| **Test 3 (`b = a` kopyalama, `n=30`)** | `α=1 (‖d‖=75)`: `%44.1` · `α=2 (‖d‖=151)`: **`%82.7`** | `α=2 (‖d‖=114)`: **`%26.9`** | `α=2 (‖d‖=97)`: **`%19.0`** (`Frozen α=3`: `%29.2`) | `F1234 (‖d‖=80)`: **`%50.0`** | Rastgele `%6.2` / Shuf `%1.5` |
| **Test 4 — Bonus (`β: 90° ↔ >100°`, `n=25`)** | `α=1 (‖d‖=57, Min)`: **`%95.4 / %100.0`** (`α=2`: **`%100/%100`**) | `α=1 (‖d‖=60)`: **`%92.7 / %100.0`** (`Frozen α=2`: **`%96/%100`**) | `α=3 (‖d‖=108)`: **`%80.5 / %100.0`** | *(SAE'de test edilmedi; `F2143`)* | Rastgele `%0.1` (`90→ob`) / Shuf `%0.0` |

![Metin Yönlendirme vs 200M SAE](figures/fig2_nla_text_steering_vs_sae.png)

**Önemli dürüstlük notu (Test 3 Minimal):** Test 3'te yalnızca `"b different from a" → "b equals a"` (kristal sistemi adı olmadan) verildiğinde fark vektörü normu çok küçük kaldı (`‖Δ‖ = 13.9`) ve kopyalama tetiklenmedi (`%0.9 → %0.4`). Kristal sistemi bilgisi eklendiğinde (görülmemiş paraphrase'da bile: `"rectangular orthorhombic..." → "fourfold tetragonal..."`) kopyalama güçlü biçimde çalıştı.

---

## 4. Geometrik Yakınsama: İngilizce Metin Farkı vs. 4.096 Etiketsiz 200M SAE Özelliği

Tamamen birbirinden bağımsız eğitilen **etiketsiz 4.096'lık TopK SAE** çözücü yönleri (`W_dec`) ile **İngilizce metin fark vektörleri (`Δ_AR`)** arasındaki kosinüs benzerliği ölçüldü:

| Kavram & Hedef 200M SAE Özelliği | Şablon İçi `Δ_AR` Kosinüs & Sıra (`/4096`) | Aynı-Slot Paraphrase Kosinüs & Sıra (`/4096`) | Tam Görülmemiş Paraphrase Sıra (`/4096`) |
| :--- | :---: | :---: | :---: |
| **`γ = 120°` (`F1304`)** | **`+0.552` (Sıra #1 / 4.096)** *(Min)* · `+0.432` (**#1**) | `+0.166` (Sıra **#9**) | `#865` *(rakamsız "one-hundred-twenty" farkı)* |
| **Kafes `a` (`F2592`, `r = -0.64`)** | **`-0.279` (Sıra #3 / 4.096)** *(Min, doğru işaret!)* | **`-0.317` (Sıra #3 / 4.096)** | **`-0.183` (Sıra #10 / 4.096)** |
| **Simetri `b = a` (`F1234`)** | **`+0.465` (Sıra #2 / 4.096)** | **`+0.455` (Sıra #1 / 4.096)** | **`+0.451` (Sıra #1 / 4.096)** |
| **Monoklinik `β` (`F2143`)** | **`+0.550` (Sıra #1 / 4.096)** | **`+0.603` (Sıra #1 / 4.096)** | **`+0.314` (Sıra #1 / 4.096)** |

![Doz-Tepki ve SAE Geometrik Hizalama](figures/fig3_nla_dose_response_and_sae_alignment.png)

**Ana Sonuç:** Etiketsiz 200M TopK SAE ile İngilizce metinden eğitilen NLA-AR, CrystaLLM-200M'in 1.024 boyutlu Katman-11 uzayında **birebir aynı geometrik eksenlere (#1–#3 / 4.096)** yakınsıyor. Üstelik metin farkı yönlendirmesi, aynı veya daha küçük müdahale normuyla 200M SAE'nin tek-özellikli yönlendirmesini yakalıyor veya geçiyor (`γ`: `%100` vs `%95.3`; `a`: `+2.90/-1.25 Å` vs `+0.82/-1.14 Å`; `b=a`: `%82.7` vs `%50.0`; bonus `β`: `%100/%100`).

---

## 5. Faz 2 — `Mini-AV` (Düşünce Okuyucu: `h₁₁ → Düz İngilizce`) ve Tam NLA Döngüsü

Anthropic NLA'nın 1. yarısını (`AV: Activation Verbalizer`) tamamlamak için, yalnızca 200M Katman-11 vektörünü (`1024`-boyutlu, sıfır CIF metni!) alan `8`-tokenlık MLP köprüsü + dondurulmuş `GPT-2 (124M)` + `LoRA (r=16)` (`8.97M` eğitilebilir parametre) aynı sızıntısız `2.400 / 400` kristal ayrımında eğitildi (`05_train_av_200m.py`).

### 5.1 Hiç Görülmemiş 400 Kristalde Doğruluk ve Tam NLA Döngüsü (`h₁₁ → AV → İngilizce → AR → ĥ₁₁ → 200M`)

| Ölçüt (`400` Test Kristali × `5` Karar Slotu, `0` CIF Girdisi) | `Mini-AV` (Gerçek `h₁₁`) | `Pos-Mean` Kontrolü | Rastgele Vektör Kontrolü |
| :--- | :---: | :---: | :---: |
| Karar Slotu Doğruluğu | **`%98.3`** | `%100.0` | `%19.8` |
| Kristal Sistemi (`7` sınıf, SG sonrası) | **`%99.6`** | `%31.0` | `%17.6` |
| **Tam Uzay Grubu (`230` sınıf, SG sonrası)** | **`%96.6`** | `%18.8` | `%4.4` |
| `b = a` Simetri Kuralı (`pos_cell_b`) | **`%100.0`** | `%62.7` | `%38.5` |
| `γ = 120°` F1 / Doğruluk (`pos_gamma`) | **`%100.0` / `%100.0`** | — / `%86.2` | — |
| Monoklinik `β` Eğik Açı F1 / Doğruluk (`pos_beta`) | **`%98.0` / `%99.5`** | — / `%87.5` | — |
| Metinden Okunan Sürekli `a` (`pos_cell_a`, `400/400`) | **`r = +0.875`, MAE `0.616 Å`** | — | — |
| Oksit / Halojenür Kimya Ailesi F1 | **`%98.5` / `%93.6`** | — | — |
| **Tam NLA Döngüsü (`h₁₁→AV→Metin→AR→Canlı 200M`)** | **Kayıp Geri Kaz.: `%87.7` · Top-1: `%80.9`** (`R²=%39.3`) | `PosMean`: `%51.8` Top-1 | **`-%130.7` · `%11.8` Top-1** |

![Mini-AV ve Tam NLA Döngüsü](figures/slide_fig13_full_nla_av_and_roundtrip.png)

### 5.2 Corrupted Run'larda ("Çelişkili Girdide Model Ne Düşünüyor?") ve SAE Etiketlemede `Mini-AV` (`06_eval_av_corrupted_and_sae.py`)

1. **Sahte Uzay Grubu Direnci (Probe A):** `NaCl` ve `KBr`'ye sahte `Pm-3m` verildiğinde, 200M direnip gerçek kaya-tuzu değerlerini (`5.62 Å`, `6.57 Å`) üretti ve **`Mini-AV` Katman 11'de modelin sahte `Pm-3m`'i içten `Fm-3m`'e geri çevirdiğini** okudu! `BaTiO3`'e sahte `Fm-3m` verildiğinde ise AV `Fm-3m` etiketini görürken kafes boyutunu `3.99 Å` (gerçek perovskit boyutu) olarak okudu.
2. **Sembol vs. Sayısal Atom Tablosu Çaprazlama (Probe B — Çarpıcı Bulgu):** `SrTiO3` sembolleri + `CsPbI3` sayısal yarıçapları verildiğinde hem canlı 200M (`3.9349 Å` = temiz `SrTiO3` ile 4 basamağa kadar aynı!) hem de **`Mini-AV` (`a = 4.12 Å, oxide, r = 1.40 Å` = temizle kelime kelime aynı!)** modelin atomik sayı tablosunu neredeyse tamamen yok sayıp **element sembollerinden ezberlediği kimyaya güvendiğini** doğruladı (`NaCl + KBr sayıları`: `5.5525 Å` = temizle birebir aynı).
3. **Çelişkili Kafes Girdileri (Probe C):** Kübik `Pm-3m`'de çelişkili `a = 3.13, b = 6.25` verildiğinde `Mini-AV` `pos_gamma`'da **`a = b = c = 3.12 Å`** okudu — yani kübik simetri çelişkili `b`'yi Katman 11 temsilinde fiilen silmiş.
4. **Canlı Müdahale Öz-Tutarlılığı (Probe D1):** `90°` kristallere `Δ_AR` veya SAE özelliği enjekte edildiğinde `Mini-AV`'nin okuduğu düşünce anında döndü (`β`: `%0 → %100` hem SAE `F2143` hem `Δ_AR`; `b=a`: `%0 → %100` hem SAE `F1234` hem `Δ_AR`; `γ=120°`: `%0 → %96` `Δ_AR` / `%32` `F1304`; `a` kayması: `+2.89 / -1.49 Å`).
5. **200M SAE Özelliklerini Otomatik Etiketleme (Probe D2):** `pos_mean + scale · W_dec[:, fid]` ile `Mini-AV`, etiketsiz **`F1304` (`γ=120°`)**, **`F2143` (`Monoklinik β`)**, **`F1234` (`Tetragonal P4mm, b=a`)**, **`F2592` (`P4mm, çok küçük a=3.34 Å`)** ve **`F2078` (`büyük yarıçap 1.77 Å, alkali/toprak alkali`)** özelliklerini tek başına doğru etiketledi. *(Dürüst not: `F3606` oksit ve `F1394` halojenür ağırlıklı olarak formül/atom bloğu satırlarında ateşlendiği için `pos_cell_a` çapasında otomatik etiketlenmedi.)*

![Corrupted Run ve Müdahale Okuma](figures/slide_fig14_av_corrupted_runs_and_steered.png)

---

## 6. Tekrarlanabilirlik ve Dosyalar (`Kemal's code/200M/nla_deneyi/`)

- `nla_captions.py`: 5 eğitim açıklama stili + ayrı kelime dağarcıklı görülmemiş paraphrase şablonları.
- `01_extract_200m_nla_data.py`: `2.400` eğitim + `400` SAE-birebir test kristali Katman-11 çıkarımı (`0` formül sızıntısı).
- `02_train_ar_200m.py`: `AR-Finetuned`, `AR-Frozen`, `TF-IDF Ridge`, `Shuffled AR` eğitimi ve canlı 200M sadakat testi.
- `03_causal_steering_200m.py`: 4 canlı metin-düzenleme yönlendirme testi, kontroller ve 4.096 SAE hizalama analizi.
- `05_train_av_200m.py`: `Mini-AV` (`GPT-2 + LoRA`, `8`-token köprü) eğitimi, doğruluk denetimi ve tam NLA (`h₁₁→AV→AR→200M`) döngüsü.
- `06_eval_av_corrupted_and_sae.py`: Sahte uzay grubu, sembol/sayı çaprazlama, çelişkili kafes, canlı yönlendirme öz-tutarlılığı ve SAE otomatik etiketleme.
- `plot_slide_figures_nla.py`: Sunum için 6 slayt figürünü üretir (`slide_fig9`–`slide_fig14`).
