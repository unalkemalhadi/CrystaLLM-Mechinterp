# CrystaLLM Üzerinde Basit Sparse Autoencoder (SAE) Deneyi Raporu

**Model:** `crystallm_v1_small` (8 katman, `d_model = 512`, 25.36M parametre, deterministik `dropout = 0.0`, saf `float32`)  
**Veri:** Resmi `cifs_v1_test.pkl.gz` setinden **3.000 gerçek kristal** (2.400 eğitim + 600 test, toplam **1.007.179 token**)  
**Çalışma Klasörü:** `sae_deneyi/`

---

## 1. Deneyin Genel Prosedürü (Adım Adım, Sade Anlatım)

Bir Transformer modelinin içindeki bir katman (bizde **512 boyutlu** bir sayı vektörü), aynı anda binlerce farklı kristalografik ve kimyasal kavramı üst üste bindirerek (**süperpozisyon / superposition**) kodlar. Bu yüzden 512 nörondan tek birine bakarak "bu nöron kübik kristali tutuyor" demek genelde mümkün değildir.

**Sparse Autoencoder (SAE)** bu karmaşayı çözmek için kullanılan en sade araçtır. Fikir tek cümledir:
> *512 boyutlu sıkışık bir katman vektörünü, daha geniş bir "kavram sözlüğüne" (örneğin 2.048 kavrama) aç; ama her token için bu 2.048 kavramdan **yalnızca çok azının (örneğin 16 tanesinin)** yanmasına izin ver, sonra bu 16 kavramdan orijinal 512 boyutlu vektörü geri kur.*

Model yalnızca 16 kavramla orijinal vektörü hatasız geri kurmak zorunda kaldığı için, bu 2.048 sözlük elemanı kendiliğinden **temiz, tek anlamlı (monosemantik) kavramlara** ayrışır.

Deneyin genel prosedürü **5 basit adımdan** oluşur:

1. **Aktivasyon Toplama:** Çok sayıda gerçek kristal (CIF) dondurulmuş CrystaLLM modelinden geçirilir ve seçilen bir ara katmandaki 512 boyutlu vektörler kaydedilir. Kristaller **eğitim** ve **test** olarak ikiye ayrılır (aynı kristal iki tarafta birden bulunmaz).
2. **TopK SAE Eğitimi:** En sade modern SAE mimarisi olan **TopK SAE** kullanılır.
   - **Kodlayıcı (Encoder):** $f = \text{TopK}\big(\text{ReLU}(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}}),\ k=16\big)$  
     *(2.048 özellikten yalnızca en büyük 16'sı aktif kalır, kalan 2.032 sıfırlanır.)*
   - **Çözücü (Decoder):** $\hat{x} = W_{\text{dec}} f + b_{\text{dec}}$  
     *(Yalnızca o 16 aktif kavramın yön vektörleri toplanarak orijinal vektör geri kurulur.)*
   - **Kayıp (Loss):** Orijinal $x$ ile geri kurulan $\hat{x}$ arasındaki basit kare hata ($\|x - \hat{x}\|_2^2$).
3. **Sadakat Kontrolü (Modelin Beynini Bozuyor mu?):** Eğitilen SAE, canlı CrystaLLM modelinin içine (ilgili katmanın yerine) takılır. Modelin yeni test kristallerindeki tahmin kaybının yüzde kaçını koruduğu (**CE Loss Recovered %**) ve aynı tokenı seçme oranı (**Top-1 Uyum %**) ölçülür.
4. **Özellik Yorumlama (Ne Öğrendi?):** Hiç etiket vermeden eğitilen 2.048 özelliğin, test setindeki 600 kristal üzerinde **hangi CIF bölümlerinde**, **hangi kristal sistemlerinde / uzay gruplarında**, **hangi kimyasal ailelerde** ve **hangi fiziksel büyüklüklerde** yandığı ölçülür; ayrıca en güçlü yandıkları gerçek CIF satırları okunur.
5. **Basit Nedensel Doğrulama:** Bulunan birkaç temiz özellik canlı modelde tek başına kapatılır (ablasyon) veya yapay olarak açılır (yönlendirme / steering) ve rastgele seçilen özelliklerle kıyaslanır. Böylece bulunan kavramların sadece tesadüfi bir korelasyon değil, gerçekten modelin kararını yöneten mekanizmalar olduğu kontrol edilir.

---

## 2. Biz Ne Yaptık?

Karmaşıklığı en düşük, veri hacmini ise yüksek tutacak şekilde tam olarak şu 4 adımı uyguladık:

1. **Hedef Katman ve Veri (`01_extract_activations.py`):**
   - `crystallm_v1_small` modelini deterministik modda (`dropout = 0.0`, saf `float32`) çalıştırdık.
   - **Katman 5 çıkışını (`transformer.h[5]`, 8 katmanın %75 derinliği)** seçtik. Önceki probing ve logit-lens deneylerimiz, kristal sistemi, kimya ve kafes sabiti bilgisinin bu noktada olgunlaştığını, son iki katmanın (`L6–L7`) ise ağırlıklı olarak rakam/token yazımını yaptığını göstermişti.
   - Resmi `cifs_v1_test.pkl.gz` dosyasından rastgele karıştırılarak seçilen **3.000 gerçek kristal** kullanıldı:
     - **Eğitim seti:** `2.400` kristal → **805.096 token** (yalnızca SAE eğitimi için).
     - **Test seti:** `600` kristal → **202.083 token** (eğitimde hiç görülmedi; tüm kalite ölçümleri, özellik analizleri ve nedensel testler yalnızca bu 600 kristalde yapıldı).
     - Test setindeki kristal sistemi dağılımı: Kübik (`194`), Ortorombik (`153`), Tetragonal (`103`), Monoklinik (`80`), Trigonal (`49`), Hekzagonal (`20`), Triklinik (`1` — örneklem çok küçük olduğu için Triklinik AUROC dışı bırakıldı).

2. **TopK SAE Eğitimi ve Canlı Model Testi (`02_train_sae.py`):**
   - Sözlük boyutu `M = 2.048` (`512`'nin 4 katı), aktif özellik sayısı `k = 16` (**%99.22 seyreklik** — her tokenda sözlüğün yalnızca %0.78'i yanıyor).
   - 15 epoch (`batch_size = 2048`, `Adam`, `lr = 5e-4`, kosinüs düşüş) boyunca eğitildi; eğitim sırasında hiç yanmayan "ölü özellik" kalmaması için standart hafif bir yardımcı terim (`AuxK`) eklendi.
   - Eğitim bitince 600 test kristalinde yeniden kurma kalitesi ($R^2$, kosinüs benzerliği) ve 200 test kristalinde **Katman 5'e canlı SAE takarak** model sadakati ölçüldü.

3. **2.048 Özelliğin Otomatik ve Bağlamsal Analizi (`03_analyze_features.py`):**
   - Her özellik için CIF'in 9 yapısal bölümüne (`formül başlığı`, `atomik özellikler`, `uzay grubu`, `kafes uzunlukları`, `kafes açıları`, `hacim/Z/tablo no`, `simetri işlemleri`, `koordinat başlığı`, `3B atom koordinatları`) düşen aktivasyon payı hesaplandı.
   - 600 test kristalinde her özelliğin **kristal sistemleri, sık uzay grupları, açı rejimleri (`γ = 120°`), 9 kimyasal aile** için **AUROC** skoru ve **10 sürekli fiziksel büyüklük** (`a`, `hacim`, `atom başı hacim`, `atomik/iyonik yarıçap`, `elektronegatiflik`, `Z`, `uzay grubu no` vb.) için **Pearson $r$ / Spearman $\rho$** korelasyonu hesaplandı.
   - **Önemli dürüstlük kontrolü:** Her öne çıkan özelliğin en yüksek aktivasyon verdiği **gerçek CIF satırları** tek tek incelendi; böylece yalnızca tek bir tokena tepki veren yüzeysel özellikler ile farklı bileşik ve uzay gruplarına genelleşen gerçek soyut kavramlar birbirinden ayrıldı.

4. **3 Basit Nedensel Doğrulama Testi (`04_causal_check.py`):**
   - Keşfedilen 3 somut kavram grubunda, Katman 5'e **tek bir SAE özelliğinin çözücü vektörü** eklenerek (veya sıfırlanarak) modelin canlı tahmini test edildi ve aynı şiddetteki **5 rastgele SAE özelliğiyle** kıyaslandı:
     - **Test 1 (Açı `90° ↔ 120°`):** `F702` ve `F316` özellikleri (`25` adet `120°` ve `25` adet `90°` kristalde).
     - **Test 2 (Kafes Sabiti `a`):** `F946` ("küçük `a`") ve `F1753` ("büyük atomik hacim") özellikleri (`40` kristalde).
     - **Test 3 (Kübik `b = a` Kopyalama):** `F624` ve `F1557` kübik özellikleri (`b ≠ a` olan `30` kübik *olmayan* kristalde).

---

## 3. Elde Ettiğimiz Veriler ve Yorumlaması

### 3.1 SAE Eğitim Kalitesi ve Canlı Model Sadakati

| Ölçüt (Hiç Görülmemiş Test Kristalleri) | Değer | Yorum |
| :--- | :---: | :--- |
| Açıklanan Varyans (Test $R^2$, 202.083 token) | **%95.82** | 16 aktif özellik, 512 boyutlu vektörün varyansının neredeyse tamamını yakalıyor. |
| Ortalama Kosinüs Benzerliği ($x$ vs $\hat{x}$) | **0.9153** | Geri kurulan vektörün yönü orijinale çok yakın. |
| Aktif / Ölü Özellik Sayısı | **2.048 / 2.048 (%100 aktif)** | **0 ölü özellik** — sözlüğün tamamı verimli kullanılıyor. |
| Seyreklik ($L_0$) | **16 / 2.048 (%0.78 aktif)** | Her tokenda özelliklerin %99.22'si sıfır. |
| Canlı Model NLL — Temiz / SAE / Ortalama Ablasyon | `0.1639` / `0.2484` / `6.8496` | Katman 5 ortalama vektörle değiştirilince model çöküyor (`6.85`), SAE ile neredeyse tamamen korunuyor (`0.25`). |
| **Canlı Model Kayıp Geri Kazanımı (Loss Recovered)** | **%98.74** (tüm) / **%98.43** (yapısal) | SAE, canlı CrystaLLM'in kristalografik hesabının ~%98.5'ini koruyor. |
| **Temiz Model ile Top-1 Token Uyumu** | **%94.71** (tüm) / **%93.43** (yapısal) | Her 100 tokenın ~95'inde SAE'li model temiz modelle birebir aynı tahmini yapıyor. |

![SAE Eğitim Kalitesi ve CIF Bölümleri](figures/fig1_sae_kalite_ve_bolumler.png)

**Yorum:** Bu kadar basit bir TopK SAE'nin (`4×` sözlük, `k=16`) canlı modelde **%98.74 kayıp geri kazanımı** vermesi, Katman 5 temsilinin gerçekten seyrek bir temel (sparse basis) üzerine oturduğunu doğrular.

---

### 3.2 2.048 Özelliğin CIF Bölümlerine İş Bölümü

202.083 test tokenı üzerinde 2.048 özelliğin davranışına bakıldığında:
- Özelliklerin **%52.6'sı (1.078)** aktivasyonunun en az %70'ini, **%39.0'ı (798)** ise en az %90'ını **tek bir CIF bölümünde** harcıyor.
- Özelliklerin yalnızca **%14.4'ü (294)** tek bir kelime/token dedektörü (`token saflığı ≥ %80`); çoğunluğu olan **%62.8'i (1.287)** ise birden fazla farklı token üzerinde yanan **bağlamsal (contextual)** özellikler.

| CIF Bölümü | Baskın Özellik Sayısı | Saf Uzman (`≥ %70`) | Çok Saf (`≥ %90`) | CIF'teki Token Payı |
| :--- | :---: | :---: | :---: | :---: |
| Atomik Özellik Tablosu (`_atom_type_...`) | **648** | 220 | 127 | %23.7 |
| 3B Atom Koordinatları (`_atom_site_...`) | **576** | **475** | **404** | %33.4 |
| Kafes Uzunlukları (`a, b, c`) | **278** | 93 | 50 | %8.1 |
| Hacim / Z / Tablo No (`sym_and_meta`) | **199** | 118 | 78 | %12.1 |
| Kafes Açıları (`α, β, γ`) | **168** | 56 | 44 | %9.0 |
| Simetri İşlemleri (`x, y, z`) | **68** | 52 | 45 | %5.3 |
| Formül Başlığı (`data_...`) | **45** | 31 | 21 | %2.5 |
| Koordinat Başlıkları | **45** | 25 | 22 | %4.8 |
| Uzay Grubu Satırı | **21** | 8 | 7 | %1.2 |

**Yorum:** Model iç kapasitesinin en büyük iki parçasını **kimyasal özellik okumaya (648 özellik)** ve **3B atom koordinatı üretmeye (576 özellik — bunun 475'i neredeyse sadece koordinat bölümünde çalışan uzman özellikler)** ayırmış. Kafes uzunlukları (`278`) ise CIF tokenlarının yalnızca %8.1'ini oluşturmasına rağmen özelliklerin %13.6'sını alıyor; yani model birim hücre uzunluklarını tahmin etmek için token payından daha yüksek bir temsil kapasitesi harcıyor.

---

### 3.3 Keşfedilen Gerçek Kristalografik ve Kimyasal Kavramlar

Etiketsiz eğitim sonucunda 600 test kristalinde öne çıkan en temiz tekil özellikler aşağıdadır:

![Keşfedilen Kristalografik ve Kimyasal Kavramlar](figures/fig2_kesfedilen_kavramlar.png)

#### A) Kristal Sistemleri, Açı Geometrisi ve 3B Wyckoff Koordinatları

| Özellik ID | Keşfedilen Kavram | Test Metriği (`n=600`) | Gerçek CIF'te Nerede Yanıyor? (Örnekler) |
| :---: | :--- | :---: | :--- |
| **`F702`** | **`γ = 120°` (Trigonal/Hekzagonal Açı)** | `pos_gamma` **AUROC = 1.000** (`100%` vs `0.6%`) | `_cell_angle_gamma[[ ]]120.00` (sayı henüz yazılmadan hemen önce!) |
| **`F316`** | **Hekzagonal Simetri & `γ = 120°`** | `struct` **AUROC = 0.997**, `pos_gamma` **0.999**, `pos_cell_a` **0.923** | `P6_3/mmc` kristallerinde hem `_cell_length_a`, hem `_cell_angle_gamma 120`, hem `Int_Tables 194` konumlarında aktif |
| **`F1076`** | **Wyckoff `(1/3, 2/3, z)` 3B Özel Koordinatı** | `γ=120°` **AUROC = 1.000** | `CrGeP (P-6m2)`, `PPdAu (P3m1)`, `YMg (P-3m1)` → tam `0.3333 0.666[[7]]` özel koordinatında! |
| **`F1557`** | **Kübik Simetri (`a = b = c` Durumu)** | `pos_cell_a` **AUROC = 0.987** (`97.4%` vs `0.2%`) | `F-43m`, `Fm-3m` gibi farklı kübik uzay gruplarında `_cell_length_a/b[[ ]]` önünde |
| **`F624`** | **Kübik `b = a` Kopyalama Özelliği** | `sg_num` ile **$r = +0.933$** | `Pm-3m`, `Fm-3m`, `I-43d` kübik kristallerinde tam `_cell_length_b[[ ]]` önünde |
| **`F341`** | **Kübik Kafes Bitiş / Rakam İzleyici** | Kübik **AUROC = 1.000** (`token saflığı = 0.17`) | Tüm rakamlar (`0..9`) üzerinde, yalnızca kübik kristallerin `_cell_length_b/c` son basamağında |
| **`F140`** | **Wyckoff Çokluğu (`multiplicity`)** | Koordinat saflığı **%94.9** | `Bi2 [[2]] 0.000`, `Be1 [[4]] 0.250`, `Cu1 [[4]] 0.000` çokluk rakamında |
| **`F27`** | **Büyük Birim Hücre Hacmi (`~300–600 Å³`)** | `log(hacim)` ile **$\rho = +0.855$** ($r = +0.797$) | `_cell_volume 38[[7]].39`, `55[[5]].27`, `45[[8]].95` 3-basamaklı hacmin birler basamağında |

#### B) Kimyasal Aileler (Periyodik Tablo Grupları)

| Özellik ID | Kimyasal Aile | Yapısal AUROC | Uzay Grubu Öncesi (`pos_sg`) AUROC | Gerçek CIF Gözlemi |
| :---: | :--- | :---: | :---: | :--- |
| **`F1058`** | **Halojenürler (`F, Cl, Br, I`)** | **0.998** | **0.856** | `YSbCl2 (R-3m)`, `Ca2GeTe2F2 (P-4m2)`, `TbHo(HBr2)2 (P-6m2)` — farklı kristal sistemlerinde tüm halojenleri tek kavramda topluyor! |
| **`F421`** | **Oksitler (`O`)** | **1.000** | — (`F332`: 0.765) | `H4O`, `AgHgNO`, `PH5NO4`, `H5CSO5F3` — formül, özellik bloğu ve meta satırlarında oksit bağlamı |
| **`F577` / `F1378`** | **Alkali Metaller (`Li, Na, K, Rb, Cs`)** | **0.976** | **0.743** | `F1378` formül başında `Cs/Rb/K/Na/Li` tespit ediyor; `F577` koordinat bölümünde aktif |
| **`F824` / `F1289`** | **f-Bloku (Lantanit & Aktinit)** | **0.927** | **0.756** | Çok ilginç keşif: `F1289` yalnızca lantanitleri değil, **`Ac, Pa, Pu, Pm` aktinitlerini de aynı f-bloku ailesi** olarak grupluyor! |
| **`F2040`** | **Kalkojenürler (`S, Se, Te`)** | **0.866** (`all`: 0.933) | 0.662 | `SnRuSe2`, `NdZrSe3`, `MgSe`, `ScSeF3` — farklı uzay gruplarında kalkojenür dedektörü |
| **`F1300`** | **Platin Grubu Metaller (`Ru, Os, Pd, Ir, Rh`)** | 0.760 (tüm TM) | — | En yüksek 5 aktivasyonun tamamı `Ru/Os/Pd/Ir/Rh` içeren bileşikler (`TcOs2Ru`, `NaCdRuRh`, `IrRu2`) |

#### C) Sürekli Fiziksel Özellikler (`_cell_length_a` Tahmin Anında)
- **`F1753` ("Büyük Atomik Hacim / Büyük Yarıçap" Özelliği):** Tam `_cell_length_a ` tahmin noktasında (henüz tek bir uzunluk veya hacim yazılmadan!) tek başına **`vol_per_atom` ile $\rho = +0.723$ ($r = +0.683$, $p = 1.7 \times 10^{-83}$)**, `mean_ionic_radius` ile $r = +0.605$, `mean_radius` ile $r = +0.584$ ve `mean_eneg` ile $r = -0.419$ korelasyon gösteriyor (`LaThSc2`, `CaLaMgHg`, `KBaTaCd` gibi büyük elektropozitif metallerde pik yapıyor).
- **`F946` ("Küçük Kafes Sabiti `a`" Özelliği):** Aynı `pos_cell_a` konumunda gerçek `a` değeriyle **$\rho = -0.677$ ($r = -0.619$)** korelasyona sahip; `Ge (2.98 Å)`, `SrTi2Cl (3.15 Å)`, `CdGe2Pb (3.33 Å)` gibi küçük `a`'lı kristallerde farklı kristal sistemlerinden bağımsız olarak yanıyor.

> **Dürüstlük / İnceleme Notu:** Bazı yüksek AUROC'lu uzay grubu özellikleri bağlam kesitlerine bakıldığında **dar tablo-numarası dedektörleri** çıktı (örneğin `F443` `F-43m` için AUROC `1.000`, ama aslında `_symmetry_Int_Tables_number 2[[1]]6` içindeki `'1'` rakamında yanıyor; `F154` `Fm-3m` için `22[[5]]`'te, `F1719` `I4/mmm` için `13[[9]]`'da). Bu yüzden yalnızca AUROC'a güvenmeyip CIF kesitlerini okumak kritikti; yukarıda öne çıkardığımız `F702`, `F316`, `F1076`, `F1557`, `F624`, `F1058`, `F1289`, `F1753`, `F946` ise çok sayıda farklı bileşik ve/veya uzay grubunda çalışan gerçek soyut kavramlardır.

---

### 3.4 Basit Nedensel Doğrulama Sonuçları

Korelasyon tek başına nedensellik demek değildir. Bu yüzden 3 temiz kavram grubunu canlı modelde doğrudan müdahale ederek (ve 5 rastgele özellik kontrolüyle kıyaslayarak) test ettik:

![Nedensel Doğrulama Sonuçları](figures/fig3_nedensel_dogrulama.png)

| Nedensel Test | Müdahale | Hedef Özelliğin Etkisi | Rastgele Kontrol (5 Özellik) | Sonuç |
| :--- | :--- | :---: | :---: | :---: |
| **Test 1A (`120° → 90°`)** `n=25` | SAE içinde `F702 + F316` sıfırla | `P('1')`: `1.000 → 0.208`, **`%76` kristal `90°`'ye döndü** (`Δlogit = -31.85`) | `P('1')`: `1.000 → 1.000`, **`%0` döndü** | **Güçlü nedensel** |
| **Test 1B (`90° → 120°`)** `n=25` | Dik kristale `F702` veya `F316` ekle (`α=20`) | Tek başına **`%96`**, birlikte **`%100` (`25/25`) kristal `120°`'ye döndü** (`P('1'): 0.00 → 1.00`) | `P('1')`: `0.000 → 0.000`, **`%0` döndü** | **Çok güçlü nedensel** |
| **Test 2 (`a` uzunluğu)** `n=40` | `pos_cell_a`'da `F946` (`α: -15 → +15`) | Beklenen ilk basamak **`5.386 → 4.265` (`-1.121` Å kayma)** | `4.958 → 4.904` (`-0.054` Å) | **Güçlü nedensel (~21×)** |
| **Test 2 (`a` uzunluğu)** `n=40` | `pos_cell_a`'da `F1753` (`α: -15 → +15`) | Beklenen ilk basamak `4.829 → 4.967` (`+0.138` Å — küçük, doğru yönlü) | `4.958 → 4.904` (`-0.054` Å) | **Zayıf doğrudan etki** |
| **Test 3 (Kübik `b = a`)** `n=30` | Kübik *olmayan* kristalde (`b≠a`) `F624` ekle (`α=20`) | `P(a'yı kopyala)`: **`0.025 → 0.418`**, **`%47` kristal `a`'yı kopyalamaya başladı** (`Δlogit = +13.01`) | `P(a'yı kopyala)`: `0.025 → 0.030`, **`%6`** | **Güçlü nedensel** |

**Yorum:**
1. **`F702` ve `F316` gerçekten modelin `90° ↔ 120°` geometri anahtarıdır:** 2.048 özellikten yalnızca bu 2'sini kapatmak trigonal/hekzagonal kristallerin %76'sını `90°`'ye çevirirken, bu 2 özelliği kübik/ortorombik dik kristallere enjekte etmek kristallerin **%100'ünü** `120°` yazmaya zorluyor.
2. **Test 2 çok öğretici bir ayrım gösterdi (`F946` vs `F1753`):** İkisinin de fiziksel büyüklükle güçlü korelasyonu vardı (`|ρ| ≈ 0.68–0.72`), ama tek başına yönlendirmede `F946` kafes sabitini **1.12 Å** kaydırırken `F1753` yalnızca **0.14 Å** kaydırdı. Bu, model içinde **bağlamı özetleyen ("okuyan") özellikler** ile **doğrudan sayı tahminini iten ("yazan") özelliklerin** farklı olabileceğini net biçimde gösteriyor.
3. **`F624` kübik simetrinin `b = a` kopyalama kuralını tetikliyor:** Normalde `b ≠ a` olan kübik olmayan kristallere `pos_cell_b` konumunda tek başına `F624` enjekte edildiğinde neredeyse yarısı (`%47`) kendi `b` değerini bırakıp `a`'yı kopyalamaya yöneliyor.

---

## 4. Genel Değerlendirme ve Sınırlandırmalar

**Ana sonuç:** Hiçbir kristalografik etiket vermeden yalnızca 2.400 gerçek kristal üzerinde eğitilen basit bir TopK SAE (`512 → 2.048`, `k = 16`), CrystaLLM'in Katman 5 bilgisinin **%98.7'sini** korudu ve modelin içinde **kristal sistemleri, `90°/120°` açı geometrisi, Wyckoff `(1/3, 2/3)` özel 3B koordinatları, periyodik tablo kimyasal aileleri (halojenür, oksit, alkali, f-bloku, kalkojenür, platin grubu), atomik hacim ve kübik `b = a` kopyalama kuralı** için ayrışmış, tekil ve nedensel özellikler bulunduğunu gösterdi.

**Sınırlandırmalar:**
- Yalnızca **Katman 5** ve **25M (`crystallm_v1_small`)** modeli incelendi; erken katmanlarda (L0–L2) kimyasal özelliklerin, son katmanda (L7) ise rakam yazıcıların ağırlığı farklı olacaktır.
- `2.048` özellik (`4×` genişleme) bilerek sade ve kompakt tutuldu; daha geniş bir sözlük (`8×–16×`) bazı birleşik özellikleri daha da ince alt kavramlara ayırabilir.
- Test setindeki 600 rastgele kristal içinde Triklinik yalnızca `n = 1` örnekle temsil edildiği için Triklinik sistem istatistik dışı bırakıldı.

---

## 5. Tekrarlanabilirlik ve Dosya Dizini (`sae_deneyi/`)

- `01_extract_activations.py`: 3.000 kristalden (2.400 eğitim + 600 test) Katman 5 aktivasyonlarını ve kristal metadata'sını çıkarır (`cache/`).
- `02_train_sae.py`: TopK SAE (`512 → 2.048`, `k = 16`) eğitir ve canlı model sadakatini ölçer (`results/sae_l5_top16.pt`, `results/train_metrics.json`).
- `03_analyze_features.py`: 600 test kristalinde 2.048 özelliği analiz eder (`results/feature_analysis.json`).
- `04_causal_check.py`: 3 basit tek-özellikli nedensel doğrulama testini çalıştırır (`results/causal_check.json`).
- `05_make_figures.py`: Rapordaki 3 grafiği üretir (`figures/`).
