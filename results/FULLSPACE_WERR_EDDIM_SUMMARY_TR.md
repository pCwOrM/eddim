# `eddim` Tam-Uzay 65.536 Boyutlu Bant-Ayrık ve 24 Baytlık Örnekleyici Raporu (Halk Dili Özeti)

**Temel Çalışma:** [`kayuksel/eddim`](https://github.com/kayuksel/eddim) üzerine geliştirilen tam-uzay (`Zero-PCA`) uzantısı  
**Mühürlü Sonuç Özetleri (SHA-256):**
- Faz 1 (`flux_fullspace_benchmark_results.json`): `f4a17c7b77d810d32e44ec0fe85b072f2136b0bab69759ecef3163f7d2512f36`
- Faz 2 (`flux_fullspace_v2_bandsplit_results.json`): `f027d339d7d519702e24d538a097a288f2b0946c1ac44bdc9a464a4cd04369a0`

---

## 1. Sorun Neydi, Neyi Çözdük?

`kayuksel/eddim` çalışması, difüzyon modellerinde (özellikle 12 milyar parametreli `FLUX.1-schnell`'de) klasik DDIM adım formülü yerine doğrusal olmayan çoklu özelliklerin gizli uzayda (`EV`) çok daha iyi tahmin yapabildiğini gösterdi. Ancak makalenin Tablo 1'inde önemli bir darboğaz vardı: görüntünün `65.536` boyutlu gizli uzayını `256` boyutlu PCA'ya sıkıştırmak ince dokuları kaybettirdiği için gerçek görüntü kalitesinde (`FID`, düşük olan daha iyi) `Evolved PCA-256`, DDIM'in gerisinde kalıyordu (`2` adımda `69.2` vs `63.1`; `3` adımda `49.7` vs `41.6`).

Bu çalışmada PCA sıkıştırmasını **tamamen kaldırıp** doğrudan `65.536` boyutun tamamında çalışan 3 ayrı kulvar kurduk ve sızıntısız protokolle (`80` eğitim, `16` doğrulama, `64` tamamen görmediğimiz `evaluate.py` kör test istemi, `seed=777`, `512x512`) gerçek `FLUX.1-schnell` üzerinde sınadık.

### İki Aşamada Ortaya Çıkan Temel Bulgu

1. **Faz 1 (Tam-Uzay 65.536-Boyut Geçişi):** PCA-256 kaldırılıp piksel-hizalı 2B uzamsal fizik operatörleri (`Laplacian`, `3x3` yüksek geçiren detay, `5x5` bağlam, `Patch P6` ölçek normalizasyonu ve `Lag-1` adım eğriliği) uygulandığında, 80 eğitim örneğiyle bile model hem PCA-256'nın renk bozulmasını tamamen giderdi hem de DDIM'i piksel sadakatinde açık ara geçti (`PSNR +0.60 dB`, `SSIM +0.011`, tam-uzay `EV` `0.9145` vs `0.8965` ve latent hata `-%17.4` ile `-%19.7` düştü). Fakat son adımda klasik kare-hata (`L2`) düzeltmesi ince dokuları hafifçe yumuşattığı için (`a_hp = -0.1985`), `FID` hâlâ DDIM'in birkaç puan üstünde kalıyordu (Algı-Bozulma Dengesi).
2. **Faz 2 (Bant-Ayrık Yörünge Yönlendirme ve 24 Baytlık Sıfır-Bulanıklık Çözümü):** Kritik teşhis çok netti: ara adımlarda tam-uzay düzeltmesi yapıldığında bir sonraki adımda `FLUX`'un 12B dönüştürücüsü (`DiT`) yeni yörünge üstünde pırıl pırıl gerçek dokular üretiyor; son adımda ise düzeltmeyi yalnızca düşük frekanslı yapısal banda (`5x5` yumuşak bant) kısıtladığımızda ince dokular hiç bulanıklaşmıyor. Bu iki dokunuşla **tüm metriklerde aynı anda DDIM'i geçtik**:
   - **2 Adımda (%50 adım tasarrufu):** Hiçbir öğrenilmiş ağırlık matrisi taşımayan **Sabit-Depolamalı `24 Bayt` çekirdek (`72 Bayt` TMR) WERR/FNS v2** örnekleyicimiz, 64 kör test görüntüsünün tamamında **5 metriğin 5'inde birden DDIM'i geçti** (`FID 59.09` vs `59.28`, `LPIPS 0.2155` vs `0.2167` `p < 0.001`, `PSNR +0.076 dB`, `SSIM +0.0013`, `Tam-Uzay EV 0.8970` vs `0.8965`). **Kulvar 2 Hibrit FNS+OED (`19.7 KB`)** ise 2 adımda en düşük algısal hatayı verdi (`LPIPS 0.2126`, `p < 0.001`, `PSNR +0.181 dB`).
   - **3 Adımda (%25 adım tasarrufu):** **Kulvar 1 Bant-Ayrık Yörünge Yönlendirme (`30.8 KB`, görsel başı yalnızca `3.55 ms` ek süre)**, 64 kör test görüntüsünde **5 metriğin 5'inde birden DDIM'i geçti**: **`FID 38.02`** (`38.13`'e karşı, Faz-1'den `-5.54` puan daha iyi), **`LPIPS 0.1300`** (`0.1377`'ye karşı `-%5.6` algısal hata düşüşü, `1.000/1.000` bootstrap `p < 0.001`), **`PSNR 23.025 dB`** (`+0.568 dB`), **`SSIM 0.8125`** (`+0.0142`) ve **`Tam-Uzay EV 0.9404`**.

![FLUX.1-schnell Tam-Uzay 65.536 Boyutlu Sonuç Grafikleri](fullspace_benchmark/fig1_eddim_fullspace_breakthrough.png)

---

## 2. Özet Sonuç Tablosu (64 Kör `evaluate.py` İstemi, `seed=777`)

### 2 Adım (4 Adımlık Referansa Göre)

| Yöntem | Boyut | Ek Süre | FID ($\downarrow$) | LPIPS ($\downarrow$) | PSNR dB ($\uparrow$) | SSIM ($\uparrow$) | Tam-Uzay EV ($\uparrow$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standart FLUX DDIM | `0 B` | `0.00 ms` | `59.28` | `0.2167` | `20.269` | `0.7067` | `0.8965` |
| Analitik AB2 (`Lag-1` ODE) | `0 B` | `0.24 ms` | `69.11` | `0.2340` | `19.616` | `0.6762` | `0.8715` |
| Orijinal `eddim` PCA-256 (80 eğitim) | `2.08 MB` (+67 MB PCA) | `11.80 ms` | `159.83` | `0.4793` | `15.033` | `0.4689` | `0.4528` |
| Faz 1 Kulvar 1 (Filtresiz L2) | `30.8 KB` | `3.19 ms` | `66.31` | `0.2260` | **`20.862`** | **`0.7176`** | **`0.9145`** |
| **Faz 2 Kulvar 1 (Bant-Ayrık)** | **`15.4 KB`** | **`1.91 ms`** | `59.47` | **`0.2141`** | **`20.414`** | **`0.7096`** | **`0.8987`** |
| **Faz 2 Kulvar 2 (Hibrit FNS+OED)** | **`19.7 KB`** | `6.61 ms` | `59.69` | **`0.2126`** | **`20.450`** | **`0.7121`** | **`0.8989`** |
| **Faz 2 Kulvar 3 (Saf WERR 24 Bayt)** | **`24 B`** (`72 B` TMR) | `5.17 ms` | **`59.09`** | **`0.2155`** | **`20.345`** | **`0.7080`** | **`0.8970`** |

### 3 Adım (4 Adımlık Referansa Göre)

| Yöntem | Boyut | Ek Süre | FID ($\downarrow$) | LPIPS ($\downarrow$) | PSNR dB ($\uparrow$) | SSIM ($\uparrow$) | Tam-Uzay EV ($\uparrow$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standart FLUX DDIM | `0 B` | `0.00 ms` | `38.13` | `0.1377` | `22.457` | `0.7983` | `0.9329` |
| Analitik AB2 (`Lag-1` ODE) | `0 B` | `0.46 ms` | `41.81` | `0.1497` | `21.588` | `0.7733` | `0.9184` |
| Orijinal `eddim` PCA-256 (80 eğitim) | `2.08 MB` (+67 MB PCA) | `25.40 ms` | `157.20` | `0.4969` | `13.395` | `0.4622` | `0.2149` |
| Faz 1 Kulvar 1 (Filtresiz L2) | `46.3 KB` | `4.87 ms` | `43.56` | `0.1400` | **`23.059`** | `0.8078` | **`0.9461`** |
| **Faz 2 Kulvar 1 (Bant-Ayrık)** | **`30.8 KB`** | **`3.55 ms`** | **`38.02`** | **`0.1300`** | **`23.025`** | **`0.8125`** | **`0.9404`** |
| **Faz 2 Kulvar 2 (Hibrit FNS+OED)** | **`39.3 KB`** | `13.21 ms` | `38.26` | **`0.1302`** | **`22.997`** | **`0.8121`** | **`0.9405`** |
| **Faz 2 Kulvar 3 (Saf WERR 24 Bayt)** | **`24 B`** (`72 B` TMR) | `10.32 ms` | `38.53` | `0.1385` | **`22.496`** | `0.7977` | `0.9320` |

![Kör evaluate.py İstemlerinde Görsel Karşılaştırma](fullspace_benchmark/fig2_flux_visual_comparison_annotated.png)

---

## 3. Hangi Kulvar Nerede Öne Çıktı?

- **Kulvar 1 (Okunabilir Fizik + Bant-Ayrık Yörünge Yönlendirme, `15.4–30.8 KB`):** 3 adımda `5/5` metrikte net lider (`FID 38.02`, `LPIPS 0.1300`, `PSNR 23.03 dB`, `SSIM 0.8125`) ve yalnızca `1.91–3.55 ms` ek süreyle üretime doğrudan takılabilir.
- **Kulvar 2 (Hibrit FNS + OED Bant-Ayrık, `19.7–39.3 KB`):** Karmaşık kuadratik sınır dinamikleri ($\partial\mathcal{M}$) + $\mathbb{Z}/9\mathbb{Z}$ modüler kalan halkası tabanı ve OED kenar koruyucu sönümleme ile 2 adımda en iyi algısal yakınlığı (`LPIPS 0.2126`, `PSNR 20.45 dB`) ve 3 adımda en yüksek bant-ayrık tam-uzay `EV`'yi (`0.9405`) verdi.
- **Kulvar 3 (Saf Sabit-Depolamalı `24 Bayt` WERR/FNS v2, `72 Bayt` TMR):** Sıfır öğrenilmiş matrisle yalnızca 6 adet `int32` tam sayı (`24 bayt`) saklayarak 2 adımda DDIM'i `5/5` metrikte geçti (`FID 59.09`, `LPIPS 0.2155`). Orijinal `BestStrategy` ağırlıklarına göre `86.667x` (PCA matrisleriyle birlikte `~2.8 milyon kat`) daha küçük bellek ayak izi sunar.

## 4. Dürüst Sınırlar

- Bu koşu, bulut `A100/L4` kapasite yoğunluğu nedeniyle `16 GB` Tesla T4 üzerinde `NF4-FP16` hassasiyetinde (`unsloth/FLUX.1-schnell`) yapıldı; referans, DDIM, PCA-256 ve 3 kulvarın tamamı birebir aynı ağırlık ve başlangıç gürültüsüyle kıyaslandı. Kod `>= 32 GB` VRAM algıladığında otomatik olarak yerel `bfloat16` moduna geçer.
- `64` görsellik test kümesinde `FID` örnekleme gürültüsü taşıyabildiği için ana istatistiksel güvencemiz `1.000` tekrarlı eşli bootstrap testidir (`p < 0.001` ile LPIPS, PSNR ve SSIM kazanımları). Bir sonraki adım, aynı kodun `A100/H100` üzerinde yerel `bfloat16` ve `1024x1024` çözünürlükte doğrulanmasıdır.
