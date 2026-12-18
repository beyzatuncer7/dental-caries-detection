# 🦷 Dental Röntgende Çürük Tespiti ve Model Karşılaştırması

Panoramik diş röntgenlerinde **çürük (Caries)** ve **derin çürük (Deep Caries)** tespiti. Proje üç parçadan oluşuyor:
- CNN ve Transformer tabanlı nesne tespit modellerini **aynı koşullarda** eğitip karşılaştırma
- Tespit edilen dişlerde çürük bölgesini klasik görüntü işleme ile **renklendirme**
- Gradio ile web demosu

> Bitirme projesi · Görüntü İşleme dersi çalışması olarak başladı · Kasım 2026
> Model karşılaştırması eklendi · Aralık 2026

![Model karşılaştırması](images/karsilastirma_gorsel.png)
*Soldan sağa: gerçek etiket · YOLOv8s · YOLO26s · RT-DETR-l (turuncu = Caries, kırmızı = Deep Caries, her model kendi eşiğiyle)*

## Veri seti
- **DENTEX** (MICCAI 2023 Challenge): `quadrant-enumeration-disease` alt kümesi, 705 panoramik röntgen ve 3.529 kutu
- Sadece **Caries** (2.189 kutu) ve **Deep Caries** (578 kutu) sınıflarıyla eğitildi
- Kutular lezyonu değil, **dişin tamamını** çerçeveliyor
- MD5 hash ile birebir kopya kontrolü yapıldı (0 kopya)
- Bölme (seed 42): **493 eğitim / 105 doğrulama / 107 test**. Tüm modeller aynı bölmeyi kullanıyor.
- Veri seti lisans gereği bu repoda paylaşılmıyor: [DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX)

## Modeller
| Model | Mimari | Parametre | GFLOPs |
|---|---|---|---|
| YOLOv8s | Tek aşamalı CNN, anchor-free | 11.1M | 28.4 |
| YOLO26s | Tek aşamalı CNN, NMS'siz uçtan uca çıkış | 9.5M | 20.8 |
| RT-DETR-l | CNN omurga + Transformer kodlayıcı-çözücü | 32.0M | 105.3 |

Ortak ayarlar: COCO ön eğitimli ağırlıklar, `imgsz=1024`, `epochs=50`, `patience=15`, `seed=42`, Tesla T4 GPU. YOLO'lar `batch=8`, RT-DETR bellek nedeniyle `batch=4` ile eğitildi.

## Sonuçlar (test kümesi, 107 görüntü)
| Model | mAP50 | mAP50-95 | Precision | Recall | Caries AP50 | Deep Caries AP50 | Süre (ms/görüntü) |
|---|---|---|---|---|---|---|---|
| YOLOv8s | 0.478 | 0.341 | **0.508** | 0.439 | 0.469 | 0.487 | ~15 |
| YOLO26s | 0.493 | 0.345 | 0.452 | 0.484 | 0.467 | 0.518 | ~15 |
| **RT-DETR-l** | **0.551** | **0.386** | 0.437 | **0.629** | **0.524** | **0.578** | ~89 |

**Yorum**
- **RT-DETR-l açık farkla en iyi model:** YOLO26s'ye göre mAP50'de +5.8 puan, recall'da +14.5 puan. Üstünlüğü hem doğrulama (0.572) hem test kümesinde ve her iki sınıfta tutarlı.
- **Yüksek recall kritik:** RT-DETR gerçek çürüklerin %63'ünü bulurken YOLO'lar %44–48'ini buluyor. Hekime yardımcı bir araçta kaçırılan çürük, yanlış alarmdan daha pahalıdır.
- **Bedeli:** ~3 kat parametre ve ~5 kat daha yavaş çıkarım. Yine de saniyede ~11 görüntü, röntgen analizi için yeterli. Düşük donanım hedefleniyorsa YOLO26s daha verimli bir seçenek.
- **YOLOv8s ve YOLO26s** arasındaki fark küçük (1.5 puan) ve doğrulama/test arasında sıralama değişiyor. YOLO26s aynı başarıyı %15 daha az parametre ve %27 daha az işlemle elde ediyor.
- Olası açıklama: Transformer'ın **dikkat mekanizması** tüm panoramayı birlikte değerlendirebiliyor. Birbirine benzeyen çok sayıda dişin bulunduğu bu görüntülerde bu bir avantaj.

### Güven eşiği her model için ayrı seçilmeli
Ortak 0.25 eşiğiyle görsellerde modeller çok farklı davrandı, çünkü her model güven skorlarını **farklı bir ölçekte** üretiyor. Her model için eşiği **doğrulama kümesinde** (test değil) ortalama F1'i en yüksek yapan değer olarak seçtim:

| Model | En iyi eşik |
|---|---|
| YOLOv8s | 0.38 |
| YOLO26s | 0.20 |
| RT-DETR-l | 0.54 |

Görsellerde RT-DETR kendi eşiğinde daha az ama isabetli kutu çiziyor. Bu, tablodaki yüksek recall ile çelişmiyor: **mAP eşikten bağımsız bir ölçü**, görsel ise tek bir çalışma noktasını gösteriyor. Klinik kullanımda eşik amaca göre seçilir: tarama için düşük (çürük kaçırmamak), ikinci görüş için yüksek (yanlış alarmı azaltmak).

### Hata analizi
- **Kaçırılanlar:** alt ön dişler ve küçük azılardaki çürükler, üç modelde de. Panoramik röntgende bu bölgeye omurga gölgesi biniyor.
- **Yanlış alarmlar:** büyük dolgulu azı dişleri, özellikle YOLO modellerinde, sıkça çürük olarak işaretleniyor.
- **Sınıf karışıklığı:** bazı derin çürükler normal çürük olarak tahmin ediliyor. Bu sınır hekimler için de öznel.

## Çürük renklendirme hattı
Etiketler diş seviyesinde olduğu için, kutu içindeki çürük bölgesi klasik yöntemlerle bulunuyor:

![Adım adım](images/gun3_adim_adim.png)

1. **CLAHE** ile kontrast iyileştirme ve Gaussian bulanıklaştırma
2. **Oklüzal çizgi:** satır yoğunluk profiliyle alt ve üst çene ayrımı (tahmin edilen kutuların çevresinde aranıyor)
3. **Kron bölgesi** seçimi (kök tarafı dışarıda)
4. **Otsu eşikleme** ve morfolojik yeniden yapılandırma ile dişi ayırma
5. Dişin **konveks örtüsü**
6. **Uyarlamalı eşik** (ortalama − k·std) ile koyu bölgeler, ardından opening ve closing
7. **Distance transform:** oklüzal veya proksimal yüzeye değen en büyük koyu bileşen seçiliyor, dişin en fazla %30'u kadar
8. `addWeighted` ile renkli bindirme

![Renklendirme](images/gun3_renklendirme.png)

> Renklendirme sezgisel bir görselleştirmedir. Piksel düzeyinde etiket olmadığı için sayısal olarak doğrulanmadı.

## Kısıtlar
- Tek bir eğitim/doğrulama/test bölmesi kullanıldı, çapraz doğrulama yok
- Küçük veri seti (705 görüntü)
- RT-DETR 50 epoch'un tamamını kullandı (erken durmadı). Daha uzun eğitimle biraz daha iyileşebilir.
- Hız ölçümleri tek bir GPU'da ve gürültülü. Büyüklük sırası olarak yorumlanmalı.
- Sadece kutu etiketleri var, bu yüzden renklendirme adımı sayısal olarak değerlendirilemiyor
- Tıbbi cihaz değildir, eğitim amaçlıdır

## Dosyalar
| Dosya | İçerik |
|---|---|
| `curuk_tespiti.ipynb` | YOLOv8 eğitimi, renklendirme hattı, Gradio demosu |
| `model_comparison.ipynb` | Veri hazırlama, YOLO26 ve RT-DETR eğitimi, test karşılaştırması, modele özel eşikler, görsel karşılaştırma |
| `karsilastirma.csv` | Test karşılaştırma tablosu |
| `images/` | Görseller |

**Çalıştırma:** defterleri Google Colab'da T4 GPU ile aç. Veri hazırlama hücresi veri setini Hugging Face'ten sabit sürümle indirip aynı bölmeyi üretir.

## Kullanılan teknolojiler
Python · PyTorch · Ultralytics · OpenCV · NumPy · Pandas · Matplotlib · Gradio · Google Colab

## Kaynak
Hamamci, I. E. et al. *DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays.* arXiv:2305.19112, 2023.
