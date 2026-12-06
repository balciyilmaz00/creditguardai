# 🛡️ CreditGuard AI

**Yapay Zekâ Destekli Kredi Risk Analiz Sistemi**

Bir kişinin finansal bilgilerini (yaş, gelir, kredi miktarı, borç, çalışma süresi, kredi geçmişi,
gecikmiş ödeme) analiz ederek kredi geri ödeme riskini tahmin eder ve sonucu **Düşük / Orta / Yüksek
risk** olarak sınıflandırır.

> ⚠️ **Önemli:** Bu proje **eğitim ve portföy amaçlıdır** ve **sentetik veriyle** eğitilmiştir.
> Gerçek kredi başvurularında tek başına karar verici olarak kullanılmamalıdır.

## Özellikler

| Bölüm | İçerik |
|---|---|
| Veri seti | 5.000 sentetik başvuru, eksik veri temizleme, kategorik dönüşüm, keşifsel analiz |
| Makine öğrenmesi | Logistic Regression, Random Forest, XGBoost (kuruluysa; yoksa Gradient Boosting) |
| Model değerlendirme | Accuracy, Precision, Recall, F1, ROC-AUC, karışıklık matrisi, 5 katlı çapraz doğrulama |
| Risk sınıflandırması | Düşük / Orta / Yüksek + 0–100 risk skoru |
| Arayüz | Streamlit: başvuru formu, sonuç ekranı, model performansı ve veri analizi sekmeleri |
| Görselleştirme | Risk dağılımı, model başarı grafikleri, değişken önemi, başvuruya özel değişken etkileri |
| Raporlama | Tek tıkla PDF analiz raporu |

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt

python generate_data.py      # data/credit_data.csv üretir (yeniden üretmek isteğe bağlı)
python train.py              # modelleri eğitir, grafikleri ve raporları üretir
streamlit run app.py         # web arayüzünü başlatır
python make_presentation.py  # (isteğe bağlı) CreditGuard_AI_Sunum.pdf dosyasını yeniden üretir
```

> `models/credit_model.pkl` dosyası eğitimde kullanılan scikit-learn sürümüyle kaydedilir. Farklı bir
> sürümde yükleme hatası alırsanız `python train.py` komutunu yeniden çalıştırın.

## Klasör yapısı

```
CreditGuard-AI/
├── app.py                    # Streamlit arayüzü
├── model.py                  # Temizleme, özellikler, modeller, risk sınıfı, tahmin ve açıklama
├── train.py                  # Eğitim, karşılaştırma, değerlendirme, çıktılar
├── charts.py                 # Grafik fonksiyonları (matplotlib)
├── report.py                 # PDF analiz raporu (reportlab)
├── generate_data.py          # Sentetik veri üretici
├── make_presentation.py      # Sunum PDF'i üretici
├── data/credit_data.csv
├── models/credit_model.pkl
├── reports/                  # model_performans_raporu.md, metrics.json
├── assets/                   # Grafikler (PNG)
├── requirements.txt
├── README.md
└── CreditGuard_AI_Sunum.pdf
```

## Sonuçlar (varsayılan çalıştırma, test seti)

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** ✓ | 0.771 | 0.710 | 0.291 | 0.755 | 0.420 | 0.786 |
| Random Forest | 0.757 | 0.783 | 0.339 | 0.590 | 0.430 | 0.759 |
| Gradient Boosting (XGBoost yedeği) | 0.712 | 0.772 | 0.317 | 0.554 | 0.403 | 0.742 |

Model, **eğitim verisi üzerindeki çapraz doğrulama ROC-AUC** değerine göre seçilir; test seti seçimde
kullanılmaz. Sınıflar dengesiz olduğundan (%13,9 temerrüt) modeller sınıf ağırlıklandırmasıyla eğitilir;
bu yüzden Recall yüksek, Precision düşüktür.

Risk sınıflarının tutarlılığı (test seti):

| Risk sınıfı | Skor aralığı | Başvuru | Gerçek temerrüt oranı |
|---|---|---|---|
| Düşük | < 0.30 | 373 | %4,6 |
| Orta | 0.30 – 0.60 | 368 | %9,0 |
| Yüksek | ≥ 0.60 | 259 | %34,4 |

Ayrıntılar: [`reports/model_performans_raporu.md`](reports/model_performans_raporu.md)

![Model karşılaştırması](assets/07_model_karsilastirma.png)

## Teknik notlar

- **Veri sızıntısı yok:** Eksik değer doldurma, ölçekleme ve kodlama, `sklearn.Pipeline` içinde yalnızca
  eğitim verisiyle öğrenilir.
- **Türetilen özellikler:** borç/yıllık gelir, kredi/yıllık gelir, taksit/aylık gelir.
- **Risk skoru** kalibre edilmiş bir olasılık değildir; modelin sıralama skorudur. Sınıf sınırları
  (0.30 / 0.60) `model.py` içindeki `RISK_THRESHOLDS` ile değiştirilebilir.
- **Başvuruya özel açıklama:** Her değişken tek tek referans değere (eğitim medyanı / en sık sınıf)
  çekilip skordaki değişim ölçülür. Basit, modelden bağımsız bir "ya şöyle olsaydı" analizidir; SHAP gibi
  kesin bir ayrıştırma değildir.
- **Eğitim aralığı uyarısı:** Girdi, modelin eğitildiği aralığın dışındaysa arayüz uyarı verir.

## Sınırlılıklar

- Veri sentetiktir; metrikler gerçek dünya başarısını göstermez ve değişken önemleri veri üretiminde
  kurulan ilişkileri yansıtır.
- Hiperparametre optimizasyonu yapılmamıştır.
- Gerçek kullanımda adalet (fairness), açıklanabilirlik ve mevzuat gereklilikleri ayrıca ele alınmalıdır.

## Sonraki adımlar

- Açık bir gerçek veri setiyle denemek (örn. UCI German Credit)
- Olasılık kalibrasyonu ve SHAP ile açıklanabilirlik
- Hiperparametre araması
- Streamlit Community Cloud ile yayınlamak
