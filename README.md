# Iris Çiçek Türü Sınıflandırma Web Uygulaması

**Yapay Zekaya Giriş — Ödev 2** kapsamında geliştirilen bu proje, `scikit-learn` (UCI ML Repository) **Iris** veri seti üzerinde eğitilmiş makine öğrenmesi modelini **Streamlit** ile interaktif bir web uygulamasına dönüştürür.

## Özellikler
- **Tüm Özelliklerin Girişi:** Çanak yaprak uzunluğu/genişliği ve taç yaprak uzunluğu/genişliği arayüzden girilebilir.
- **Anlaşılır Tahmin Sunumu:** Tahmin edilen tür adı, güven yüzdesi, tüm sınıflar için olasılık dağılımı ve grafiksel gösterim.
- **Kapsamlı Hata Yönetimi:** Boş alanlar, sayısal olmayan karakterler, sıfır/negatif değerler ve fiziksel sınır dışı girdiler için anlamlı Türkçe hata mesajları.
- **Model Karşılaştırması:** Logistic Regression, Random Forest ve SVM (RBF) modelleri 5-katlı çapraz doğrulama ile karşılaştırılarak en yüksek performansı veren **SVM (RBF)** Pipeline'ı (`StandardScaler + SVC`) seçilmiştir (Test Doğruluğu: %96.67).

## Yerelde Çalıştırma
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
