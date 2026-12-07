"""
Iris Çiçek Türü Sınıflandırma Web Uygulaması
Yapay Zekaya Giriş - Ödev 2
Streamlit + scikit-learn (SVM RBF Pipeline)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train_model import ARTIFACTS_DIR, train_and_save

# ---------------------------------------------------------------------------
# Sayfa Yapılandırması
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Iris Türü Tahmin Uygulaması | Yapay Zekaya Giriş",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Özellik Tanımları ve Doğrulama Sınırları
# ---------------------------------------------------------------------------
FEATURE_CONFIG = [
    {
        "key": "sepal length (cm)",
        "state_key": "inp_sepal_length",
        "label": "Çanak Yaprak Uzunluğu (Sepal Length)",
        "unit": "cm",
        "placeholder": "Örn: 5.1",
        "hard_min": 0.5,
        "hard_max": 15.0,
        "dataset_min": 4.3,
        "dataset_max": 7.9,
        "help": "Çiçeğin dış koruyucu yaprağının (çanak yaprak) santimetre cinsinden uzunluğu.",
    },
    {
        "key": "sepal width (cm)",
        "state_key": "inp_sepal_width",
        "label": "Çanak Yaprak Genişliği (Sepal Width)",
        "unit": "cm",
        "placeholder": "Örn: 3.5",
        "hard_min": 0.5,
        "hard_max": 10.0,
        "dataset_min": 2.0,
        "dataset_max": 4.4,
        "help": "Çanak yaprağın santimetre cinsinden genişliği.",
    },
    {
        "key": "petal length (cm)",
        "state_key": "inp_petal_length",
        "label": "Taç Yaprak Uzunluğu (Petal Length)",
        "unit": "cm",
        "placeholder": "Örn: 1.4",
        "hard_min": 0.1,
        "hard_max": 15.0,
        "dataset_min": 1.0,
        "dataset_max": 6.9,
        "help": "Çiçeğin renkli iç yaprağının (taç yaprak) santimetre cinsinden uzunluğu.",
    },
    {
        "key": "petal width (cm)",
        "state_key": "inp_petal_width",
        "label": "Taç Yaprak Genişliği (Petal Width)",
        "unit": "cm",
        "placeholder": "Örn: 0.2",
        "hard_min": 0.05,
        "hard_max": 8.0,
        "dataset_min": 0.1,
        "dataset_max": 2.5,
        "help": "Taç yaprağın santimetre cinsinden genişliği.",
    },
]

CLASS_INFO = {
    "setosa": {
        "display": "Iris Setosa",
        "badge_color": "#1b8a5a",
        "desc": "Genellikle daha kısa ve dar taç yapraklara, nispeten geniş çanak yapraklara sahip türdür.",
    },
    "versicolor": {
        "display": "Iris Versicolor",
        "badge_color": "#2563eb",
        "desc": "Orta boyutlu çanak ve taç yaprak ölçüleriyle Setosa ile Virginica arasında yer alan türdür.",
    },
    "virginica": {
        "display": "Iris Virginica",
        "badge_color": "#7c3aed",
        "desc": "En uzun ve geniş taç yaprak ölçülerine sahip olan iri çiçekli türdür.",
    },
}


# ---------------------------------------------------------------------------
# Model ve Metrik Yükleme (Bulut Uyumluluğu için Güvenli Fallback)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Makine öğrenmesi modeli yükleniyor...")
def load_model_and_metadata():
    model_path = ARTIFACTS_DIR / "iris_model.joblib"
    meta_path = ARTIFACTS_DIR / "model_metadata.json"

    try:
        if not model_path.exists() or not meta_path.exists():
            train_and_save()
        model = joblib.load(model_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        # Modelin mevcut scikit-learn sürümünde sorunsuz tahmin ürettiğini doğrula
        dummy = pd.DataFrame(
            [[5.1, 3.5, 1.4, 0.2]], columns=metadata["feature_names"]
        )
        _ = model.predict_proba(dummy)
        return model, metadata
    except Exception:
        # Farklı scikit-learn sürümü kaynaklı pickle uyumsuzluğunda modeli yeniden eğit
        metadata = train_and_save()
        model = joblib.load(model_path)
        return model, metadata


# ---------------------------------------------------------------------------
# Girdi Doğrulama Mantığı
# ---------------------------------------------------------------------------
def validate_inputs(raw_inputs: dict[str, str]) -> tuple[dict[str, float], list[str], list[str]]:
    """
    Kullanıcı girdilerini doğrular.
    Dönüş: (temiz_degerler, hata_mesajlari, uyari_mesajlari)
    """
    parsed: dict[str, float] = {}
    errors: list[str] = []
    warnings: list[str] = []

    for feat in FEATURE_CONFIG:
        key = feat["key"]
        label = feat["label"]
        raw_val = (raw_inputs.get(key) or "").strip()

        # 1. Boş / eksik alan kontrolü
        if raw_val == "":
            errors.append(f"**{label}** alanı boş bırakılamaz. Lütfen bir sayısal değer giriniz.")
            continue

        # Türkçe ondalık virgül desteği
        normalized = raw_val.replace(",", ".")

        # 2. Sayısal format kontrolü
        try:
            val = float(normalized)
        except ValueError:
            errors.append(
                f"**{label}** alanı için geçerli bir sayı giriniz (girilen: `{raw_val}`). "
                "Harf veya özel karakter kullanılamaz."
            )
            continue

        # 3. NaN / Sonsuz kontrolü
        if math.isnan(val) or math.isinf(val):
            errors.append(f"**{label}** alanı geçersiz bir sayısal değer (`{raw_val}`) içeriyor.")
            continue

        # 4. Negatif veya sıfır kontrolü
        if val <= 0:
            errors.append(
                f"**{label}** 0'dan büyük pozitif bir değer olmalıdır (girilen: `{val} cm`)."
            )
            continue

        # 5. Fiziksel / botanik mantıksal sınır kontrolü
        if val < feat["hard_min"] or val > feat["hard_max"]:
            errors.append(
                f"**{label}** değeri gerçekçi botanik sınırların dışında "
                f"(girilen: `{val} cm`, kabul edilen aralık: `{feat['hard_min']} - {feat['hard_max']} cm`)."
            )
            continue

        # 6. Eğitim veri seti aralığı dışı uyarısı (ekstrapolasyon bilgilendirmesi)
        if val < feat["dataset_min"] or val > feat["dataset_max"]:
            warnings.append(
                f"**{label}** değeri (`{val} cm`) eğitim veri setindeki tipik aralığın "
                f"(`{feat['dataset_min']} - {feat['dataset_max']} cm`) dışındadır; tahmin güvenilirliği düşebilir."
            )

        parsed[key] = val

    return parsed, errors, warnings


# ---------------------------------------------------------------------------
# Oturum Durumu (Session State) Başlatma
# ---------------------------------------------------------------------------
def init_state(metadata: dict) -> None:
    default_example = metadata["sample_examples"]["setosa"]
    for feat in FEATURE_CONFIG:
        sk = feat["state_key"]
        if sk not in st.session_state:
            st.session_state[sk] = str(default_example[feat["key"]])


def set_example(values: dict[str, str | float]) -> None:
    for feat in FEATURE_CONFIG:
        st.session_state[feat["state_key"]] = str(values[feat["key"]])


def clear_inputs() -> None:
    for feat in FEATURE_CONFIG:
        st.session_state[feat["state_key"]] = ""


# ---------------------------------------------------------------------------
# Ana Uygulama Akışı
# ---------------------------------------------------------------------------
def main() -> None:
    model, metadata = load_model_and_metadata()
    init_state(metadata)

    # Özel CSS dokunuşları
    st.markdown(
        """
        <style>
        .result-card {
            padding: 1.4rem 1.6rem;
            border-radius: 12px;
            border-left: 6px solid #1b8a5a;
            background-color: rgba(27, 138, 90, 0.08);
            margin-bottom: 1rem;
        }
        .result-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0.2rem 0 0.4rem 0;
        }
        .result-conf {
            font-size: 1.05rem;
            font-weight: 600;
            opacity: 0.9;
        }
        .small-muted {
            font-size: 0.85rem;
            opacity: 0.75;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Kenar Çubuğu (Sidebar)
    with st.sidebar:
        st.title("🌸 Iris ML Demo")
        st.caption("Yapay Zekaya Giriş — Ödev 2")
        st.divider()
        st.markdown(
            f"""
            **Model Bilgisi**
            - **Veri Seti:** Iris (UCI / scikit-learn)
            - **Örnek Sayısı:** {metadata['n_samples']} ({metadata['n_train']} eğitim / {metadata['n_test']} test)
            - **Özellik Sayısı:** {metadata['n_features']}
            - **Seçilen Model:** `{metadata['best_model_name']}`
            - **Test Doğruluğu:** `%{metadata['model_comparison'][metadata['best_model_name']]['test_accuracy'] * 100:.2f}`
            """
        )
        st.divider()
        st.markdown(
            """
            **Hızlı Test Kılavuzu**
            1. Özellik değerlerini elle girin veya hızlı örnek butonlarını kullanın.
            2. **Tahmin Yap** butonuna tıklayın.
            3. Hata yönetimini test etmek için bir alanı boş bırakın, harf yazın ya da negatif/aşırı büyük sayı girin.
            """
        )

    # Üst Başlık
    st.title("🌸 Iris Çiçek Türü Sınıflandırma Uygulaması")
    st.markdown(
        "Eğitilmiş makine öğrenmesi modeli (**StandardScaler + SVM (RBF)**) kullanılarak "
        "girilen çanak ve taç yaprak ölçülerine göre çiçeğin türünü ve sınıf olasılıklarını tahmin eden interaktif web uygulaması."
    )

    tab_predict, tab_model = st.tabs(["🔍 Tahmin Yap", "📊 Model Performansı ve Veri Seti"])

    # -----------------------------------------------------------------------
    # SEKME 1: İnteraktif Tahmin Arayüzü
    # -----------------------------------------------------------------------
    with tab_predict:
        st.subheader("1. Özellik Değerlerini Giriniz")

        # Hızlı örnek doldurma ve temizleme butonları
        btn_cols = st.columns(5)
        with btn_cols[0]:
            if st.button("🌿 Örnek: Setosa", use_container_width=True):
                set_example(metadata["sample_examples"]["setosa"])
                st.rerun()
        with btn_cols[1]:
            if st.button("💠 Örnek: Versicolor", use_container_width=True):
                set_example(metadata["sample_examples"]["versicolor"])
                st.rerun()
        with btn_cols[2]:
            if st.button("🪻 Örnek: Virginica", use_container_width=True):
                set_example(metadata["sample_examples"]["virginica"])
                st.rerun()
        with btn_cols[3]:
            if st.button("⚠️ Hatalı Girdi Testi", use_container_width=True):
                set_example(
                    {
                        "sepal length (cm)": "-3.2",
                        "sepal width (cm)": "abc",
                        "petal length (cm)": "",
                        "petal width (cm)": "99.5",
                    }
                )
                st.rerun()
        with btn_cols[4]:
            if st.button("🧹 Temizle", use_container_width=True):
                clear_inputs()
                st.rerun()

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        # Kullanıcı girdi formu
        with st.form("prediction_form", clear_on_submit=False):
            col_left, col_right = st.columns(2)
            raw_inputs: dict[str, str] = {}

            for idx, feat in enumerate(FEATURE_CONFIG):
                target_col = col_left if idx % 2 == 0 else col_right
                with target_col:
                    raw_val = st.text_input(
                        label=f"{feat['label']} ({feat['unit']})",
                        key=feat["state_key"],
                        placeholder=feat["placeholder"],
                        help=(
                            f"{feat['help']} "
                            f"Veri seti aralığı: {feat['dataset_min']} - {feat['dataset_max']} {feat['unit']} "
                            f"(Kabul edilen aralık: {feat['hard_min']} - {feat['hard_max']} {feat['unit']})."
                        ),
                    )
                    st.caption(
                        f"Veri seti aralığı: `{feat['dataset_min']} – {feat['dataset_max']} {feat['unit']}`"
                    )
                    raw_inputs[feat["key"]] = raw_val

            submitted = st.form_submit_button(
                "🔮 Tahmin Yap", type="primary", use_container_width=True
            )

        if submitted:
            parsed, errors, warnings = validate_inputs(raw_inputs)

            if errors:
                st.error(
                    "**Girdi doğrulama hatası!** Lütfen aşağıdaki sorunları düzelterek tekrar deneyiniz:\n\n"
                    + "\n".join(f"- {err}" for err in errors)
                )
            else:
                if warnings:
                    st.warning(
                        "**Aralık Dışı Girdi Uyarısı:**\n\n"
                        + "\n".join(f"- {w}" for w in warnings)
                    )

                # Tahmin ve olasılık hesabı
                input_df = pd.DataFrame([parsed], columns=metadata["feature_names"])
                pred_idx = int(model.predict(input_df)[0])
                probs = model.predict_proba(input_df)[0]
                target_names = metadata["target_names"]
                pred_key = target_names[pred_idx]
                pred_info = CLASS_INFO[pred_key]
                confidence_pct = float(probs[pred_idx]) * 100.0

                st.subheader("2. Tahmin Sonucu")

                st.markdown(
                    f"""
                    <div class="result-card" style="border-left-color: {pred_info['badge_color']};">
                        <div class="small-muted">Tahmin Edilen Tür</div>
                        <div class="result-title" style="color: {pred_info['badge_color']};">
                            {pred_info['display']}
                        </div>
                        <div class="result-conf">
                            Model Güven Oranı (Olasılık): %{confidence_pct:.2f}
                        </div>
                        <p style="margin-top: 0.6rem; margin-bottom: 0;">{pred_info['desc']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Sınıf olasılık dağılımı
                res_col1, res_col2 = st.columns([1.1, 1])
                with res_col1:
                    st.markdown("**Sınıf Olasılık Dağılımı**")
                    prob_rows = []
                    for i, cls_key in enumerate(target_names):
                        pct = float(probs[i]) * 100.0
                        cls_label = CLASS_INFO[cls_key]["display"]
                        st.markdown(f"**{cls_label}** — `%{pct:.2f}`")
                        st.progress(min(max(float(probs[i]), 0.0), 1.0))
                        prob_rows.append(
                            {
                                "Sınıf": cls_label,
                                "Olasılık (%)": round(pct, 2),
                            }
                        )

                with res_col2:
                    st.markdown("**Olasılık Grafiği**")
                    chart_df = pd.DataFrame(prob_rows).set_index("Sınıf")
                    st.bar_chart(chart_df, horizontal=True)

                # Girilen değerlerin veri seti ortalamalarıyla karşılaştırması
                with st.expander("📋 Girilen Özelliklerin Veri Seti İstatistikleriyle Karşılaştırması"):
                    comp_rows = []
                    for feat in FEATURE_CONFIG:
                        fkey = feat["key"]
                        stats = metadata["feature_stats"][fkey]
                        comp_rows.append(
                            {
                                "Özellik": feat["label"],
                                "Girilen Değer (cm)": parsed[fkey],
                                "Veri Seti Ort. (cm)": stats["mean"],
                                "Min (cm)": stats["min"],
                                "Max (cm)": stats["max"],
                            }
                        )
                    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # SEKME 2: Model Performansı ve Veri Seti Özeti
    # -----------------------------------------------------------------------
    with tab_model:
        st.subheader("Model Karşılaştırması (5-Katlı Çapraz Doğrulama ve Test Sonuçları)")
        comp_data = []
        for m_name, scores in metadata["model_comparison"].items():
            comp_data.append(
                {
                    "Model": f"⭐ {m_name}" if m_name == metadata["best_model_name"] else m_name,
                    "5-Katlı CV Doğruluğu (%)": round(scores["cv_mean_accuracy"] * 100, 2),
                    "CV Std (±%)": round(scores["cv_std_accuracy"] * 100, 2),
                    "Test Doğruluğu (%)": round(scores["test_accuracy"] * 100, 2),
                    "Test Macro F1 (%)": round(scores["test_macro_f1"] * 100, 2),
                }
            )
        st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Karmaşıklık Matrisi (Test Seti, n=30)")
            labels = [CLASS_INFO[t]["display"] for t in metadata["target_names"]]
            cm_df = pd.DataFrame(
                metadata["confusion_matrix"],
                index=[f"Gerçek: {l}" for l in labels],
                columns=[f"Tahmin: {l}" for l in labels],
            )
            st.dataframe(cm_df, use_container_width=True)

        with c2:
            st.subheader("Veri Seti Özellik İstatistikleri (n=150)")
            stat_rows = []
            for feat in FEATURE_CONFIG:
                st_info = metadata["feature_stats"][feat["key"]]
                stat_rows.append(
                    {
                        "Özellik": feat["label"],
                        "Min": st_info["min"],
                        "Ortalama": st_info["mean"],
                        "Std": st_info["std"],
                        "Max": st_info["max"],
                    }
                )
            st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
