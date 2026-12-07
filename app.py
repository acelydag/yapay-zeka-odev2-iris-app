"""
Iris Çiçek Türü Sınıflandırma Web Uygulaması
Yapay Zekaya Giriş - Ödev 2
Streamlit + scikit-learn (SVM RBF Pipeline)
Tema: Botanik Herbaryum (Sıcak Fildişi, Orman Yeşili & Serif Tipografi)
"""

from __future__ import annotations

import json
import math

import joblib
import pandas as pd
import streamlit as st

from train_model import ARTIFACTS_DIR, train_and_save

# ---------------------------------------------------------------------------
# Sayfa Yapılandırması
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Iris Herbaryum | Tür Sınıflandırma",
    page_icon="🌿",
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
        "label": "Çanak Yaprak Uzunluğu",
        "sublabel": "Sepal Length",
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
        "label": "Çanak Yaprak Genişliği",
        "sublabel": "Sepal Width",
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
        "label": "Taç Yaprak Uzunluğu",
        "sublabel": "Petal Length",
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
        "label": "Taç Yaprak Genişliği",
        "sublabel": "Petal Width",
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
        "turkish": "Kuzey Süseni",
        "color": "#2D6A4F",
        "soft_bg": "#E9F3EE",
        "desc": "Kısa ve dar taç yaprakları ile geniş çanak yapraklarıyla diğer iki türden net biçimde ayrılır.",
    },
    "versicolor": {
        "display": "Iris Versicolor",
        "turkish": "Alaca Süsen",
        "color": "#3D5A80",
        "soft_bg": "#EBF0F6",
        "desc": "Orta ölçekli çanak ve taç yaprak oranlarıyla Setosa ile Virginica arasında geçiş formu sergiler.",
    },
    "virginica": {
        "display": "Iris Virginica",
        "turkish": "Virginia Süseni",
        "color": "#7B3E6B",
        "soft_bg": "#F4EAF1",
        "desc": "Üç tür içinde en uzun ve en geniş taç yaprak ölçülerine sahip iri çiçekli türdür.",
    },
}


# ---------------------------------------------------------------------------
# Özel Botanik Herbaryum Teması (CSS)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: #1F2922;
        }

        h1, h2, h3, .editorial-title {
            font-family: 'Fraunces', Georgia, serif !important;
            letter-spacing: -0.02em;
        }

        /* Üst boşluk ve ana container */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1120px;
        }

        /* Sidebar tasarımı */
        section[data-testid="stSidebar"] {
            background-color: #EFE9DC;
            border-right: 1px solid #DDD4C2;
        }

        .sidebar-brand {
            padding: 1rem 1.1rem;
            background: #234732;
            color: #FAF7F0;
            border-radius: 14px;
            margin-bottom: 1rem;
        }
        .sidebar-brand h2 {
            color: #FAF7F0 !important;
            font-size: 1.35rem;
            margin: 0 0 0.25rem 0;
        }
        .sidebar-brand p {
            color: #D6E3D9;
            font-size: 0.82rem;
            margin: 0;
        }

        .sidebar-card {
            background: #FAF7F0;
            border: 1px solid #DDD4C2;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.85rem;
        }
        .sidebar-card-title {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #5C6B5E;
            margin-bottom: 0.5rem;
        }
        .sidebar-kv {
            display: flex;
            justify-content: space-between;
            font-size: 0.86rem;
            padding: 0.28rem 0;
            border-bottom: 1px dashed #E4DDD0;
        }
        .sidebar-kv:last-child {
            border-bottom: none;
        }
        .sidebar-kv strong {
            color: #234732;
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(125deg, #1E3F2B 0%, #2D5A3D 60%, #447254 100%);
            color: #FAF7F0;
            padding: 1.85rem 2.1rem;
            border-radius: 18px;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 28px rgba(30, 63, 43, 0.14);
        }
        .hero-eyebrow {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            background: rgba(250, 247, 240, 0.16);
            color: #E7F0E9;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
        }
        .hero-banner h1 {
            color: #FAF7F0 !important;
            font-size: 2.05rem;
            line-height: 1.18;
            margin: 0 0 0.5rem 0;
        }
        .hero-banner p {
            color: #DCE8DF;
            font-size: 0.96rem;
            margin: 0;
            max-width: 720px;
            line-height: 1.55;
        }

        /* Sekmeler (Tabs) */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: #EFE9DC;
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid #DDD4C2;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 0.5rem 1.15rem;
            font-weight: 600;
            color: #4A5A4E;
        }
        .stTabs [aria-selected="true"] {
            background: #FAF7F0 !important;
            color: #1E3F2B !important;
            box-shadow: 0 2px 6px rgba(31, 41, 34, 0.08);
        }

        /* Form ve input kutuları */
        div[data-testid="stForm"] {
            background: #FFFFFF;
            border: 1px solid #E2DACA;
            border-radius: 16px;
            padding: 1.4rem 1.5rem 1.25rem 1.5rem;
            box-shadow: 0 4px 16px rgba(31, 41, 34, 0.04);
        }

        div[data-testid="stTextInput"] input {
            background-color: #FAF7F0 !important;
            border: 1.5px solid #D8CFBE !important;
            border-radius: 10px !important;
            color: #1F2922 !important;
            font-weight: 500;
            padding: 0.55rem 0.8rem !important;
        }
        div[data-testid="stTextInput"] input:focus {
            border-color: #2D5A3D !important;
            box-shadow: 0 0 0 3px rgba(45, 90, 61, 0.14) !important;
            background-color: #FFFFFF !important;
        }

        /* Butonlar */
        .stButton > button {
            border-radius: 10px !important;
            border: 1px solid #D5CCB8 !important;
            background-color: #FFFFFF !important;
            color: #234732 !important;
            font-weight: 600 !important;
            transition: all 0.16s ease;
        }
        .stButton > button:hover {
            border-color: #2D5A3D !important;
            background-color: #F2F7F3 !important;
            transform: translateY(-1px);
        }

        button[kind="primaryFormSubmit"], div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(135deg, #234732 0%, #2D5A3D 100%) !important;
            color: #FAF7F0 !important;
            border: none !important;
            border-radius: 11px !important;
            padding: 0.65rem 1.2rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.01em;
            box-shadow: 0 6px 16px rgba(35, 71, 50, 0.22);
        }
        div[data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(135deg, #1B3827 0%, #264E35 100%) !important;
            transform: translateY(-1px);
        }

        /* Sonuç Kartı */
        .specimen-card {
            background: #FFFFFF;
            border: 1px solid #E2DACA;
            border-radius: 16px;
            padding: 1.5rem 1.7rem;
            box-shadow: 0 8px 24px rgba(31, 41, 34, 0.06);
            margin-top: 0.5rem;
            margin-bottom: 1.2rem;
        }
        .specimen-badge {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .specimen-name {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 2rem;
            font-weight: 700;
            line-height: 1.15;
            margin: 0;
        }
        .specimen-sub {
            font-size: 0.92rem;
            color: #5C6B5E;
            margin: 0.2rem 0 0.8rem 0;
        }
        .specimen-conf-pill {
            display: inline-flex;
            align-items: baseline;
            gap: 0.45rem;
            padding: 0.45rem 0.95rem;
            border-radius: 10px;
            font-weight: 700;
            font-size: 0.95rem;
        }

        /* Özel Olasılık Çubukları */
        .prob-card {
            background: #FFFFFF;
            border: 1px solid #E2DACA;
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
        }
        .prob-row {
            margin-bottom: 0.9rem;
        }
        .prob-row:last-child {
            margin-bottom: 0;
        }
        .prob-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.9rem;
            font-weight: 600;
            margin-bottom: 0.3rem;
        }
        .prob-track {
            width: 100%;
            height: 11px;
            background: #EFE9DC;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.4s ease;
        }

        /* Metrik kutuları */
        .kpi-strip {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.9rem;
            margin-bottom: 1.2rem;
        }
        .kpi-box {
            background: #FFFFFF;
            border: 1px solid #E2DACA;
            border-radius: 14px;
            padding: 1rem 1.2rem;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #5C6B5E;
        }
        .kpi-val {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.65rem;
            font-weight: 700;
            color: #234732;
            margin-top: 0.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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
        dummy = pd.DataFrame(
            [[5.1, 3.5, 1.4, 0.2]], columns=metadata["feature_names"]
        )
        _ = model.predict_proba(dummy)
        return model, metadata
    except Exception:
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

        if raw_val == "":
            errors.append(f"**{label}** alanı boş bırakılamaz. Lütfen bir sayısal değer giriniz.")
            continue

        normalized = raw_val.replace(",", ".")

        try:
            val = float(normalized)
        except ValueError:
            errors.append(
                f"**{label}** alanı için geçerli bir sayı giriniz (girilen: `{raw_val}`). "
                "Harf veya özel karakter kullanılamaz."
            )
            continue

        if math.isnan(val) or math.isinf(val):
            errors.append(f"**{label}** alanı geçersiz bir sayısal değer (`{raw_val}`) içeriyor.")
            continue

        if val <= 0:
            errors.append(
                f"**{label}** 0'dan büyük pozitif bir değer olmalıdır (girilen: `{val} cm`)."
            )
            continue

        if val < feat["hard_min"] or val > feat["hard_max"]:
            errors.append(
                f"**{label}** değeri gerçekçi botanik sınırların dışında "
                f"(girilen: `{val} cm`, kabul edilen aralık: `{feat['hard_min']} - {feat['hard_max']} cm`)."
            )
            continue

        if val < feat["dataset_min"] or val > feat["dataset_max"]:
            warnings.append(
                f"**{label}** değeri (`{val} cm`) eğitim veri setindeki tipik aralığın "
                f"(`{feat['dataset_min']} - {feat['dataset_max']} cm`) dışındadır; tahmin güvenilirliği düşebilir."
            )

        parsed[key] = val

    return parsed, errors, warnings


# ---------------------------------------------------------------------------
# Oturum Durumu (Session State)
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
    inject_custom_css()
    model, metadata = load_model_and_metadata()
    init_state(metadata)

    best_name = metadata["best_model_name"]
    best_scores = metadata["model_comparison"][best_name]

    # Kenar Çubuğu (Sidebar)
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>Iris Herbaryum</h2>
                <p>Yapay Zekaya Giriş — Ödev 2</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">Model Özeti</div>
                <div class="sidebar-kv"><span>Veri Seti</span><strong>UCI / Iris</strong></div>
                <div class="sidebar-kv"><span>Toplam Örnek</span><strong>{metadata['n_samples']} kayıt</strong></div>
                <div class="sidebar-kv"><span>Özellik Sayısı</span><strong>{metadata['n_features']} ölçüm</strong></div>
                <div class="sidebar-kv"><span>Aktif Model</span><strong>{best_name}</strong></div>
                <div class="sidebar-kv"><span>Test Doğruluğu</span><strong>%{best_scores['test_accuracy']*100:.2f}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="sidebar-card">
                <div class="sidebar-card-title">Kullanım Notları</div>
                <div style="font-size: 0.84rem; color: #3D4A40; line-height: 1.55;">
                    1. Dört morfolojik ölçümü elle girin veya hızlı örnek kartlarını kullanın.<br>
                    2. Ondalık ayırıcı olarak nokta (<code>.</code>) veya virgül (<code>,</code>) kullanabilirsiniz.<br>
                    3. Boş, metinsel, negatif ya da aşırı uç değerlerde sistem otomatik hata uyarısı üretir.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Üst Hero Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Botanik Sınıflandırma · Makine Öğrenmesi Demosu</div>
            <h1>Iris Çiçek Türü Sınıflandırma</h1>
            <p>
                Çanak ve taç yaprak ölçümlerini girerek eğitilmiş <strong>StandardScaler + SVM (RBF)</strong>
                modeli ile çiçeğin türünü ve her bir sınıf için olasılık dağılımını anlık olarak analiz edin.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_model = st.tabs(["Tür Tahmini", "Model Performansı ve Veri Seti"])

    # -----------------------------------------------------------------------
    # SEKME 1: İnteraktif Tahmin Arayüzü
    # -----------------------------------------------------------------------
    with tab_predict:
        st.markdown("#### Hızlı Örnek Seçimi")
        btn_cols = st.columns(5)
        with btn_cols[0]:
            if st.button("Örnek: Setosa", width="stretch"):
                set_example(metadata["sample_examples"]["setosa"])
                st.rerun()
        with btn_cols[1]:
            if st.button("Örnek: Versicolor", width="stretch"):
                set_example(metadata["sample_examples"]["versicolor"])
                st.rerun()
        with btn_cols[2]:
            if st.button("Örnek: Virginica", width="stretch"):
                set_example(metadata["sample_examples"]["virginica"])
                st.rerun()
        with btn_cols[3]:
            if st.button("Hatalı Girdi Testi", width="stretch"):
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
            if st.button("Alanları Temizle", width="stretch"):
                clear_inputs()
                st.rerun()

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        with st.form("prediction_form", clear_on_submit=False):
            st.markdown("#### Morfolojik Ölçümler (cm)")
            col_left, col_right = st.columns(2, gap="large")
            raw_inputs: dict[str, str] = {}

            for idx, feat in enumerate(FEATURE_CONFIG):
                target_col = col_left if idx % 2 == 0 else col_right
                with target_col:
                    raw_val = st.text_input(
                        label=f"{feat['label']} ({feat['sublabel']}, {feat['unit']})",
                        key=feat["state_key"],
                        placeholder=feat["placeholder"],
                        help=(
                            f"{feat['help']} "
                            f"Tipik aralık: {feat['dataset_min']} - {feat['dataset_max']} {feat['unit']} "
                            f"(Kabul edilen sınır: {feat['hard_min']} - {feat['hard_max']} {feat['unit']})."
                        ),
                    )
                    st.caption(
                        f"Veri seti aralığı: `{feat['dataset_min']} – {feat['dataset_max']} {feat['unit']}`"
                    )
                    raw_inputs[feat["key"]] = raw_val

            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Türü Tahmin Et", type="primary", width="stretch")

        if submitted:
            parsed, errors, warnings = validate_inputs(raw_inputs)

            if errors:
                st.error(
                    "**Girdi doğrulama hatası:** Lütfen aşağıdaki alanları kontrol ederek tekrar deneyiniz:\n\n"
                    + "\n".join(f"- {err}" for err in errors)
                )
            else:
                if warnings:
                    st.warning(
                        "**Aralık Dışı Girdi Uyarısı:**\n\n"
                        + "\n".join(f"- {w}" for w in warnings)
                    )

                input_df = pd.DataFrame([parsed], columns=metadata["feature_names"])
                pred_idx = int(model.predict(input_df)[0])
                probs = model.predict_proba(input_df)[0]
                target_names = metadata["target_names"]
                pred_key = target_names[pred_idx]
                pred_info = CLASS_INFO[pred_key]
                confidence_pct = float(probs[pred_idx]) * 100.0

                st.markdown("#### Tahmin Sonucu")

                res_col1, res_col2 = st.columns([1.15, 1], gap="large")

                with res_col1:
                    st.markdown(
                        f"""
                        <div class="specimen-card" style="border-top: 5px solid {pred_info['color']};">
                            <div class="specimen-badge" style="background:{pred_info['soft_bg']}; color:{pred_info['color']};">
                                En Olası Tür
                            </div>
                            <div class="specimen-name" style="color:{pred_info['color']};">
                                {pred_info['display']}
                            </div>
                            <div class="specimen-sub">{pred_info['turkish']}</div>
                            <div class="specimen-conf-pill" style="background:{pred_info['soft_bg']}; color:{pred_info['color']};">
                                Güven Oranı: %{confidence_pct:.2f}
                            </div>
                            <p style="margin-top: 0.9rem; margin-bottom: 0; font-size: 0.92rem; color: #3A473D; line-height: 1.55;">
                                {pred_info['desc']}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with res_col2:
                    bars_html = ['<div class="prob-card"><div class="sidebar-card-title" style="margin-bottom:0.8rem;">Sınıf Olasılık Dağılımı</div>']
                    for i, cls_key in enumerate(target_names):
                        pct = float(probs[i]) * 100.0
                        cinfo = CLASS_INFO[cls_key]
                        bars_html.append(
                            f"""
                            <div class="prob-row">
                                <div class="prob-header">
                                    <span>{cinfo['display']} <span style="color:#6E7C70; font-weight:400;">({cinfo['turkish']})</span></span>
                                    <span style="color:{cinfo['color']};">%{pct:.2f}</span>
                                </div>
                                <div class="prob-track">
                                    <div class="prob-fill" style="width:{max(pct, 1.0):.2f}%; background:{cinfo['color']};"></div>
                                </div>
                            </div>
                            """
                        )
                    bars_html.append("</div>")
                    st.markdown("".join(bars_html), unsafe_allow_html=True)

                with st.expander("Girilen Ölçümlerin Veri Seti İstatistikleriyle Karşılaştırması"):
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
                    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # SEKME 2: Model Performansı ve Veri Seti Özeti
    # -----------------------------------------------------------------------
    with tab_model:
        st.markdown(
            f"""
            <div class="kpi-strip">
                <div class="kpi-box">
                    <div class="kpi-label">Seçilen Model</div>
                    <div class="kpi-val">{best_name}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Test Doğruluğu (n=30)</div>
                    <div class="kpi-val">%{best_scores['test_accuracy']*100:.2f}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">5-Katlı Çapraz Doğrulama</div>
                    <div class="kpi-val">%{best_scores['cv_mean_accuracy']*100:.2f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Model Karşılaştırması")
        comp_data = []
        for m_name, scores in metadata["model_comparison"].items():
            comp_data.append(
                {
                    "Model": f"★ {m_name}" if m_name == best_name else m_name,
                    "5-Katlı CV Doğruluğu (%)": round(scores["cv_mean_accuracy"] * 100, 2),
                    "CV Std (±%)": round(scores["cv_std_accuracy"] * 100, 2),
                    "Test Doğruluğu (%)": round(scores["test_accuracy"] * 100, 2),
                    "Test Macro F1 (%)": round(scores["test_macro_f1"] * 100, 2),
                }
            )
        st.dataframe(pd.DataFrame(comp_data), width="stretch", hide_index=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("#### Karmaşıklık Matrisi (Test Seti)")
            labels = [CLASS_INFO[t]["display"] for t in metadata["target_names"]]
            cm_df = pd.DataFrame(
                metadata["confusion_matrix"],
                index=[f"Gerçek: {l}" for l in labels],
                columns=[f"Tahmin: {l}" for l in labels],
            )
            st.dataframe(cm_df, width="stretch")

        with c2:
            st.markdown("#### Veri Seti Özellik İstatistikleri (n=150)")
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
            st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
