"""
Iris Çiçek Türü Sınıflandırma Web Uygulaması
Yapay Zekaya Giriş - Ödev 2
Streamlit + scikit-learn (SVM RBF Pipeline)
Tema: Pembe & Beyaz Split-Screen Stüdyo Düzeni
"""

from __future__ import annotations

import json
import math
import random

import joblib
import pandas as pd
import streamlit as st

from train_model import ARTIFACTS_DIR, train_and_save

# ---------------------------------------------------------------------------
# Sayfa Yapılandırması (Kenar çubuğu kapalı, geniş iki sütunlu yerleşim)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="İris Türü Sınıflandırma | Yapay Zekaya Giriş",
    page_icon="🌷",
    layout="wide",
    initial_sidebar_state="collapsed",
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
        "color": "#D6336C",
        "soft_bg": "#FFF0F6",
        "desc": "Kısa ve zarif taç yaprakları ile geniş çanak yapraklarıyla diğer iki türden kolayca ayrılır.",
    },
    "versicolor": {
        "display": "Iris Versicolor",
        "turkish": "Alaca Süsen",
        "color": "#C2255C",
        "soft_bg": "#FCEEF5",
        "desc": "Orta ölçekli çanak ve taç yaprak oranlarıyla Setosa ile Virginica arasında dengeli bir yapıdadır.",
    },
    "virginica": {
        "display": "Iris Virginica",
        "turkish": "Virginia Süseni",
        "color": "#9C1954",
        "soft_bg": "#F9E6F0",
        "desc": "Üç tür içinde en uzun ve en geniş taç yaprak ölçülerine sahip iri çiçekli türdür.",
    },
}


# ---------------------------------------------------------------------------
# Pembe & Beyaz Özel CSS
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

        /* Kenar çubuğunu ve Streamlit'in İngilizce üst araç çubuğunu (Deploy, Rerun vb.) gizle */
        section[data-testid="stSidebar"],
        button[data-testid="collapsedControl"],
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        div[data-testid="stStatusWidget"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
            color: #2D1420;
        }

        h1, h2, h3, h4, .brand-font {
            font-family: 'Quicksand', sans-serif !important;
            letter-spacing: -0.01em;
        }

        .stApp {
            background: radial-gradient(circle at top right, #FFE3EE 0%, #FFF8FA 38%, #FFFFFF 100%);
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        /* Üst Yatay Navbar Kartı */
        .top-nav {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            background: #FFFFFF;
            border: 1.5px solid #F7D1E0;
            border-radius: 20px;
            padding: 1.15rem 1.6rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 28px rgba(214, 51, 108, 0.08);
        }
        .nav-left {
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }
        .nav-logo {
            width: 46px;
            height: 46px;
            border-radius: 14px;
            background: linear-gradient(135deg, #FF75A0 0%, #D6336C 100%);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.35rem;
            font-weight: 700;
            box-shadow: 0 6px 14px rgba(214, 51, 108, 0.25);
        }
        .nav-title {
            font-family: 'Quicksand', sans-serif;
            font-size: 1.45rem;
            font-weight: 700;
            color: #2D1420;
            line-height: 1.15;
            margin: 0;
        }
        .nav-subtitle {
            font-size: 0.84rem;
            color: #8A5A6E;
            margin: 0.15rem 0 0 0;
        }
        .nav-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .nav-pill {
            background: #FFF0F6;
            border: 1px solid #F7C6D9;
            color: #B02558;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.36rem 0.8rem;
            border-radius: 999px;
        }

        /* Sekme Görünümü (Tam Yuvarlak Pembe-Beyaz Hap Sekmeler — Streamlit 1.50+ ve 1.68+ uyumlu) */
        div[data-testid="stTabs"] [role="tablist"],
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem !important;
            background: #FFFFFF !important;
            padding: 0.38rem !important;
            border-radius: 999px !important;
            border: 1.5px solid #F7D1E0 !important;
            width: fit-content !important;
            margin-bottom: 1.25rem !important;
            box-shadow: 0 4px 14px rgba(214, 51, 108, 0.06) !important;
        }
        div[data-testid="stTabs"] [role="tablist"]::before,
        div[data-testid="stTabs"] [role="tablist"]::after,
        div[data-testid="stTabs"] [role="tab"]::before,
        div[data-testid="stTabs"] [role="tab"]::after,
        div[data-testid="stTabs"] [role="tablist"] > div:not([role="tab"]),
        .stTabs [data-baseweb="tab-border"],
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
            content: none !important;
            background: transparent !important;
            border: none !important;
        }
        div[data-testid="stTabs"] [role="tab"],
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px !important;
            padding: 0.48rem 1.35rem !important;
            height: auto !important;
            border: none !important;
            background: transparent !important;
            font-weight: 600 !important;
            color: #7D4E62 !important;
            transition: all 0.16s ease !important;
        }
        div[data-testid="stTabs"] [role="tab"]:hover,
        .stTabs [data-baseweb="tab"]:hover {
            background: #FFF0F6 !important;
            color: #B02558 !important;
        }
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #F06595 0%, #D6336C 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(214, 51, 108, 0.24) !important;
        }
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] *,
        .stTabs [aria-selected="true"] * {
            color: #FFFFFF !important;
        }

        /* Sol Panel: Beyaz Form Kartı */
        div[data-testid="stForm"] {
            background: #FFFFFF;
            border: 1.5px solid #F7D1E0;
            border-radius: 20px;
            padding: 1.45rem 1.5rem 1.35rem 1.5rem;
            box-shadow: 0 10px 30px rgba(214, 51, 108, 0.07);
        }

        div[data-testid="stTextInput"] input {
            background-color: #FFF9FB !important;
            border: 1.5px solid #F3C6D8 !important;
            border-radius: 12px !important;
            color: #2D1420 !important;
            font-weight: 500;
            padding: 0.58rem 0.85rem !important;
        }
        div[data-testid="stTextInput"] input:focus {
            border-color: #D6336C !important;
            box-shadow: 0 0 0 3px rgba(214, 51, 108, 0.14) !important;
            background-color: #FFFFFF !important;
        }

        /* Hızlı Örnek ve Pasif Sekme Butonları */
        .stButton > button {
            border-radius: 999px !important;
            border: 1.5px solid #F5C2D7 !important;
            background-color: #FFFFFF !important;
            color: #B02558 !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            padding: 0.42rem 1.05rem !important;
            transition: all 0.16s ease;
        }
        .stButton > button:hover {
            background-color: #FFF0F6 !important;
            border-color: #D6336C !important;
            transform: translateY(-1px);
        }
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #F06595 0%, #D6336C 100%) !important;
            color: #FFFFFF !important;
            border: 1.5px solid #D6336C !important;
            box-shadow: 0 6px 16px rgba(214, 51, 108, 0.24) !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            background: linear-gradient(135deg, #E64980 0%, #C2255C 100%) !important;
            color: #FFFFFF !important;
        }

        /* Ana Pembe Tahmin Butonu */
        div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(135deg, #F06595 0%, #D6336C 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 14px !important;
            padding: 0.72rem 1.3rem !important;
            font-weight: 700 !important;
            font-size: 0.96rem !important;
            box-shadow: 0 8px 20px rgba(214, 51, 108, 0.28);
            transition: all 0.18s ease;
        }
        div[data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(135deg, #E64980 0%, #C2255C 100%) !important;
            transform: translateY(-1px);
        }

        /* Sağ Panel: Sonuç Sahnesi */
        .stage-card {
            background: #FFFFFF;
            border: 1.5px solid #F7D1E0;
            border-radius: 20px;
            padding: 1.6rem 1.7rem;
            box-shadow: 0 10px 30px rgba(214, 51, 108, 0.08);
        }
        .empty-stage {
            background: linear-gradient(160deg, #FFFFFF 0%, #FFF2F7 100%);
            border: 2px dashed #F3B8CF;
            border-radius: 20px;
            padding: 2.6rem 1.8rem;
            text-align: center;
        }
        .empty-stage h3 {
            color: #B02558;
            margin-bottom: 0.5rem;
        }
        .empty-stage p {
            color: #7D4E62;
            font-size: 0.92rem;
            max-width: 400px;
            margin: 0 auto;
            line-height: 1.6;
        }

        .result-header-band {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 1.25rem 1.35rem;
            border-radius: 16px;
            background: linear-gradient(135deg, #FFF0F6 0%, #FFE3EE 100%);
            border: 1px solid #F7C6D9;
            margin-bottom: 1.25rem;
        }
        .result-species {
            font-family: 'Quicksand', sans-serif;
            font-size: 1.85rem;
            font-weight: 700;
            color: #9C1954;
            margin: 0;
            line-height: 1.15;
        }
        .result-tr {
            font-size: 0.88rem;
            color: #8A5A6E;
            margin-top: 0.15rem;
        }
        .conf-circle {
            background: #FFFFFF;
            border: 2px solid #F06595;
            border-radius: 16px;
            padding: 0.55rem 1.05rem;
            text-align: center;
            box-shadow: 0 4px 12px rgba(214, 51, 108, 0.12);
        }
        .conf-label {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #9A647B;
        }
        .conf-value {
            font-family: 'Quicksand', sans-serif;
            font-size: 1.45rem;
            font-weight: 700;
            color: #D6336C;
            line-height: 1.1;
        }

        /* Olasılık Çubukları */
        .section-kicker {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9A647B;
            margin-bottom: 0.75rem;
        }
        .prob-row {
            margin-bottom: 0.85rem;
        }
        .prob-row:last-child {
            margin-bottom: 0;
        }
        .prob-top {
            display: flex;
            justify-content: space-between;
            font-size: 0.89rem;
            font-weight: 600;
            margin-bottom: 0.28rem;
            color: #2D1420;
        }
        .prob-track {
            width: 100%;
            height: 11px;
            background: #FCEBF2;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #F783AC 0%, #D6336C 100%);
        }

        /* Analiz Sekmesi KPI Kartları */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.9rem;
            margin-bottom: 1.3rem;
        }
        @media (max-width: 820px) {
            .kpi-grid { grid-template-columns: repeat(2, 1fr); }
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1.5px solid #F7D1E0;
            border-radius: 16px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 6px 18px rgba(214, 51, 108, 0.05);
        }
        .kpi-k {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #9A647B;
        }
        .kpi-v {
            font-family: 'Quicksand', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: #C2255C;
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
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "active_view" not in st.session_state:
        st.session_state["active_view"] = "predict"


INVALID_SCENARIOS = [
    # 1. Eksik alan: Kullanıcı bir ölçümü girmeyi unutmuş
    {
        "sepal length (cm)": "5.8",
        "sepal width (cm)": "2.9",
        "petal length (cm)": "",
        "petal width (cm)": "1.3",
    },
    # 2. Birim hatası: cm yerine mm yazılmış (örn. 5.1 cm yerine 51)
    {
        "sepal length (cm)": "51",
        "sepal width (cm)": "3.4",
        "petal length (cm)": "1.5",
        "petal width (cm)": "0.2",
    },
    # 3. Yazım / format hatası: Sayının yanına birim metni ("cm") yazılmış
    {
        "sepal length (cm)": "6.3",
        "sepal width (cm)": "3.0 cm",
        "petal length (cm)": "5.2",
        "petal width (cm)": "2.0",
    },
    # 4. Negatif / sıfır değer hatası: Ölçüm sıfır veya eksi girilmiş
    {
        "sepal length (cm)": "5.1",
        "sepal width (cm)": "3.5",
        "petal length (cm)": "1.4",
        "petal width (cm)": "-0.2",
    },
]


def pick_next_sample(pool_key: str, pool: list[dict[str, str | float]]) -> dict[str, str | float]:
    """Aynı butona her tıklandığında bir öncekinden farklı gerçekçi bir örnek seçer."""
    if len(pool) <= 1:
        return pool[0]
    last_key = f"_last_idx_{pool_key}"
    last_idx = st.session_state.get(last_key, -1)
    candidates = [i for i in range(len(pool)) if i != last_idx]
    chosen_idx = random.choice(candidates)
    st.session_state[last_key] = chosen_idx
    return pool[chosen_idx]


def set_example(values: dict[str, str | float]) -> None:
    for feat in FEATURE_CONFIG:
        st.session_state[feat["state_key"]] = str(values[feat["key"]])


def clear_inputs() -> None:
    for feat in FEATURE_CONFIG:
        st.session_state[feat["state_key"]] = ""
    st.session_state["last_result"] = None


# ---------------------------------------------------------------------------
# Ana Uygulama Akışı
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    model, metadata = load_model_and_metadata()
    init_state(metadata)

    best_name = metadata["best_model_name"]
    best_scores = metadata["model_comparison"][best_name]

    # Üst Yatay Navbar (Sidebar yerine)
    st.markdown(
        f'<div class="top-nav">'
        f'<div class="nav-left">'
        f'<div class="nav-logo">🌷</div>'
        f'<div>'
        f'<div class="nav-title">İris Türü Tahmin Uygulaması</div>'
        f'<div class="nav-subtitle">Yapay Zekaya Giriş — Ödev 2 · Etkileşimli Makine Öğrenmesi Arayüzü</div>'
        f'</div>'
        f'</div>'
        f'<div class="nav-pills">'
        f'<span class="nav-pill">Veri Seti: İris ({metadata["n_samples"]} Örnek)</span>'
        f'<span class="nav-pill">Model: {best_name}</span>'
        f'<span class="nav-pill">Test Doğruluğu: %{best_scores["test_accuracy"]*100:.2f}</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Temiz, alt çizgisiz oval pembe-beyaz görünüm seçici
    nav_c1, nav_c2, _ = st.columns([1.25, 1.65, 5.1], gap="small")
    with nav_c1:
        if st.button(
            "Tür Tahmini",
            key="nav_predict",
            type="primary" if st.session_state["active_view"] == "predict" else "secondary",
            width="stretch",
        ):
            st.session_state["active_view"] = "predict"
            st.rerun()
    with nav_c2:
        if st.button(
            "Model ve Veri Analizi",
            key="nav_analytics",
            type="primary" if st.session_state["active_view"] == "analytics" else "secondary",
            width="stretch",
        ):
            st.session_state["active_view"] = "analytics"
            st.rerun()

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # GÖRÜNÜM 1: İki Sütunlu Yan Yana Stüdyo Yerleşimi (Sol: Girdi, Sağ: Sonuç)
    # -----------------------------------------------------------------------
    if st.session_state["active_view"] == "predict":
        left_col, right_col = st.columns([1, 1.15], gap="large")

        with left_col:
            # Hızlı örnek çipleri (2 satırlı kompakt düzen)
            st.markdown('<div class="section-kicker">Hızlı Test Örnekleri</div>', unsafe_allow_html=True)
            sample_pools = metadata.get("sample_pools") or {
                k: [v] for k, v in metadata["sample_examples"].items()
            }
            r1 = st.columns(3)
            with r1[0]:
                if st.button("Setosa", width="stretch"):
                    set_example(pick_next_sample("setosa", sample_pools["setosa"]))
                    st.rerun()
            with r1[1]:
                if st.button("Versicolor", width="stretch"):
                    set_example(pick_next_sample("versicolor", sample_pools["versicolor"]))
                    st.rerun()
            with r1[2]:
                if st.button("Virginica", width="stretch"):
                    set_example(pick_next_sample("virginica", sample_pools["virginica"]))
                    st.rerun()

            r2 = st.columns(2)
            with r2[0]:
                if st.button("Hatalı Girdi Dene", width="stretch"):
                    set_example(pick_next_sample("invalid", INVALID_SCENARIOS))
                    st.rerun()
            with r2[1]:
                if st.button("Alanları Temizle", width="stretch"):
                    clear_inputs()
                    st.rerun()

            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

            # Dikey tek sütunlu ferah girdi formu
            with st.form("prediction_form", clear_on_submit=False):
                st.markdown('<div class="section-kicker">Çiçek Ölçümleri (cm)</div>', unsafe_allow_html=True)
                raw_inputs: dict[str, str] = {}

                for feat in FEATURE_CONFIG:
                    raw_val = st.text_input(
                        label=f"{feat['label']} ({feat['unit']})",
                        key=feat["state_key"],
                        placeholder=feat["placeholder"],
                        help=(
                            f"{feat['help']} "
                            f"Veri seti aralığı: {feat['dataset_min']}–{feat['dataset_max']} cm "
                            f"(Kabul edilen sınır: {feat['hard_min']}–{feat['hard_max']} cm)."
                        ),
                    )
                    st.caption(f"Tipik aralık: `{feat['dataset_min']} – {feat['dataset_max']} cm`")
                    raw_inputs[feat["key"]] = raw_val

                st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
                submitted = st.form_submit_button("Türü Tahmin Et", type="primary", width="stretch")

        # Sağ Sütun: Canlı Sonuç Sahnesi
        with right_col:
            st.markdown('<div class="section-kicker">Tahmin Sonucu ve Olasılık Analizi</div>', unsafe_allow_html=True)

            if submitted:
                parsed, errors, warnings = validate_inputs(raw_inputs)
                if errors:
                    st.session_state["last_result"] = {"errors": errors}
                else:
                    input_df = pd.DataFrame([parsed], columns=metadata["feature_names"])
                    pred_idx = int(model.predict(input_df)[0])
                    probs = [float(p) for p in model.predict_proba(input_df)[0]]
                    st.session_state["last_result"] = {
                        "errors": [],
                        "warnings": warnings,
                        "parsed": parsed,
                        "pred_idx": pred_idx,
                        "probs": probs,
                    }

            res = st.session_state.get("last_result")

            if res is None:
                st.markdown(
                    '<div class="empty-stage">'
                    '<div style="font-size:2.3rem; margin-bottom:0.5rem;">🌷</div>'
                    '<h3>Tahmin İçin Hazır</h3>'
                    '<p>Soldaki dört ölçüm alanını doldurup <strong>Türü Tahmin Et</strong> butonuna tıkladığınızda '
                    'sınıf tahmini, güven yüzdesi ve tüm türlere ait olasılık dağılımı burada anlık olarak görüntülenecektir.</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            elif res.get("errors"):
                st.error(
                    "**Girdi doğrulama hatası!** Lütfen aşağıdaki sorunları düzelterek tekrar deneyiniz:\n\n"
                    + "\n".join(f"- {err}" for err in res["errors"])
                )
            else:
                if res.get("warnings"):
                    st.warning(
                        "**Aralık Dışı Girdi Uyarısı:**\n\n"
                        + "\n".join(f"- {w}" for w in res["warnings"])
                    )

                target_names = metadata["target_names"]
                pred_key = target_names[res["pred_idx"]]
                pred_info = CLASS_INFO[pred_key]
                probs = res["probs"]
                conf_pct = probs[res["pred_idx"]] * 100.0

                bars_html = []
                for i, cls_key in enumerate(target_names):
                    pct = probs[i] * 100.0
                    cinfo = CLASS_INFO[cls_key]
                    bars_html.append(
                        f'<div class="prob-row">'
                        f'<div class="prob-top">'
                        f'<span>{cinfo["display"]} <span style="color:#8A5A6E; font-weight:400;">({cinfo["turkish"]})</span></span>'
                        f'<span style="color:{cinfo["color"]};">%{pct:.2f}</span>'
                        f'</div>'
                        f'<div class="prob-track">'
                        f'<div class="prob-fill" style="width:{max(pct, 1.2):.2f}%;"></div>'
                        f'</div>'
                        f'</div>'
                    )

                st.markdown(
                    f'<div class="stage-card">'
                    f'<div class="result-header-band">'
                    f'<div>'
                    f'<div class="section-kicker" style="margin-bottom:0.2rem;">Tahmin Edilen Sınıf</div>'
                    f'<div class="result-species">{pred_info["display"]}</div>'
                    f'<div class="result-tr">{pred_info["turkish"]}</div>'
                    f'</div>'
                    f'<div class="conf-circle">'
                    f'<div class="conf-label">Güven Oranı</div>'
                    f'<div class="conf-value">%{conf_pct:.2f}</div>'
                    f'</div>'
                    f'</div>'
                    f'<p style="font-size:0.92rem; color:#5A3445; line-height:1.58; margin-bottom:1.25rem;">'
                    f'{pred_info["desc"]}'
                    f'</p>'
                    f'<div class="section-kicker">Tüm Sınıflar İçin Olasılık Dağılımı</div>'
                    f'{"".join(bars_html)}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                with st.expander("Girilen Değerler ve Veri Seti Karşılaştırması"):
                    comp_rows = []
                    for feat in FEATURE_CONFIG:
                        fkey = feat["key"]
                        stats = metadata["feature_stats"][fkey]
                        comp_rows.append(
                            {
                                "Özellik": feat["label"],
                                "Girilen Değer (cm)": res["parsed"][fkey],
                                "Ortalama (cm)": stats["mean"],
                                "En Küçük (cm)": stats["min"],
                                "En Büyük (cm)": stats["max"],
                            }
                        )
                    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # GÖRÜNÜM 2: Model Performansı ve Veri Seti Analizi
    # -----------------------------------------------------------------------
    else:
        st.markdown(
            f'<div class="kpi-grid">'
            f'<div class="kpi-card"><div class="kpi-k">Seçilen Model</div><div class="kpi-v">{best_name}</div></div>'
            f'<div class="kpi-card"><div class="kpi-k">Test Doğruluğu</div><div class="kpi-v">%{best_scores["test_accuracy"]*100:.2f}</div></div>'
            f'<div class="kpi-card"><div class="kpi-k">5-Katlı Çapraz Doğrulama</div><div class="kpi-v">%{best_scores["cv_mean_accuracy"]*100:.2f}</div></div>'
            f'<div class="kpi-card"><div class="kpi-k">Makro F1 Skoru</div><div class="kpi-v">%{best_scores["test_macro_f1"]*100:.2f}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("#### Algoritma Karşılaştırması")
        comp_data = []
        for m_name, scores in metadata["model_comparison"].items():
            comp_data.append(
                {
                    "Model": f"★ {m_name}" if m_name == best_name else m_name,
                    "5-Katlı Çapraz Doğrulama (%)": round(scores["cv_mean_accuracy"] * 100, 2),
                    "Standart Sapma (±%)": round(scores["cv_std_accuracy"] * 100, 2),
                    "Test Doğruluğu (%)": round(scores["test_accuracy"] * 100, 2),
                    "Makro F1 Skoru (%)": round(scores["test_macro_f1"] * 100, 2),
                }
            )
        st.dataframe(pd.DataFrame(comp_data), width="stretch", hide_index=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("#### Karmaşıklık Matrisi (Test Seti, 30 Örnek)")
            short_labels = {"setosa": "Setosa", "versicolor": "Versicolor", "virginica": "Virginica"}
            labels = [short_labels[t] for t in metadata["target_names"]]
            cm_df = pd.DataFrame(
                metadata["confusion_matrix"],
                index=[f"Gerçek: {l}" for l in labels],
                columns=[f"Tahmin: {l}" for l in labels],
            )
            st.dataframe(cm_df, width="stretch")

        with c2:
            st.markdown("#### Veri Seti Özellik İstatistikleri (150 Örnek)")
            stat_rows = []
            for feat in FEATURE_CONFIG:
                st_info = metadata["feature_stats"][feat["key"]]
                stat_rows.append(
                    {
                        "Özellik": feat["label"],
                        "En Küçük": st_info["min"],
                        "Ortalama": st_info["mean"],
                        "Std. Sapma": st_info["std"],
                        "En Büyük": st_info["max"],
                    }
                )
            st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
