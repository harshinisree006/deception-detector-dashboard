import io
import pickle
from pathlib import Path
from typing import Dict
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = BASE_DIR / "data"


DECEPTIVE_OPINION_URL = (
    "https://raw.githubusercontent.com/shubham5351/"
    "Fake-Review-Detection-/main/deceptive-opinion.csv"
)
FAKE_REAL_NEWS_URL = (
    "https://raw.githubusercontent.com/lutzhamel/fake-news/"
    "master/data/fake_or_real_news.csv"
)


@st.cache_resource
def load_pipelines():
    """
    Load trained pipelines if they exist. Returns an empty dict if none found.
    """
    models: Dict[str, object] = {}

    logreg_path = MODELS_DIR / "logreg_pipeline.pkl"
    rf_path = MODELS_DIR / "rf_pipeline.pkl"

    if logreg_path.exists():
        try:
            with open(logreg_path, "rb") as f:
                models["Logistic Regression"] = pickle.load(f)
        except Exception:
            # Old/invalid pickle; ignore and require retrain
            pass
    if rf_path.exists():
        try:
            with open(rf_path, "rb") as f:
                models["Random Forest"] = pickle.load(f)
        except Exception:
            # Old/invalid pickle; ignore and require retrain
            pass

    return models


def auto_setup_and_train():
    """
    Download datasets and train models from inside the app.
    """
    import train_model

    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    ASSETS_DIR.mkdir(exist_ok=True)

    # If any previous pickles exist (possibly created with non-pickleable lambdas),
    # remove them so we don't accidentally load corrupted/old artifacts.
    for p in [
        MODELS_DIR / "logreg_pipeline.pkl",
        MODELS_DIR / "rf_pipeline.pkl",
    ]:
        try:
            if p.exists():
                p.unlink()
        except Exception:
            # If deletion fails, training will overwrite anyway.
            pass

    with st.spinner("Downloading datasets (hotel reviews, fake vs real news)..."):
        deceptive_path = DATA_DIR / "deceptive_opinion.csv"
        news_path = DATA_DIR / "fake_vs_real_reviews.csv"

        try:
            urllib.request.urlretrieve(DECEPTIVE_OPINION_URL, deceptive_path)
            urllib.request.urlretrieve(FAKE_REAL_NEWS_URL, news_path)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to download datasets: {exc}")
            return

    with st.spinner("Training models on downloaded datasets. This can take a few minutes..."):
        try:
            train_model.main()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Training failed: {exc}")
            return

    st.success("Training complete! Models and word cloud are ready.")
    # Clear cached models and reload on next run
    load_pipelines.clear()
    # Streamlit rerun API differs across versions
    try:
        st.rerun()
    except Exception:
        try:
            st.experimental_rerun()
        except Exception:
            st.info("Please refresh the page to load the trained models.")
            return


def compute_linguistic_snapshot(models: Dict[str, object], text: str) -> Dict[str, float]:
    """
    Use the preprocessor inside any one pipeline to extract the
    handcrafted linguistic features for visualization.
    """
    # Grab any model's preprocessor (they share the same structure)
    pipe = next(iter(models.values()))
    pre = pipe.named_steps["preprocess"]
    ling = pre.transformers_[1][1]  # ("ling", FunctionTransformer, ["text"])
    feature_matrix = ling.transform(pd.DataFrame({"text": [text]}))

    # Keep feature names aligned with train_model.py's build_linguistic_features
    feature_names = [
        "Length (words)",
        "Unique words",
        "Avg word length",
        "Emotional count",
        "Emotional ratio",
        "Pronoun count",
        "Pronoun ratio",
        "Exaggeration count",
        "Exaggeration ratio",
        "Stopword ratio",
        "Sentiment polarity",
    ]

    values = feature_matrix[0].tolist()
    return dict(zip(feature_names, values))


def parse_chat_text(raw: str) -> pd.DataFrame:
    """
    Parse exported chat logs (WhatsApp-style or generic) into a DataFrame.

    Tries to handle lines like:
      "12/03/2026, 10:15 pm - Name: message"
    Falls back to "Name: message" or plain lines as individual messages.
    """
    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue

        ts = ""
        sender = "Unknown"
        text = ""

        # WhatsApp-style with date/time prefix
        if " - " in line and "," in line.split(" - ", 1)[0]:
            try:
                ts_part, rest = line.split(" - ", 1)
                ts = ts_part.strip()
            except ValueError:
                rest = line
        else:
            rest = line

        if ":" in rest:
            sender_part, msg = rest.split(":", 1)
            sender = sender_part.strip() or "Unknown"
            text = msg.strip()
        else:
            text = rest.strip()

        if not text:
            continue

        rows.append(
            {
                "timestamp": ts,
                "sender": sender,
                "text": text,
            }
        )

    if not rows:
        return pd.DataFrame(columns=["timestamp", "sender", "text"])
    return pd.DataFrame(rows)


def main():
    st.set_page_config(
        page_title="Lie vs Truth Detector",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .main {
            background: linear-gradient(135deg, #07041E 0%, #111827 40%, #020617 100%);
            color: #E5E7EB;
        }
        /* Ambient animated glow */
        .main:before {
            content: "";
            position: fixed;
            inset: -40vmax;
            background:
              radial-gradient(circle at 20% 20%, rgba(56,189,248,0.15), transparent 55%),
              radial-gradient(circle at 80% 30%, rgba(168,85,247,0.14), transparent 60%),
              radial-gradient(circle at 60% 80%, rgba(236,72,153,0.10), transparent 65%);
            filter: blur(40px);
            animation: floatGlow 10s ease-in-out infinite;
            pointer-events: none;
            z-index: 0;
        }
        /* Cyber grid overlay */
        .main:after {
            content: "";
            position: fixed;
            inset: 0;
            background-image:
              linear-gradient(rgba(56,189,248,0.06) 1px, transparent 1px),
              linear-gradient(90deg, rgba(56,189,248,0.05) 1px, transparent 1px);
            background-size: 44px 44px;
            opacity: 0.55;
            pointer-events: none;
            z-index: 0;
            transform: translate3d(0,0,0);
            animation: gridMove 12s linear infinite;
            mask-image: radial-gradient(circle at 50% 30%, rgba(0,0,0,1) 0%, rgba(0,0,0,0.35) 55%, rgba(0,0,0,0) 78%);
        }
        @keyframes gridMove {
            0% { background-position: 0 0, 0 0; }
            100% { background-position: 220px 220px, 220px 220px; }
        }
        /* Scanlines */
        .scanlines {
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 1;
            background: repeating-linear-gradient(
                to bottom,
                rgba(255,255,255,0.03),
                rgba(255,255,255,0.03) 1px,
                rgba(0,0,0,0) 3px,
                rgba(0,0,0,0) 7px
            );
            opacity: 0.25;
            mix-blend-mode: overlay;
            animation: scanFlicker 6s ease-in-out infinite;
        }
        @keyframes scanFlicker {
            0%, 100% { opacity: 0.18; }
            50% { opacity: 0.30; }
        }
        @keyframes floatGlow {
            0% { transform: translate3d(0,0,0) scale(1); }
            50% { transform: translate3d(1.5%, -1.0%, 0) scale(1.02); }
            100% { transform: translate3d(0,0,0) scale(1); }
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
            position: relative;
            z-index: 2;
        }
        .metric-card {
            padding: 1.25rem 1.5rem;
            border-radius: 1.1rem;
            background: linear-gradient(180deg, rgba(31,41,55,0.72), rgba(2,6,23,0.92));
            box-shadow: 0 18px 45px rgba(15,23,42,0.9);
            border: 1px solid rgba(148,163,184,0.22);
            backdrop-filter: blur(10px);
            transition: transform 220ms ease, box-shadow 220ms ease, border-color 220ms ease;
            position: relative;
            overflow: hidden;
        }
        .metric-card:before {
            content: "";
            position: absolute;
            inset: -2px;
            border-radius: 1.15rem;
            padding: 2px;
            background: linear-gradient(120deg, rgba(56,189,248,0.35), rgba(168,85,247,0.22), rgba(236,72,153,0.20), rgba(34,197,94,0.18));
            -webkit-mask:
              linear-gradient(#000 0 0) content-box,
              linear-gradient(#000 0 0);
            -webkit-mask-composite: xor;
            mask-composite: exclude;
            opacity: 0.55;
            pointer-events: none;
        }
        .metric-card:hover {
            transform: translateY(-4px);
            border-color: rgba(148,163,184,0.35);
            box-shadow: 0 24px 70px rgba(15,23,42,0.95);
        }
        .metric-title {
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: rgba(229,231,235,0.88);
            margin-bottom: 0.6rem;
        }
        .metric-subtitle {
            font-size: 0.85rem;
            color: #9CA3AF;
            margin-top: 0.35rem;
        }
        .meter {
            width: 100%;
            height: 12px;
            border-radius: 999px;
            background: rgba(148,163,184,0.18);
            overflow: hidden;
            border: 1px solid rgba(148,163,184,0.18);
            box-shadow: inset 0 1px 2px rgba(0,0,0,0.45);
            margin-top: 0.8rem;
        }
        .meter > .fill {
            height: 100%;
            width: 0%;
            border-radius: 999px;
            background: linear-gradient(90deg, rgba(255,255,255,0.15), rgba(255,255,255,0.0)),
                        var(--fill-gradient);
            box-shadow: 0 0 18px rgba(56,189,248,0.18);
            animation: fillAnim 900ms ease-out forwards;
        }
        .meter > .fill:after {
            content: "";
            position: relative;
            display: block;
            height: 100%;
            width: 40%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.35), transparent);
            transform: translateX(-120%);
            animation: shimmer 1.6s ease-in-out infinite;
            opacity: 0.55;
        }
        @keyframes fillAnim {
            from { width: 0%; }
            to { width: var(--fill-width); }
        }
        @keyframes shimmer {
            0% { transform: translateX(-120%); }
            60% { transform: translateX(260%); }
            100% { transform: translateX(260%); }
        }
        .metric-value {
            font-size: 2.15rem;
            font-weight: 850;
            line-height: 1.05;
            margin: 0.15rem 0 0.35rem 0;
            letter-spacing: 0.01em;
            color: #E5E7EB;
        }
        .metric-value .badge {
            display: inline-block;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            background: var(--badge-bg);
            border: 1px solid rgba(255,255,255,0.12);
            box-shadow: 0 10px 30px rgba(0,0,0,0.35);
        }
        /* Circular gauges */
        .gauge-row {
            display: flex;
            gap: 1rem;
            align-items: center;
            justify-content: space-between;
            margin-top: 0.55rem;
        }
        .gauge {
            width: 92px;
            height: 92px;
            border-radius: 999px;
            background:
              conic-gradient(from 220deg, var(--gauge-color) var(--gauge-angle), rgba(148,163,184,0.18) 0);
            position: relative;
            box-shadow: 0 18px 45px rgba(2,6,23,0.55);
            border: 1px solid rgba(148,163,184,0.18);
            animation: gaugePop 520ms ease-out both;
        }
        @keyframes gaugePop {
            from { transform: scale(0.96); filter: saturate(0.9); }
            to { transform: scale(1.00); filter: saturate(1.05); }
        }
        .gauge:before {
            content: "";
            position: absolute;
            inset: 10px;
            border-radius: 999px;
            background: linear-gradient(180deg, rgba(2,6,23,0.92), rgba(31,41,55,0.65));
            border: 1px solid rgba(148,163,184,0.18);
            box-shadow: inset 0 1px 2px rgba(0,0,0,0.55);
        }
        .gauge:after {
            content: "";
            position: absolute;
            inset: -12px;
            border-radius: 999px;
            background: radial-gradient(circle, rgba(56,189,248,0.12), transparent 58%);
            filter: blur(6px);
            opacity: 0.65;
            pointer-events: none;
            animation: glowPulse 2.4s ease-in-out infinite;
        }
        @keyframes glowPulse {
            0%,100% { opacity: 0.45; transform: scale(0.98); }
            50% { opacity: 0.85; transform: scale(1.02); }
        }
        .gauge .glabel {
            position: absolute;
            inset: 0;
            display: grid;
            place-items: center;
            font-weight: 850;
            letter-spacing: 0.02em;
            color: #E5E7EB;
            font-size: 0.98rem;
            z-index: 2;
        }

        /* Glitch text reveal */
        .glitch {
            position: relative;
            display: inline-block;
            font-weight: 900;
            letter-spacing: 0.04em;
        }
        .glitch:before, .glitch:after {
            content: attr(data-text);
            position: absolute;
            left: 0;
            top: 0;
            width: 100%;
            overflow: hidden;
            opacity: 0.75;
            clip-path: inset(0 0 0 0);
        }
        .glitch:before {
            transform: translate(1px, 0);
            color: rgba(56,189,248,0.95);
            animation: glitchShift 1.2s infinite linear alternate-reverse;
        }
        .glitch:after {
            transform: translate(-1px, 0);
            color: rgba(236,72,153,0.95);
            animation: glitchShift 0.9s infinite linear alternate-reverse;
        }
        @keyframes glitchShift {
            0% { clip-path: inset(0 0 85% 0); }
            10% { clip-path: inset(15% 0 70% 0); }
            20% { clip-path: inset(40% 0 40% 0); }
            30% { clip-path: inset(65% 0 15% 0); }
            40% { clip-path: inset(80% 0 5% 0); }
            50% { clip-path: inset(5% 0 80% 0); }
            60% { clip-path: inset(25% 0 60% 0); }
            70% { clip-path: inset(55% 0 30% 0); }
            80% { clip-path: inset(75% 0 10% 0); }
            90% { clip-path: inset(35% 0 45% 0); }
            100% { clip-path: inset(0 0 85% 0); }
        }

        /* Alert effect for high lie */
        .alert {
            border-color: rgba(249,115,22,0.38) !important;
            box-shadow: 0 28px 95px rgba(249,115,22,0.12), 0 18px 45px rgba(15,23,42,0.9) !important;
            animation: alertShake 420ms ease-in-out 1;
        }
        @keyframes alertShake {
            0% { transform: translateX(0); }
            25% { transform: translateX(-3px); }
            50% { transform: translateX(3px); }
            75% { transform: translateX(-2px); }
            100% { transform: translateX(0); }
        }

        /* Sidebar radar */
        .radar {
            width: 180px;
            height: 180px;
            border-radius: 999px;
            margin: 0.8rem auto 0.4rem auto;
            background:
              radial-gradient(circle, rgba(56,189,248,0.10) 0%, rgba(2,6,23,0.55) 55%, rgba(2,6,23,0.88) 75%),
              repeating-radial-gradient(circle, rgba(56,189,248,0.12) 0 1px, transparent 1px 18px),
              repeating-linear-gradient(90deg, rgba(56,189,248,0.08) 0 1px, transparent 1px 18px),
              repeating-linear-gradient(0deg, rgba(56,189,248,0.06) 0 1px, transparent 1px 18px);
            border: 1px solid rgba(56,189,248,0.22);
            box-shadow: 0 24px 70px rgba(2,6,23,0.70);
            position: relative;
            overflow: hidden;
        }
        .radar:before {
            content: "";
            position: absolute;
            inset: -30%;
            background: conic-gradient(from 90deg, rgba(56,189,248,0.0), rgba(56,189,248,0.25), rgba(56,189,248,0.0) 40%);
            animation: radarSweep 2.4s linear infinite;
            filter: blur(0.2px);
        }
        @keyframes radarSweep {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }
        .radar .blip {
            position: absolute;
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: rgba(34,197,94,0.95);
            box-shadow: 0 0 18px rgba(34,197,94,0.35);
            animation: blip 2.8s ease-in-out infinite;
        }
        @keyframes blip {
            0%, 100% { transform: scale(0.8); opacity: 0.45; }
            50% { transform: scale(1.25); opacity: 0.95; }
        }
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 0.9rem;
            margin-bottom: 0.6rem;
        }
        .kpi {
            border-radius: 1rem;
            padding: 0.85rem 0.95rem;
            background: linear-gradient(180deg, rgba(2,6,23,0.72), rgba(31,41,55,0.55));
            border: 1px solid rgba(56,189,248,0.18);
            box-shadow: 0 16px 44px rgba(2,6,23,0.62);
            backdrop-filter: blur(10px);
            position: relative;
            overflow: hidden;
            transition: transform 200ms ease, border-color 200ms ease;
        }
        .kpi:hover { transform: translateY(-3px); border-color: rgba(56,189,248,0.28); }
        .kpi .label { font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: rgba(156,163,175,0.95); }
        .kpi .value { font-size: 1.25rem; font-weight: 800; margin-top: 0.25rem; color: #E5E7EB; }
        .kpi .spark {
            position: absolute;
            right: -30px;
            top: -30px;
            width: 120px;
            height: 120px;
            background: radial-gradient(circle, rgba(56,189,248,0.22), transparent 60%);
            filter: blur(2px);
            animation: sparkPulse 2.8s ease-in-out infinite;
        }
        @keyframes sparkPulse {
            0%, 100% { transform: scale(0.92); opacity: 0.65; }
            50% { transform: scale(1.08); opacity: 0.95; }
        }
        .status-dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 999px;
            background: rgba(34,197,94,0.95);
            box-shadow: 0 0 0 0 rgba(34,197,94,0.45);
            animation: pulseDot 1.6s ease-out infinite;
            margin-right: 0.45rem;
            vertical-align: middle;
        }
        @keyframes pulseDot {
            0% { box-shadow: 0 0 0 0 rgba(34,197,94,0.45); }
            70% { box-shadow: 0 0 0 10px rgba(34,197,94,0.0); }
            100% { box-shadow: 0 0 0 0 rgba(34,197,94,0.0); }
        }
        .top-strip {
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: linear-gradient(90deg, rgba(56,189,248,0.0), rgba(56,189,248,0.75), rgba(168,85,247,0.75), rgba(236,72,153,0.65), rgba(56,189,248,0.0));
            filter: blur(0.2px);
            animation: stripMove 2.8s linear infinite;
            margin: 0.85rem 0 1.0rem 0;
            opacity: 0.85;
        }
        @keyframes stripMove {
            0% { background-position: 0% 50%; }
            100% { background-position: 200% 50%; }
        }
        .header-title {
            font-size: 2.4rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            background: linear-gradient(to right, #38bdf8, #a855f7, #ec4899);
            -webkit-background-clip: text;
            color: transparent;
        }
        .header-subtitle {
            font-size: 0.95rem;
            color: #9CA3AF;
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #E5E7EB;
            letter-spacing: 0.04em;
\t\t\ttext-transform: uppercase;
        }
        .stTextArea textarea {
            background-color: #020617;
            color: #E5E7EB;
            border-radius: 0.75rem;
            border: 1px solid #4B5563;
        }
        .stButton>button {
            background: linear-gradient(to right, #38bdf8, #a855f7);
            color: white;
            border-radius: 999px;
            padding: 0.6rem 1.8rem;
            border: none;
            font-weight: 600;
            letter-spacing: 0.05em;
        }
        .stButton>button:hover {
            filter: brightness(1.08);
            transform: translateY(-1px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="scanlines"></div>', unsafe_allow_html=True)

    st.sidebar.image(
        "https://img.icons8.com/fluency/96/artificial-intelligence.png",
        width=64,
    )
    st.sidebar.markdown("### Deception Radar")
    st.sidebar.markdown(
        "Real-time linguistic forensics on reviews and messages."
    )

    st.sidebar.markdown(
        """
        <div class="radar">
          <div class="blip" style="left: 38%; top: 28%;"></div>
          <div class="blip" style="left: 62%; top: 58%; animation-delay: 0.6s;"></div>
          <div class="blip" style="left: 28%; top: 66%; animation-delay: 1.1s;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar.expander("How it works", expanded=True):
        st.markdown(
            "- **Text patterns**: pronouns, emotional & exaggeration words\n"
            "- **Sentiment**: polarity of the text\n"
            "- **Models**: Logistic Regression & Random Forest\n"
            "- **Output**: probability of **Lie vs Truth**"
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model selector**")

    models = load_pipelines()
    if not models:
        st.warning(
            "No trained models found yet. "
            "Click the button below to auto-download datasets and train."
        )
        if st.button("Download datasets + train models now"):
            auto_setup_and_train()
        st.stop()

    model_names = list(models.keys())
    primary_model_name = st.sidebar.radio("Primary model", model_names, index=0)
    primary_model = models[primary_model_name]

    st.markdown(
        """
        <div class="header-title">Language-based Lie Detector</div>
        <div class="header-subtitle">
        Paste any review or message. We analyze linguistic fingerprints to estimate how likely it is to be **deceptive vs truthful**.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="top-strip"></div>', unsafe_allow_html=True)

    col_input, col_meta = st.columns([2.3, 1.2])

    with col_input:
        st.markdown('<div class="section-title">Input text</div>', unsafe_allow_html=True)
        default_example = (
            "This is absolutely the best hotel I have ever stayed at in my entire life. "
            "Everything was unbelievably perfect and every single person should come here!"
        )
        user_text = st.text_area(
            "",
            value=default_example,
            height=180,
            placeholder="Paste a review, message, or opinion here...",
        )

        analyze_btn = st.button("RUN DECEPTION ANALYSIS")

    with col_meta:
        st.markdown('<div class="section-title">Session snapshot</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Models loaded**: {}
            - **Primary**: {}
            """.format(len(model_names), primary_model_name)
        )

    # Mini KPI tiles (cyber dashboard) – now that we have user_text
    kpi_models = len(model_names)
    kpi_primary = primary_model_name
    kpi_words = len([w for w in user_text.split() if w.strip()])
    kpi_hint = "Ready" if kpi_models > 0 else "No models"

    kpi_polarity = None
    try:
        snap_kpi = compute_linguistic_snapshot(models, user_text)
        kpi_polarity = float(snap_kpi.get("Sentiment polarity", 0.0))
    except Exception:
        kpi_polarity = None

    pol_txt = f"{kpi_polarity:+.2f}" if kpi_polarity is not None else "—"

    st.markdown(
        f"""
        <div class="kpi-row">
          <div class="kpi">
            <div class="spark"></div>
            <div class="label"><span class="status-dot"></span>System</div>
            <div class="value">{kpi_hint}</div>
          </div>
          <div class="kpi">
            <div class="spark"></div>
            <div class="label">Models loaded</div>
            <div class="value">{kpi_models}</div>
          </div>
          <div class="kpi">
            <div class="spark"></div>
            <div class="label">Primary model</div>
            <div class="value">{kpi_primary}</div>
          </div>
          <div class="kpi">
            <div class="spark"></div>
            <div class="label">Input / Polarity</div>
            <div class="value">{kpi_words} w · {pol_txt}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not analyze_btn and not user_text.strip():
        st.stop()

    if not user_text.strip():
        st.warning("Please enter some text to analyze.")
        st.stop()

    # Run prediction for all models
    results = {}
    for name, model in models.items():
        proba = model.predict_proba(pd.DataFrame({"text": [user_text]}))[0]
        # Assume label 1 = deceptive, 0 = truthful
        p_deceptive = float(proba[1])
        p_truthful = float(proba[0])
        results[name] = {
            "deceptive": p_deceptive,
            "truthful": p_truthful,
        }

    primary_res = results[primary_model_name]
    lie_score = primary_res["deceptive"]
    truth_score = primary_res["truthful"]

    # One-time celebration / alert if very high lie probability
    if "celebrated_high_lie" not in st.session_state:
        st.session_state["celebrated_high_lie"] = False
    if lie_score >= 0.80 and not st.session_state["celebrated_high_lie"]:
        st.session_state["celebrated_high_lie"] = True
        try:
            st.toast("High deception detected (≥ 80%).", icon="⚠️")
        except Exception:
            pass
        try:
            st.balloons()
        except Exception:
            pass

    # Top metrics row
    top_left, top_mid, top_right = st.columns([1.4, 1.4, 1.4])

    with top_left:
        lie_pct = lie_score * 100
        lie_angle = int(round(lie_pct * 3.6))
        st.markdown(
            f"""
            <div class="metric-card {'alert' if lie_score >= 0.80 else ''}" style="
              --fill-width: {lie_pct:.1f}%;
              --fill-gradient: linear-gradient(90deg, rgba(249,115,22,0.95), rgba(251,146,60,0.95));
              --badge-bg: rgba(249,115,22,0.16);
            ">
              <div class="metric-title">Lie likelihood</div>
              <div class="gauge-row">
                <div class="metric-value"><span class="badge" style="color:#fb923c;">{lie_pct:.1f}%</span></div>
                <div class="gauge" style="--gauge-angle: {lie_angle}deg; --gauge-color: rgba(249,115,22,0.95);">
                  <div class="glabel">{lie_pct:.0f}%</div>
                </div>
              </div>
              <div class="meter"><div class="fill"></div></div>
              <div class="metric-subtitle">Probability the text is <b>deceptive</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_mid:
        truth_pct = truth_score * 100
        truth_angle = int(round(truth_pct * 3.6))
        st.markdown(
            f"""
            <div class="metric-card" style="
              --fill-width: {truth_pct:.1f}%;
              --fill-gradient: linear-gradient(90deg, rgba(34,197,94,0.95), rgba(74,222,128,0.95));
              --badge-bg: rgba(34,197,94,0.16);
            ">
              <div class="metric-title">Truth likelihood</div>
              <div class="gauge-row">
                <div class="metric-value"><span class="badge" style="color:#4ade80;">{truth_pct:.1f}%</span></div>
                <div class="gauge" style="--gauge-angle: {truth_angle}deg; --gauge-color: rgba(34,197,94,0.95);">
                  <div class="glabel">{truth_pct:.0f}%</div>
                </div>
              </div>
              <div class="meter"><div class="fill"></div></div>
              <div class="metric-subtitle">Probability the text is <b>truthful</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_right:
        verdict = "Likely Lie" if lie_score > 0.6 else ("Unclear / Mixed" if 0.4 < lie_score <= 0.6 else "Likely Truth")
        color = "#f97316" if "Lie" in verdict else ("#eab308" if "Unclear" in verdict else "#22c55e")
        verdict_glow = (
            "linear-gradient(90deg, rgba(249,115,22,0.95), rgba(251,146,60,0.95))"
            if "Lie" in verdict
            else (
                "linear-gradient(90deg, rgba(234,179,8,0.95), rgba(250,204,21,0.95))"
                if "Unclear" in verdict
                else "linear-gradient(90deg, rgba(34,197,94,0.95), rgba(74,222,128,0.95))"
            )
        )
        st.markdown(
            f"""
            <div class="metric-card" style="
              --fill-width: {min(max(lie_score*100, 0), 100):.1f}%;
              --fill-gradient: {verdict_glow};
              --badge-bg: rgba(148,163,184,0.12);
            ">
              <div class="metric-title">High-level verdict</div>
              <div class="metric-value">
                <span class="badge" style="color:{color};">
                  <span class="glitch" data-text="{verdict}">{verdict}</span>
                </span>
              </div>
              <div class="meter"><div class="fill"></div></div>
              <div class="metric-subtitle">Based on linguistic signals, <i>not</i> facts.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")

    # Middle row: model comparison + feature radar (bar) + word cloud
    row1_col1, row1_col2 = st.columns([1.6, 1.9])

    with row1_col1:
        st.markdown('<div class="section-title">Model comparison</div>', unsafe_allow_html=True)
        comp_df = pd.DataFrame(
            [
                {
                    "Model": name,
                    "Deceptive %": vals["deceptive"] * 100,
                    "Truthful %": vals["truthful"] * 100,
                }
                for name, vals in results.items()
            ]
        )

        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        bar_width = 0.35
        idx = np.arange(len(comp_df))

        ax.bar(idx - bar_width / 2, comp_df["Deceptive %"], bar_width, label="Deceptive", color="#fb923c")
        ax.bar(idx + bar_width / 2, comp_df["Truthful %"], bar_width, label="Truthful", color="#4ade80")

        ax.set_xticks(idx)
        ax.set_xticklabels(comp_df["Model"])
        ax.set_ylabel("Probability (%)")
        ax.set_ylim(0, 100)
        ax.legend()
        ax.grid(alpha=0.2, linestyle="--")
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("#020617")
        sns.despine()

        st.pyplot(fig, use_container_width=True)

    with row1_col2:
        st.markdown('<div class="section-title">Linguistic fingerprint</div>', unsafe_allow_html=True)
        try:
            snap = compute_linguistic_snapshot(models, user_text)
            feat_df = pd.DataFrame(
                {"Feature": list(snap.keys()), "Value": list(snap.values())}
            )

            fig2, ax2 = plt.subplots(figsize=(6.5, 3.2))
            sns.barplot(
                data=feat_df,
                x="Feature",
                y="Value",
                palette="mako",
                ax=ax2,
            )
            ax2.tick_params(axis="x", rotation=45, ha="right")
            ax2.grid(alpha=0.2, linestyle="--")
            fig2.patch.set_alpha(0.0)
            ax2.set_facecolor("#020617")
            sns.despine()
            st.pyplot(fig2, use_container_width=True)
        except Exception:
            st.caption("Linguistic feature visualization unavailable (feature extractor not accessible).")

    st.markdown("")

    row2_col1, row2_col2 = st.columns([1.8, 1.2])

    with row2_col1:
        st.markdown('<div class="section-title">Deceptive word cloud</div>', unsafe_allow_html=True)
        cloud_path = ASSETS_DIR / "deceptive_wordcloud.png"
        if cloud_path.exists():
            # Avoid deprecated use_column_width; size responsively instead.
            try:
                st.image(str(cloud_path), use_container_width=True)
            except TypeError:
                st.image(str(cloud_path), width=900)
        else:
            st.info(
                "Word cloud will appear here after you train the models and generate `deceptive_wordcloud.png`."
            )

    with row2_col2:
        st.markdown('<div class="section-title">Interpretation guide</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **High lie score**: lots of exaggeration, emotional intensity, or unusual wording.\n
            - **High truth score**: more grounded, balanced language and less over-selling.\n
            - **Pronouns**: deceptive text may shift away from direct `I` / `we` ownership.\n
            - **Disclaimer**: This is a research visualizer, *not* a lie detector for real-world decisions.
            """
        )

    st.markdown("")

    # Chat log analysis section
    st.markdown('<div class="section-title">Chat log analysis (WhatsApp / DMs)</div>', unsafe_allow_html=True)
    st.caption(
        "Upload an exported chat file (e.g. WhatsApp .txt or CSV with a text/message column). "
        "Messages are analyzed one by one using an ensemble of the loaded models."
    )

    chat_file = st.file_uploader(
        "Upload chat export file",
        type=["txt", "csv"],
        help="Use WhatsApp 'Export chat (without media)' or any CSV with a text/message column.",
    )

    if chat_file is not None:
        try:
            if chat_file.type == "text/plain" or chat_file.name.lower().endswith(".txt"):
                content = chat_file.read().decode("utf-8", errors="ignore")
                chat_df = parse_chat_text(content)
            else:
                chat_df = pd.read_csv(chat_file)
                # Try to harmonize to a text column
                lower_cols = {c.lower(): c for c in chat_df.columns}
                text_col = None
                for cand in ["text", "message", "messages"]:
                    if cand in lower_cols:
                        text_col = lower_cols[cand]
                        break
                if text_col is None:
                    st.error(
                        "Could not find a text/message column in the CSV. "
                        "Expected a column named 'text' or 'message'."
                    )
                    chat_df = None
                else:
                    chat_df = chat_df.rename(columns={text_col: "text"})
                    if "sender" not in chat_df.columns:
                        chat_df["sender"] = "Unknown"
                    if "timestamp" not in chat_df.columns:
                        chat_df["timestamp"] = ""

            if chat_df is not None and not chat_df.empty:
                with st.spinner("Running deception analysis over chat messages..."):
                    # Ensemble over all loaded models for robustness
                    prob_list = []
                    for model in models.values():
                        prob = model.predict_proba(chat_df[["text"]])[:, 1]
                        prob_list.append(prob)
                    if prob_list:
                        stacked = np.vstack(prob_list)
                        chat_df["p_deceptive"] = stacked.mean(axis=0)
                        chat_df["p_truthful"] = 1.0 - chat_df["p_deceptive"]

                # Summary metrics
                high_thresh = 0.8
                med_thresh = 0.6
                total_msgs = len(chat_df)
                high_count = int((chat_df["p_deceptive"] >= high_thresh).sum())
                med_count = int(
                    ((chat_df["p_deceptive"] >= med_thresh) & (chat_df["p_deceptive"] < high_thresh)).sum()
                )
                avg_deception = float(chat_df["p_deceptive"].mean()) if total_msgs else 0.0

                s1, s2, s3 = st.columns(3)
                with s1:
                    st.markdown(
                        f"<div class='metric-card'><div class='metric-title'>Messages analyzed</div>"
                        f"<div class='metric-value'>{total_msgs}</div>"
                        f"<div class='metric-subtitle'>Total messages in uploaded chat</div></div>",
                        unsafe_allow_html=True,
                    )
                with s2:
                    st.markdown(
                        f"<div class='metric-card'><div class='metric-title'>High-risk (≥ 80% lie)</div>"
                        f"<div class='metric-value' style='color:#fb923c;'>{high_count}</div>"
                        f"<div class='metric-subtitle'>Messages flagged as strongly deceptive</div></div>",
                        unsafe_allow_html=True,
                    )
                with s3:
                    st.markdown(
                        f"<div class='metric-card'><div class='metric-title'>Avg deception</div>"
                        f"<div class='metric-value' style='color:#38bdf8;'>{avg_deception*100:.1f}%</div>"
                        f"<div class='metric-subtitle'>Mean lie probability across chat</div></div>",
                        unsafe_allow_html=True,
                    )

                # Prepare table with top suspicious messages
                show_df = chat_df.copy()
                show_df["Lie %"] = (show_df["p_deceptive"] * 100).round(1)
                show_df["Truth %"] = (show_df["p_truthful"] * 100).round(1)
                show_df["Snippet"] = show_df["text"].apply(
                    lambda t: t if len(str(t)) <= 140 else str(t)[:137] + "..."
                )

                cols_to_show = ["timestamp", "sender", "Lie %", "Truth %", "Snippet"]
                show_df = show_df[cols_to_show].sort_values("Lie %", ascending=False)

                st.markdown("#### Most suspicious messages")
                st.dataframe(
                    show_df.head(200),
                    use_container_width=True,
                )

            elif chat_df is not None and chat_df.empty:
                st.warning("Could not parse any messages from the uploaded file.")

        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not analyze this file: {exc}")



if __name__ == "__main__":
    main()

