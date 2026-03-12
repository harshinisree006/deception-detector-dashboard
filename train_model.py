import os
import pickle
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud

from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"


def ensure_dirs() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    ASSETS_DIR.mkdir(exist_ok=True)


def download_nltk_resources() -> None:
    """
    Ensure required NLTK resources are available.
    """
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

    # Newer NLTK versions may require punkt_tab for tokenization tables.
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")

    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon")

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


def load_datasets() -> pd.DataFrame:
    """
    Load multiple CSV datasets and normalize to a common schema.

    Expected columns:
      - text: the review/opinion
      - label: 'truthful'/'deceptive' or 'real'/'fake' (case-insensitive)
    """
    dataset_paths: List[Path] = [
        DATA_DIR / "deceptive_opinion.csv",
        DATA_DIR / "fake_vs_real_reviews.csv",
    ]

    frames: List[pd.DataFrame] = []
    for path in dataset_paths:
        if not path.exists():
            print(f"[WARN] Dataset not found, skipping: {path}")
            continue

        df = pd.read_csv(path)

        # Harmonize column names across datasets
        cols = {c.lower(): c for c in df.columns}

        # Decide which column is the label
        label_col = None
        if "label" in cols:
            label_col = cols["label"]
        elif "deceptive" in cols:
            # Deceptive Opinion Spam CSV uses "deceptive" as label column
            label_col = cols["deceptive"]

        text_col = None
        if "text" in cols:
            text_col = cols["text"]

        if label_col is None or text_col is None:
            raise ValueError(
                f"Dataset {path} must contain a text column and a label/deceptive column."
            )

        tmp = df[[text_col, label_col]].copy()
        tmp.columns = ["text", "label"]
        frames.append(tmp)

    if not frames:
        raise FileNotFoundError(
            f"No datasets found. Please place CSVs into {DATA_DIR}."
        )

    data = pd.concat(frames, ignore_index=True)

    # Normalize labels to binary {0,1}
    label_map = {
        "truthful": 0,
        "real": 0,
        "genuine": 0,
        "true": 0,
        "deceptive": 1,
        "fake": 1,
        "lie": 1,
        "false": 1,
    }

    def normalize_label(raw: str) -> int:
        key = str(raw).strip().lower()
        if key in label_map:
            return label_map[key]
        # Fallback: assume anything not clearly deceptive is truthful
        return 0

    data["target"] = data["label"].apply(normalize_label)
    data["text"] = data["text"].fillna("").astype(str)

    return data[["text", "target"]]


EMOTIONAL_WORDS = {
    "love",
    "hate",
    "amazing",
    "terrible",
    "happy",
    "sad",
    "angry",
    "excited",
    "disgusting",
    "fantastic",
    "awful",
}

PRONOUNS = {
    "i",
    "me",
    "my",
    "mine",
    "we",
    "us",
    "our",
    "ours",
    "you",
    "your",
    "yours",
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "they",
    "them",
    "their",
    "theirs",
}

EXAGGERATION_WORDS = {
    "always",
    "never",
    "absolutely",
    "literally",
    "completely",
    "totally",
    "extremely",
    "incredibly",
    "insanely",
    "unbelievably",
    "perfect",
    "everyone",
    "noone",
}


def build_linguistic_features(
    texts: pd.Series,
) -> np.ndarray:
    """
    Compute handcrafted linguistic features for each text.
    """
    if not isinstance(texts, (pd.Series, list, np.ndarray)):
        texts = pd.Series(texts)

    stop_words = set(stopwords.words("english"))
    sia = SentimentIntensityAnalyzer()

    feats: List[List[float]] = []
    for t in texts:
        text = str(t)
        tokens = [w.lower() for w in nltk.word_tokenize(text)]
        words = [w for w in tokens if w.isalpha()]

        length = len(words)
        unique = len(set(words))
        avg_word_len = np.mean([len(w) for w in words]) if words else 0.0

        emotional_count = sum(1 for w in words if w in EMOTIONAL_WORDS)
        pronoun_count = sum(1 for w in words if w in PRONOUNS)
        exaggeration_count = sum(1 for w in words if w in EXAGGERATION_WORDS)

        stopword_count = sum(1 for w in words if w in stop_words)

        emotional_ratio = emotional_count / length if length else 0.0
        pronoun_ratio = pronoun_count / length if length else 0.0
        exaggeration_ratio = exaggeration_count / length if length else 0.0
        stopword_ratio = stopword_count / length if length else 0.0

        sentiment = sia.polarity_scores(text)
        polarity = sentiment["compound"]

        feats.append(
            [
                length,
                unique,
                avg_word_len,
                emotional_count,
                emotional_ratio,
                pronoun_count,
                pronoun_ratio,
                exaggeration_count,
                exaggeration_ratio,
                stopword_ratio,
                polarity,
            ]
        )

    return np.array(feats, dtype=float)


def linguistic_features_from_df(df: pd.DataFrame) -> np.ndarray:
    """
    Pickle-safe wrapper for FunctionTransformer.
    Expects a DataFrame with a 'text' column.
    """
    return build_linguistic_features(df["text"])


def build_pipeline(
    base_model,
) -> Pipeline:
    """
    Create a full pipeline: TF-IDF + linguistic features + classifier.
    """
    ling_transformer = FunctionTransformer(
        linguistic_features_from_df,
        validate=False,
    )

    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("tfidf", tfidf, "text"),
            ("ling", ling_transformer, ["text"]),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", base_model),
        ]
    )
    return pipeline


def train_models(
    data: pd.DataFrame,
) -> Tuple[Pipeline, Pipeline]:
    X = data[["text"]]
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    log_reg = LogisticRegression(
        max_iter=200,
        solver="lbfgs",
        n_jobs=-1,
    )
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
    )

    log_reg_pipe = build_pipeline(log_reg)
    rf_pipe = build_pipeline(rf)

    print("[INFO] Training Logistic Regression...")
    log_reg_pipe.fit(X_train, y_train)
    print("[INFO] Training Random Forest...")
    rf_pipe.fit(X_train, y_train)

    print("\n=== Logistic Regression Report ===")
    y_pred_lr = log_reg_pipe.predict(X_test)
    print(classification_report(y_test, y_pred_lr, digits=3))

    print("\n=== Random Forest Report ===")
    y_pred_rf = rf_pipe.predict(X_test)
    print(classification_report(y_test, y_pred_rf, digits=3))

    return log_reg_pipe, rf_pipe


def save_models(
    log_reg_pipe: Pipeline, rf_pipe: Pipeline
) -> None:
    with open(MODELS_DIR / "logreg_pipeline.pkl", "wb") as f:
        pickle.dump(log_reg_pipe, f)
    with open(MODELS_DIR / "rf_pipeline.pkl", "wb") as f:
        pickle.dump(rf_pipe, f)


def generate_deceptive_wordcloud(data: pd.DataFrame) -> None:
    deceptive_texts = data.loc[data["target"] == 1, "text"].dropna()
    if deceptive_texts.empty:
        print("[WARN] No deceptive examples found; skipping word cloud.")
        return

    text_blob = " ".join(deceptive_texts.values)
    wc = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        colormap="Reds",
        max_words=200,
    ).generate(text_blob)

    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    ASSETS_DIR.mkdir(exist_ok=True)
    out_path = ASSETS_DIR / "deceptive_wordcloud.png"
    plt.tight_layout(pad=0)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[INFO] Saved deceptive word cloud to {out_path}")


def main() -> None:
    print("[INFO] Setting up directories...")
    ensure_dirs()

    print("[INFO] Checking NLTK resources...")
    download_nltk_resources()

    print("[INFO] Loading datasets...")
    data = load_datasets()
    print(f"[INFO] Loaded {len(data)} samples.")

    print("[INFO] Training models...")
    log_reg_pipe, rf_pipe = train_models(data)

    print("[INFO] Saving models...")
    save_models(log_reg_pipe, rf_pipe)

    print("[INFO] Generating deceptive word cloud...")
    generate_deceptive_wordcloud(data)

    print("[DONE] Training complete. Pipelines and assets saved.")


if __name__ == "__main__":
    main()

