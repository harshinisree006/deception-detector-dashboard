# Deception Detection Dashboard

Analyze text messages and predict whether the author is **lying or telling the truth** using linguistic patterns and machine learning.

## Features

- **Multi-dataset training**: Designed for the Deceptive Opinion Spam dataset and fake-vs-real review datasets (any CSVs with `text` and `label`).
- **Hand-crafted linguistic features**:
  - Sentence length and complexity
  - Emotional word usage
  - Pronoun usage patterns
  - Exaggeration words
  - Sentiment polarity
- **Models**:
  - Logistic Regression
  - Random Forest
- **Interactive dashboard (Streamlit)**:
  - Paste any text and get **Truth vs Lie probabilities**
  - Model comparison
  - Visual breakdown of linguistic features
  - Word cloud of **deceptive-heavy words**

## Project Structure

- `requirements.txt` – Python dependencies.
- `train_model.py` – Script to train models and generate the deceptive word cloud.
- `app.py` – Streamlit dashboard for real-time predictions.
- `data/` – Place your datasets here.
- `models/` – Saved pipelines (`.pkl`) generated after training.
- `assets/` – Generated visual assets (e.g. deceptive word cloud image).

## Datasets

Prepare (or convert) your datasets into CSV files with at least:

- **text**: the review / opinion text
- **label**: `truthful` or `deceptive` (or `real` / `fake`)

Suggested layout:

- `data/deceptive_opinion.csv`
- `data/fake_vs_real_reviews.csv`

You can merge more datasets as long as they follow the same column convention.

## Setup

```bash
cd "c:\harshini projects"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Download required NLTK resources (run once):

```bash
python -m nltk.downloader punkt vader_lexicon stopwords
```

## Training Models

Edit the dataset paths inside `train_model.py` if needed, then run:

```bash
python train_model.py
```

This will:

- Load and combine datasets
- Extract linguistic + TF‑IDF features
- Train Logistic Regression and Random Forest classifiers
- Save the trained pipelines into `models/`
- Generate a deceptive-word **word cloud** into `assets/deceptive_wordcloud.png`

## Running the Dashboard

After training:

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`) to use the dashboard.

## Notes

- The system is a **research/demo** tool and should not be used for real-world lie detection or high-stakes decisions.
- You can tweak feature sets, model hyperparameters, and UI styling in `train_model.py` and `app.py` to experiment further.
