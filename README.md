# 📱 App Store Review Sentiment Analysis

An end-to-end NLP sentiment classification project that predicts whether mobile app reviews are **Negative**, **Neutral**, or **Positive** using **GloVe 200d** word embeddings, an **Optuna-tuned TensorFlow/Keras neural network**, and an interactive **Streamlit** web app.

---

## Highlights
- **Live Data Collection:** Scraped **10,000 real English app reviews** from Google Play (Spotify, WhatsApp, Uber, Instagram) using `google-play-scraper`.
- **Leakage-Free Pipeline:** Deduplicated reviews before stratified train/validation/test splitting, and fit `StandardScaler` strictly on the training split.
- **Imbalanced Class Handling:** Applied balanced `class_weight` to improve minority-class recall on neutral (3-star) and positive reviews.
- **Lightweight Production Artifacts:** Filtered GloVe 200d down to only the dataset vocabulary (`11,189` matched words) and exported `embedding_lookup.pkl`, keeping inference fast and lightweight.
- **Hyperparameter Optimization:** Tuned MLP depth, units, dropout, L1/L2 regularization, activation, optimizer, and learning rate with **Optuna**.

---

## Model Performance (Test Set — 2,000 Reviews)

| Model | Test Accuracy | Notes |
| :--- | :---: | :--- |
| Baseline: GloVe 200d + Logistic Regression | `63.45%` | Balanced class weights |
| **Optuna-Tuned MLP (3 Layers: 256 → 128 → 256, RMSprop)** | **`72.70%`** | **+9.25% over baseline** |

---

## Project Structure

```text
.
├── app.py                              # Interactive Streamlit web app
├── requirements.txt                    # Pinned deployment dependencies
├── notebooks/
│   └── app_store_sentiment.ipynb       # Scraping, EDA, GloVe, Optuna & evaluation
├── artifacts/
│   ├── sentiment_model.keras           # Trained Keras MLP model
│   ├── embedding_lookup.pkl            # Lightweight GloVe vocabulary lookup
│   ├── scaler.pkl                      # Fitted StandardScaler
│   └── label_encoder.pkl               # Fitted LabelEncoder
└── data/                               # Local scraped CSV & GloVe zip (gitignored)
```

---

## Run Locally

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```

---

## Tech Stack
`Python` · `TensorFlow / Keras` · `Optuna` · `GloVe 200d` · `scikit-learn` · `pandas` · `Streamlit` · `google-play-scraper`
