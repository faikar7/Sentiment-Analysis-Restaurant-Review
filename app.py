# file: app.py
"""
Streamlit Sentiment Analysis (Restaurant Portfolio)
===================================================
Analisis sentimen ulasan restoran (Bahasa Indonesia & Inggris).
- Jalankan: `streamlit run app.py`
- Mode data: Demo dataset / Upload CSV
- Pipeline: TfidfVectorizer + LogisticRegression
- Fitur: Training, evaluasi, Wordcloud, prediksi single & batch
"""

from __future__ import annotations
import io, re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import streamlit as st

# Optional
try:
    from wordcloud import WordCloud
except Exception:
    WordCloud = None

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    _stemmer = StemmerFactory().create_stemmer()
except Exception:
    _stemmer = None

try:
    from nltk.stem import PorterStemmer
    porter = PorterStemmer()
except Exception:
    porter = None


# ---------------------- Utils ----------------------
ID_STOPWORDS = {
    "yang","dan","di","ke","dari","untuk","pada","dengan","itu","ini","karena","atau","kami",
    "kita","mereka","saya","aku","dia","kamu","anda","tidak","bukan","ya","apa","ada","jadi",
    "sebuah","para","akan","juga","lebih","kurang","saja","lah","pun","dong","nih",
    "kok","deh","banget","sekali","dah","udah","lagi","baru","sudah","belum","bisa",
    "dapat","harus","kalau","kalo","dalam","terus","kayak","gak","ga","nggak","ngga"
}

EN_STOPWORDS = "english"
LABELS = ["negative", "positive"]

def normalize_text(text: str, lang="id", do_stem=False):
    t = text.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    if do_stem:
        if lang == "id" and _stemmer is not None:
            t = " ".join(_stemmer.stem(w) for w in t.split())
        elif lang == "en" and porter is not None:
            t = " ".join(porter.stem(w) for w in t.split())
    return t

def default_demo_dataset(lang="id") -> pd.DataFrame:
    if lang == "id":
        data = [
            ("Makanannya enak banget, bumbunya pas.", "positive"),
            ("Pelayanannya ramah dan cepat.", "positive"),
            ("Tempatnya bersih dan nyaman.", "positive"),
            ("Rasanya standar, tidak terlalu spesial.", "neutral"),
            ("Menurut saya biasa saja.", "neutral"),
            ("Oke untuk makan siang.", "neutral"),
            ("Makanan datang lama sekali.", "negative"),
            ("Pelayan cuek dan tidak responsif.", "negative"),
            ("Nasi kurang matang dan sambalnya asin.", "negative"),
            ("Harga mahal tidak sesuai rasa.", "negative"),
        ]
    else:  # English
        data = [
            ("The food was delicious and well seasoned.", "positive"),
            ("Service was friendly and quick.", "positive"),
            ("Clean and cozy atmosphere.", "positive"),
            ("The taste was average, nothing special.", "neutral"),
            ("It was okay for lunch but not great.", "neutral"),
            ("Ambience was fine but music too loud.", "neutral"),
            ("The food arrived very late and cold.", "negative"),
            ("Staff was rude and unhelpful.", "negative"),
            ("Rice was undercooked and soup too salty.", "negative"),
            ("Expensive price not worth the taste.", "negative"),
        ]
    return pd.DataFrame(data, columns=["text", "label"])

@dataclass
class TrainConfig:
    test_size: float = 0.25
    random_state: int = 42
    use_stemming: bool = False
    max_features: int = 3000
    ngram_range: Tuple[int, int] = (1, 2)
    min_df: int = 2

def build_pipeline(cfg: TrainConfig, lang="id"):
    stop_words = ID_STOPWORDS if lang == "id" else EN_STOPWORDS
    vectorizer = TfidfVectorizer(
        preprocessor=lambda x: normalize_text(x, lang=lang, do_stem=cfg.use_stemming),
        tokenizer=str.split,
        stop_words=stop_words,
        ngram_range=cfg.ngram_range,
        max_features=cfg.max_features,
        min_df=cfg.min_df,
    )
    clf = LogisticRegression(max_iter=200, class_weight="balanced", solver="liblinear")
    return Pipeline([("tfidf", vectorizer), ("logreg", clf)])

def evaluate(y_true: Iterable[str], y_pred: Iterable[str]) -> dict:
    y_true = list(y_true)
    y_pred = list(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "report": classification_report(y_true, y_pred, labels=LABELS, zero_division=0),
        "cm": confusion_matrix(y_true, y_pred, labels=LABELS),
    }

def plot_confusion_matrix(cm: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    return fig

def gen_wordcloud(df: pd.DataFrame, label: str) -> Optional[plt.Figure]:
    if WordCloud is None: return None
    text = " ".join(df.loc[df["label"] == label, "text"].astype(str).tolist())
    text = normalize_text(text)
    if not text.strip(): return None
    wc = WordCloud(width=600, height=350, background_color="white").generate(text)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"WordCloud: {label}")
    plt.tight_layout()
    return fig

def predict_with_proba(pipe: Pipeline, texts: List[str]) -> pd.DataFrame:
    probs = pipe.predict_proba(texts)
    preds = pipe.classes_[np.argmax(probs, axis=1)]
    maxp = probs.max(axis=1)
    return pd.DataFrame({"text": texts, "pred_label": preds, "confidence": maxp.round(4)})


# ---------------------- Streamlit UI ----------------------
st.set_page_config(page_title="Restaurant Sentiment Analysis", page_icon="🍽️", layout="wide")
st.title("🍽️ Restaurant Sentiment Analysis — Hadiyan Faikar Portfolio")
st.caption("Tfidf + Logistic Regression • Demo / Upload CSV • Evaluasi • Prediksi")

with st.sidebar:
    st.header("⚙️ Konfigurasi")
    mode = st.radio("Pilih mode data:", ["Demo", "Upload CSV"], horizontal=True)
    language = st.radio("Language", ["Indonesian", "English"], horizontal=True)
    use_stemming = st.checkbox("Aktifkan stemming", value=False)
    max_features = st.slider("TF-IDF max_features", 1000, 20000, 5000, step=500)
    ngram = st.selectbox("N-gram", options=[(1,1), (1,2), (1,3)], index=1)
    min_df = st.slider("min_df", 1, 10, 2)
    test_size = st.slider("Test size", 0.1, 0.4, 0.25, 0.05)
    random_state = st.number_input("Random state", 0, 9999, 42, step=1)
    st.markdown("---")
    col_text = st.text_input("Kolom teks", value="text")
    col_label = st.text_input("Kolom label (opsional)", value="label")
    uploaded = None
    if mode == "Upload CSV":
        uploaded = st.file_uploader("Unggah CSV (UTF-8)", type=["csv"])

# Load data
df: Optional[pd.DataFrame] = None
if mode == "Demo":
    df = default_demo_dataset("id" if language=="Indonesian" else "en")
else:
    if uploaded is not None:
        try: df = pd.read_csv(uploaded)
        except Exception as e: st.error(f"Gagal membaca CSV: {e}")

# Tabs
data_tab, train_tab, predict_tab, batch_tab = st.tabs(["📄 Data", "🧠 Train", "🔮 Predict One", "📦 Batch Predict"])

with data_tab:
    if df is None:
        st.info("Unggah CSV untuk mulai, atau beralih ke mode Demo.")
    else:
        st.subheader("Pratinjau Data")
        st.dataframe(df.head(20), use_container_width=True)
        st.write("Ukuran data:", df.shape)
        if col_text not in df.columns:
            st.warning(f"Kolom teks '{col_text}' tidak ditemukan.")
        elif col_label and col_label in df.columns:
            st.write("Distribusi label:")
            st.bar_chart(df[col_label].value_counts())

# Training
with train_tab:
    st.subheader("Training & Evaluasi")
    cfg = TrainConfig(test_size=float(test_size), random_state=int(random_state),
                      use_stemming=bool(use_stemming), max_features=int(max_features),
                      ngram_range=tuple(ngram), min_df=int(min_df))

    if df is None or col_text not in df.columns:
        st.info("Siapkan data dengan kolom teks yang valid untuk mulai training.")
    else:
        has_label = col_label in df.columns and df[col_label].notna().any()
        X = df[col_text].astype(str).tolist()
        y = df[col_label].astype(str).tolist() if has_label else None

        if not has_label:
            st.warning("Label tidak ditemukan. Training dilewati.")
        else:
            y = [lbl.lower().strip() for lbl in y]
            map_norm = {"positif":"positive","pos":"positive","good":"positive",
                        "negatif":"negative","neg":"negative","bad":"negative",
                        "netral":"neutral","neu":"neutral",
                        "positive":"positive","negative":"negative","neutral":"neutral"}
            y = [map_norm.get(lbl, lbl) for lbl in y]

            counts = pd.Series(y).value_counts()
            st.write("Distribusi kelas:", counts.to_dict())
            stratify = y if counts.min() >= 2 else None
            if stratify is None: st.warning("⚠️ Ada kelas <2 sample → split tanpa stratify.")

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=stratify
            )

            if st.button("🚀 Train Model", type="primary"):
                with st.spinner("Melatih model..."):
                    pipe = build_pipeline(cfg, lang="id" if language=="Indonesian" else "en")
                    pipe.fit(X_train, y_train)
                    st.session_state["model"] = pipe
                    y_pred = pipe.predict(X_test)
                    met = evaluate(y_test, y_pred)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{met['accuracy']*100:.1f}%")
                c2.metric("Precision", f"{met['precision']*100:.1f}%")
                c3.metric("Recall", f"{met['recall']*100:.1f}%")
                c4.metric("F1", f"{met['f1']*100:.1f}%")

                st.text("Classification Report:\n" + met["report"])
                st.pyplot(plot_confusion_matrix(met["cm"]))

                st.markdown("---")
                st.subheader("WordCloud per Sentimen")
                if WordCloud is None:
                    st.info("Package `wordcloud` tidak terpasang.")
                else:
                    wc_cols = st.columns(3)
                    for i, label in enumerate(LABELS):
                        fig = gen_wordcloud(pd.DataFrame({"text": X_train, "label": y_train}), label)
                        with wc_cols[i]:
                            if fig: st.pyplot(fig)
                            else: st.info(f"Tidak ada cukup kata untuk '{label}'.")
            else:
                st.info("Klik **Train Model** untuk mulai.")

# Predict One
with predict_tab:
    st.subheader("Prediksi Satuan")
    user_text = st.text_area("Tulis ulasan restoran:", height=120)
    if st.button("🔎 Prediksi"):
        if "model" not in st.session_state:
            base_df = df if df is not None else default_demo_dataset("id" if language=="Indonesian" else "en")
            pipe = build_pipeline(cfg, lang="id" if language=="Indonesian" else "en")
            pipe.fit(base_df["text"], base_df.get("label", ["neutral"]*len(base_df)))
            st.session_state["model"] = pipe
        model: Pipeline = st.session_state["model"]
        out = predict_with_proba(model, [user_text])
        st.dataframe(out, use_container_width=True)

# Batch Predict
with batch_tab:
    st.subheader("Prediksi Batch (CSV)")
    batch_file = st.file_uploader("Unggah CSV (kolom teks)", type=["csv"], key="batch")
    text_col_batch = st.text_input("Nama kolom teks (batch)", value=col_text)
    if st.button("▶️ Jalankan Batch"):
        if batch_file is None: st.warning("Unggah file terlebih dahulu.")
        else:
            try: bdf = pd.read_csv(batch_file)
            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}"); bdf=None
            if bdf is not None:
                if text_col_batch not in bdf.columns:
                    st.error(f"Kolom '{text_col_batch}' tidak ditemukan.")
                else:
                    if "model" not in st.session_state:
                        base_df = df if df is not None else default_demo_dataset("id" if language=="Indonesian" else "en")
                        pipe = build_pipeline(cfg, lang="id" if language=="Indonesian" else "en")
                        pipe.fit(base_df["text"], base_df.get("label", ["neutral"]*len(base_df)))
                        st.session_state["model"] = pipe
                    model: Pipeline = st.session_state["model"]
                    pred_df = predict_with_proba(model, bdf[text_col_batch].astype(str).tolist())
                    result = pd.concat([bdf.reset_index(drop=True), pred_df[["pred_label","confidence"]]], axis=1)
                    st.dataframe(result.head(50), use_container_width=True)
                    buf = io.StringIO(); result.to_csv(buf, index=False)
                    st.download_button("💾 Unduh Hasil CSV", buf.getvalue(),
                                       file_name="sentiment_results.csv", mime="text/csv")

st.markdown("---")
st.caption("Tips: Gunakan dataset besar & label konsisten (positive/neutral/negative) untuk performa lebih baik.")
