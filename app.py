import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", page_icon="🎙️", layout="wide")

BATCH_SIZE = 16

# ----------------------------------------------------------------------------
# Look and feel
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Inter:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.02em; }

    .stApp {
        background:
            radial-gradient(900px 500px at 8% -10%, rgba(124, 92, 255, 0.22), transparent 60%),
            radial-gradient(800px 500px at 100% 0%, rgba(0, 212, 170, 0.16), transparent 55%),
            #0b0d17;
        color: #e8eaf6;
    }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 2rem; max-width: 1200px; }

    .hero {
        padding: 2rem 2.2rem;
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(124,92,255,0.25), rgba(0,212,170,0.12));
        border: 1px solid rgba(255,255,255,0.10);
        margin-bottom: 1.4rem;
    }
    .hero .tag {
        display: inline-block; font-size: 0.75rem; font-weight: 500;
        padding: 0.25rem 0.7rem; border-radius: 999px;
        background: rgba(255,255,255,0.08); color: #b9c0ff; margin-bottom: 0.8rem;
    }
    .hero h1 { margin: 0; font-size: 2.4rem; color: #ffffff; }
    .hero p { margin: 0.5rem 0 0; color: #aab0d6; font-size: 1.02rem; }

    .section-title {
        font-family: 'Space Grotesk', sans-serif; font-size: 1.25rem; font-weight: 700;
        margin: 1.6rem 0 0.6rem; color: #ffffff;
    }

    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 16px; padding: 1rem 1.2rem;
    }
    div[data-testid="stMetricLabel"] p { color: #9aa2d0; font-size: 0.85rem; }
    div[data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif; color: #ffffff; }

    div[data-testid="stFileUploader"] section {
        background: rgba(255,255,255,0.04);
        border: 1.5px dashed rgba(124,92,255,0.55);
        border-radius: 16px;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.04); border-radius: 999px;
        padding: 0.45rem 1.1rem; color: #aab0d6;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #7c5cff, #00d4aa); color: #0b0d17 !important; font-weight: 600;
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

    .stDownloadButton button {
        background: linear-gradient(90deg, #7c5cff, #00d4aa); color: #0b0d17;
        border: none; border-radius: 12px; font-weight: 600; padding: 0.55rem 1.2rem;
    }
    .stDownloadButton button:hover { filter: brightness(1.1); color: #0b0d17; }

    section[data-testid="stSidebar"] {
        background: rgba(255,255,255,0.03); border-right: 1px solid rgba(255,255,255,0.07);
    }
    .chip {
        display: inline-block; padding: 0.2rem 0.65rem; margin: 0.15rem 0.2rem 0.15rem 0;
        border-radius: 999px; font-size: 0.78rem; background: rgba(255,255,255,0.07); color: #cfd3f5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Model and prediction logic (unchanged)
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Loading model (only the first time)...")
def load_model():
    ckpt = torch.load("model.pt", map_location="cpu", weights_only=True)

    if ckpt["kind"] == "mlp":
        classifier = MLP(len(ckpt["mean"]), len(ckpt["classes"]))
        classifier.load_state_dict(ckpt["state"])
    else:
        weight = ckpt["state"]["weight"]
        classifier = nn.Linear(weight.shape[1], weight.shape[0])
        classifier.load_state_dict(ckpt["state"])
    classifier.eval()

    tokenizer, encoder = None, None
    if ckpt["embedding"].startswith("XLM-R"):
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
        encoder = AutoModel.from_pretrained("xlm-roberta-base")
        encoder.eval()

    return ckpt, classifier, tokenizer, encoder


def embed(texts, ckpt, tokenizer, encoder):
    if ckpt["embedding"] == "Word2Vec":
        index = {word: i for i, word in enumerate(ckpt["words"])}
        vectors = ckpt["vectors"].float()
        rows = []
        for text in texts:
            ids = [index[w] for w in text.split() if w in index]
            rows.append(vectors[ids].mean(0) if ids else torch.zeros(vectors.shape[1]))
        return torch.stack(rows)

    enc = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    hidden = encoder(**enc).last_hidden_state
    if ckpt["embedding"] == "XLM-R CLS":
        return hidden[:, 0]
    mask = enc["attention_mask"].unsqueeze(-1).float()
    return (hidden * mask).sum(1) / mask.sum(1)


def predict(texts):
    ckpt, classifier, tokenizer, encoder = load_model()
    progress = st.progress(0.0, text="Predicting...")
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            x = embed(texts[start:start + BATCH_SIZE], ckpt, tokenizer, encoder)
            x = (x - ckpt["mean"]) / ckpt["std"]
            probabilities.append(torch.softmax(classifier(x), dim=1))
            done = min(start + BATCH_SIZE, len(texts))
            progress.progress(done / len(texts), text=f"Predicted {done} of {len(texts)} clips")

    confidence, index = torch.cat(probabilities).max(dim=1)
    emotions = [ckpt["classes"][i] for i in index.tolist()]
    return emotions, confidence.numpy().round(3)


def read_csv(uploaded):
    try:
        data = pd.read_csv(uploaded, encoding="utf-8-sig")
    except Exception as error:
        st.error(f"Could not read the file as a UTF-8 CSV: {error}")
        st.stop()

    if "transcript" not in data.columns and "human_transcript" in data.columns:
        data = data.rename(columns={"human_transcript": "transcript"})

    missing = [c for c in ["start_s", "transcript"] if c not in data.columns]
    if missing:
        st.error(f"Missing column(s): {', '.join(missing)}. The CSV needs 'start_s' and 'transcript'.")
        st.stop()

    data["start_s"] = pd.to_numeric(data["start_s"], errors="coerce")
    data["transcript"] = data["transcript"].fillna("").astype(str).str.strip()

    usable = data["start_s"].notna() & (data["transcript"] != "")
    if (~usable).any():
        st.warning(f"Skipped {(~usable).sum()} row(s) with an empty transcript or invalid start_s.")
    data = data[usable].sort_values("start_s").reset_index(drop=True)

    if data.empty:
        st.error("No usable rows found in this file.")
        st.stop()
    return data


# ----------------------------------------------------------------------------
# Plots (same data logic, restyled for the dark theme)
# ----------------------------------------------------------------------------
TEXT = "#cfd3f5"


def style_axes(fig, ax):
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.tick_params(colors=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color((1, 1, 1, 0.25))


def plot_trends(data, classes, colors):
    bins = (data["start_s"] // 300).astype(int)
    shares = pd.crosstab(bins, data["emotion"], normalize="index")
    shares = shares.reindex(columns=[c for c in classes if c in shares.columns])
    shares.index = [f"{b * 5}-{b * 5 + 5}" for b in shares.index]

    fig, ax = plt.subplots(figsize=(10, 4))
    shares.plot(kind="bar", stacked=True, ax=ax, color=[colors[c] for c in shares.columns], width=0.9)
    ax.set_xlabel("Minutes")
    ax.set_ylabel("Share of clips")
    ax.set_ylim(0, 1)
    style_axes(fig, ax)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, labelcolor=TEXT)
    return fig


def plot_timeline(data, classes, colors):
    fig, ax = plt.subplots(figsize=(10, 4))
    positions = {c: i for i, c in enumerate(classes)}
    ax.scatter(data["start_s"] / 60, data["emotion"].map(positions),
               c=[colors[e] for e in data["emotion"]], s=20)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Minutes")
    ax.grid(alpha=0.2)
    style_axes(fig, ax)
    return fig


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <span class="tag">🎙️ Urdu · Emotion AI</span>
        <h1>Urdu Podcast Emotion Analyzer</h1>
        <p>Drop in a transcribed episode and see how the emotion moves from the first minute to the last.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### How it works")
    st.markdown("1. Upload your episode CSV\n2. The model labels every clip\n3. Explore the table and charts\n4. Download the predictions")
    st.markdown("### Required columns")
    st.markdown('<span class="chip">start_s</span><span class="chip">transcript</span>', unsafe_allow_html=True)
    st.caption("A column named `human_transcript` is also accepted in place of `transcript`.")

uploaded = st.file_uploader("Episode CSV", type="csv", help="One transcribed episode per file")
if uploaded is None:
    st.info("Upload a CSV with the columns `start_s` and `transcript` to get started.")
    st.stop()

data = read_csv(uploaded)
ckpt = load_model()[0]
with st.sidebar:
    st.markdown("### Model")
    st.markdown(
        f'<span class="chip">{ckpt["name"]}</span><span class="chip">{ckpt["embedding"]}</span>'
        f'<span class="chip">{ckpt["labels"]} labels</span>',
        unsafe_allow_html=True,
    )

key = (uploaded.name, uploaded.size, int(pd.util.hash_pandas_object(data).sum()))
if st.session_state.get("key") != key:
    start_time = time.time()
    emotions, confidence = predict(data["transcript"].tolist())
    st.session_state.update(key=key, emotions=emotions, confidence=confidence,
                            seconds=time.time() - start_time)

data["emotion"] = st.session_state["emotions"]
data["confidence"] = st.session_state["confidence"]

classes = ckpt["classes"]
colors = {c: plt.cm.tab20(i) for i, c in enumerate(classes)}

m1, m2, m3, m4 = st.columns(4)
m1.metric("Clips processed", len(data))
m2.metric("Time taken", f"{st.session_state['seconds']:.1f} s")
m3.metric("Most common emotion", data["emotion"].mode().iloc[0])
m4.metric("Average confidence", f"{data['confidence'].mean():.0%}")

st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)
tab_table, tab_trends, tab_timeline = st.tabs(["📋 Clips", "📊 Trends (5 min bins)", "⏱️ Timeline"])

with tab_table:
    table = data[["start_s", "transcript", "emotion", "confidence"]]
    st.dataframe(table, width="stretch")
    st.download_button("Download predictions as CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       "predictions.csv", "text/csv")

with tab_trends:
    st.pyplot(plot_trends(data, classes, colors), transparent=True)

with tab_timeline:
    st.pyplot(plot_timeline(data, classes, colors), transparent=True)
