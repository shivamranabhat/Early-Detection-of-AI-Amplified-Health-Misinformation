"""
=============================================================================
STEP 2: Exploratory Data Analysis
=============================================================================
Methodology:
  - VADER sentiment analysis (suited for social media text)
  - Frequency analysis and n-gram techniques (unigrams, bigrams, trigrams)
  - Topic distribution and engagement behaviour per label class
  - Information diffusion: repost/comment patterns
  - Visualisations: Matplotlib + Seaborn

Outputs -> outputs/eda/
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# VADER
try:
    import nltk
    nltk.download("vader_lexicon", quiet=True)
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    VADER = SentimentIntensityAnalyzer()
    HAS_VADER = True
except Exception:
    HAS_VADER = False
    print("[WARN] VADER not available - skipping sentiment")

# WordCloud
try:
    from wordcloud import WordCloud
    HAS_WC = True
except ImportError:
    HAS_WC = False

# ---- Config ------------------------------------------------------------------
CLEAN_PATH = Path("data/clean/coaid_preprocessed.csv")
OUT_DIR    = Path("outputs/eda")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP  = {0: "Misleading", 1: "Accurate", 2: "Ambiguous"}
PALETTE    = {"Misleading": "#e05c5c", "Accurate": "#4a90d9", "Ambiguous": "#f39c12"}
ORDER      = ["Misleading", "Accurate", "Ambiguous"]


def save_fig(name):
    path = OUT_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {path}")


def label_col(df):
    return df["label"].map(LABEL_MAP)


# =============================================================================
# 2.1  Class distribution
# =============================================================================
def plot_class_distribution(df):
    counts = label_col(df).value_counts().reindex(ORDER, fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Class Distribution (3-Class Labels)", fontsize=15, fontweight="bold")

    colors = [PALETTE[l] for l in ORDER]
    axes[0].bar(counts.index, counts.values, color=colors, edgecolor="white")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold")
    axes[0].set_ylabel("Count"); axes[0].set_xlabel("Label")

    axes[1].pie(counts.values, labels=counts.index, colors=colors,
                autopct="%1.1f%%", startangle=140)
    axes[1].set_title("Proportion")

    save_fig("01_class_distribution")


# =============================================================================
# 2.2  VADER Sentiment Analysis
# =============================================================================
def compute_vader_sentiment(df):
    if not HAS_VADER:
        return df
    print("[INFO] Computing VADER sentiment scores ...")
    scores = df["text_clean"].fillna("").apply(
        lambda t: VADER.polarity_scores(str(t)))
    df = df.copy()
    df["vader_pos"]      = scores.apply(lambda s: s["pos"])
    df["vader_neg"]      = scores.apply(lambda s: s["neg"])
    df["vader_neu"]      = scores.apply(lambda s: s["neu"])
    df["vader_compound"] = scores.apply(lambda s: s["compound"])
    return df


def plot_vader_sentiment(df):
    if "vader_compound" not in df.columns:
        print("[INFO] Skipping VADER plots (scores not computed)")
        return
    df = df.copy()
    df["class_name"] = label_col(df)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("VADER Sentiment Analysis by Label Class",
                 fontsize=14, fontweight="bold")

    for ax, col, title in zip(axes,
        ["vader_compound", "vader_pos", "vader_neg"],
        ["Compound Score (-1 Negative, +1 Positive)",
         "Positive Score", "Negative Score"]):
        sns.violinplot(data=df, x="class_name", y=col, order=ORDER,
                       palette=list(PALETTE.values()), ax=ax, inner="quartile")
        ax.set_title(title); ax.set_xlabel(""); ax.set_ylabel(col)

    save_fig("02_vader_sentiment")

    # Sentiment distribution bar
    fig, ax = plt.subplots(figsize=(10, 5))
    for cls in ORDER:
        sub = df[df["class_name"] == cls]["vader_compound"]
        ax.hist(sub, bins=40, alpha=0.55, label=cls, color=PALETTE[cls], density=True)
    ax.axvline(0, color="black", linestyle="--", lw=1.5)
    ax.set_title("VADER Compound Score Distribution by Class",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Compound Sentiment Score"); ax.set_ylabel("Density")
    ax.legend(); ax.grid(alpha=0.3)
    save_fig("03_vader_compound_distribution")

    # Summary stats
    print("\n-- VADER Sentiment Summary -------------------------------------------")
    print(df.groupby("class_name")[
        ["vader_compound","vader_pos","vader_neg","vader_neu"]
    ].mean().round(4).to_string())


# =============================================================================
# 2.3  N-gram Frequency Analysis
# =============================================================================
def get_top_ngrams(texts, n, top_k=20):
    vec = CountVectorizer(ngram_range=(n, n), stop_words="english",
                          max_features=10000)
    X   = vec.fit_transform(texts.dropna())
    counts = X.sum(axis=0).A1
    vocab  = vec.get_feature_names_out()
    return (pd.DataFrame({"ngram": vocab, "count": counts})
              .nlargest(top_k, "count").reset_index(drop=True))


def plot_ngrams(df, n=1, top_k=20):
    title_map = {1: "Unigrams", 2: "Bigrams", 3: "Trigrams"}
    label = title_map.get(n, f"{n}-grams")

    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    fig.suptitle(f"Top {top_k} {label} per Label Class",
                 fontsize=15, fontweight="bold")

    for ax, lbl, color in zip(axes,
        [0, 1, 2],
        [PALETTE["Misleading"], PALETTE["Accurate"], PALETTE["Ambiguous"]]):
        subset = df[df["label"] == lbl]["text_tokens"].dropna()
        if len(subset) == 0:
            ax.set_visible(False); continue
        ng = get_top_ngrams(subset, n, top_k)
        sns.barplot(data=ng, y="ngram", x="count", color=color, ax=ax)
        ax.set_title(f"{LABEL_MAP[lbl]} - Top {label}")
        ax.set_xlabel("Frequency"); ax.set_ylabel("")

    plt.tight_layout()
    save_fig(f"04_top_{label.lower()}")


# =============================================================================
# 2.4  Text Length & Metadata
# =============================================================================
def plot_text_metadata(df):
    df = df.copy()
    df["class_name"] = label_col(df)

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("Text & Metadata Features by Label Class",
                 fontsize=15, fontweight="bold")

    meta_cols = [
        ("word_count",        "Word Count"),
        ("char_count",        "Character Count"),
        ("token_count",       "Token Count"),
        ("exclamation_count", "Exclamation Marks"),
        ("caps_ratio",        "Caps Ratio"),
        ("engagement_score",  "Engagement Score"),
    ]
    for ax, (col, title) in zip(axes.flatten(), meta_cols):
        if col not in df.columns:
            ax.set_visible(False); continue
        plot_df = df.copy()
        if col == "engagement_score":
            plot_df[col] = np.log1p(plot_df[col])
            title = "log(1+Engagement)"
        sns.boxplot(data=plot_df, x="class_name", y=col, order=ORDER,
                    palette=list(PALETTE.values()), ax=ax, showfliers=False)
        ax.set_title(title); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    save_fig("05_text_metadata")


# =============================================================================
# 2.5  Information Diffusion (repost / comment patterns)
# =============================================================================
def plot_diffusion(df):
    diffusion_cols = [c for c in ["retweet_count", "reply_count",
                                   "shares", "likes"] if c in df.columns]
    if not diffusion_cols:
        print("[INFO] No diffusion columns found - skipping diffusion plot")
        return

    df = df.copy()
    df["class_name"] = label_col(df)

    fig, axes = plt.subplots(1, len(diffusion_cols),
                              figsize=(6 * len(diffusion_cols), 6))
    if len(diffusion_cols) == 1:
        axes = [axes]
    fig.suptitle("Information Diffusion Patterns by Class",
                 fontsize=14, fontweight="bold")

    for ax, col in zip(axes, diffusion_cols):
        tmp = df.copy()
        tmp[f"log_{col}"] = np.log1p(tmp[col].clip(lower=0).fillna(0))
        sns.boxplot(data=tmp, x="class_name", y=f"log_{col}", order=ORDER,
                    palette=list(PALETTE.values()), ax=ax, showfliers=False)
        ax.set_title(f"log(1+{col.replace('_',' ').title()})")
        ax.set_xlabel(""); ax.tick_params(axis="x", rotation=15)

    save_fig("06_diffusion_patterns")

    # Diffusion velocity: misleading vs accurate median comparison
    print("\n-- Diffusion Medians -------------------------------------------------")
    for col in diffusion_cols:
        medians = df.groupby("class_name")[col].median()
        print(f"  {col}: {medians.to_dict()}")


# =============================================================================
# 2.6  Temporal spread
# =============================================================================
def plot_temporal(df):
    df = df.copy()
    df["class_name"] = label_col(df)
    pivot = (df.groupby(["source_folder", "class_name"])
               .size().reset_index(name="count"))

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=pivot, x="source_folder", y="count",
                hue="class_name", hue_order=ORDER,
                palette=list(PALETTE.values()), ax=ax)
    ax.set_title("Temporal Distribution of Posts by Label Class",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Dataset Version"); ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=15)
    save_fig("07_temporal_distribution")


# =============================================================================
# 2.7  Word Clouds
# =============================================================================
def plot_wordclouds(df):
    if not HAS_WC:
        print("[INFO] wordcloud not installed - skipping")
        return
    cmaps = {0: "Reds", 1: "Blues", 2: "Oranges"}
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    fig.suptitle("Word Clouds per Label Class", fontsize=15, fontweight="bold")
    for ax, lbl in zip(axes, [0, 1, 2]):
        text = " ".join(df[df["label"] == lbl]["text_tokens"].dropna())
        if not text.strip():
            ax.set_visible(False); continue
        wc = WordCloud(width=700, height=350, background_color="white",
                       colormap=cmaps[lbl], max_words=120).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off"); ax.set_title(LABEL_MAP[lbl], fontsize=13)
    save_fig("08_wordclouds")


# =============================================================================
# 2.8  LDA Topic Modelling
# =============================================================================
def plot_lda_topics(df, n_topics=5, top_words=10):
    print("[INFO] Fitting LDA topic model ...")
    vec = CountVectorizer(max_features=5000, stop_words="english", min_df=3)
    try:
        X = vec.fit_transform(df["text_tokens"].dropna())
    except Exception as e:
        print(f"[WARN] LDA skipped: {e}"); return

    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42,
                                     max_iter=15)
    lda.fit(X)
    vocab = vec.get_feature_names_out()

    fig, axes = plt.subplots(1, n_topics, figsize=(5 * n_topics, 6))
    fig.suptitle("LDA Topic Words (All Posts)", fontsize=14, fontweight="bold")
    for i, (ax, comp) in enumerate(zip(axes, lda.components_)):
        top_idx = comp.argsort()[-top_words:]
        words   = [vocab[j] for j in top_idx]
        scores  = comp[top_idx]
        ax.barh(words, scores, color="#4a90d9", alpha=0.8)
        ax.set_title(f"Topic {i+1}"); ax.set_xlabel("Weight")
    plt.tight_layout()
    save_fig("09_lda_topics")


# =============================================================================
# 2.9  Correlation heatmap
# =============================================================================
def plot_correlation(df):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c not in ["binary_label"]]
    if len(num_cols) < 3:
        return
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(max(8, len(num_cols)),
                                    max(6, len(num_cols) - 1)))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
    save_fig("10_correlation_heatmap")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print(f"[INFO] Loading {CLEAN_PATH} ...")
    df = pd.read_csv(CLEAN_PATH)
    print(f"[INFO] Loaded {len(df):,} rows")

    print("\n-- 2.1  Class Distribution --")
    plot_class_distribution(df)

    print("-- 2.2  VADER Sentiment --")
    df = compute_vader_sentiment(df)
    plot_vader_sentiment(df)

    print("-- 2.3  N-gram Frequency Analysis --")
    plot_ngrams(df, n=1)
    plot_ngrams(df, n=2)
    plot_ngrams(df, n=3)

    print("-- 2.4  Text & Metadata --")
    plot_text_metadata(df)

    print("-- 2.5  Information Diffusion --")
    plot_diffusion(df)

    print("-- 2.6  Temporal Distribution --")
    plot_temporal(df)

    print("-- 2.7  Word Clouds --")
    plot_wordclouds(df)

    print("-- 2.8  LDA Topics --")
    plot_lda_topics(df)

    print("-- 2.9  Correlation Heatmap --")
    plot_correlation(df)

    enriched = Path("data/clean/coaid_eda_enriched.csv")
    df.drop(columns=["tokens"], errors="ignore").to_csv(enriched, index=False)
    print(f"\n[INFO] EDA-enriched dataset saved -> {enriched}")
    print("\nDone. Proceed to 03_model_training.py")