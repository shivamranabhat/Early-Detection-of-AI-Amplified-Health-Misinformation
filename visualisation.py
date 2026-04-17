"""
=============================================================================
STEP 5: Visualization and Knowledge Presentation
=============================================================================
All charts saved as PNG to outputs/dashboard/

Charts produced:
  01_volume_over_time.png       - Misinformation volume per class over time
  02_volume_stacked.png         - Stacked bar chart of post volumes
  03_sentiment_trend.png        - VADER sentiment trend over time
  04_engagement_dashboard.png   - Engagement metrics by class (box plots)
  05_topic_clusters.png         - Topic cluster projection (TF-IDF + SVD)
  06_spread_heatmap.png         - Spread heatmap (log engagement x time)
  07_model_kpis.png             - Model F1-score comparison bar chart
  08_radar_chart.png            - Model comparison radar chart

CSV exports for Tableau:
  tableau_volume_over_time.csv
  tableau_sentiment_trend.csv
  tableau_engagement.csv
  tableau_topic_clusters.csv
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

# ---- Config ------------------------------------------------------------------
CLEAN_PATH = Path("data/clean/coaid_preprocessed.csv")
EVAL_DIR   = Path("outputs/evaluation")
DASH_DIR   = Path("outputs/dashboard")
DASH_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP   = {0: "Misleading", 1: "Accurate", 2: "Ambiguous"}
PALETTE     = {"Misleading": "#e05c5c", "Accurate": "#4a90d9", "Ambiguous": "#f39c12"}
DATE_ORDER  = ["05-01-2020", "07-01-2020", "09-01-2020", "11-01-2020"]
DATE_LABELS = {
    "05-01-2020": "May 2020",
    "07-01-2020": "Jul 2020",
    "09-01-2020": "Sep 2020",
    "11-01-2020": "Nov 2020",
}

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#30363d",
    "legend.facecolor": "#21262d",
    "legend.edgecolor": "#30363d",
})


def save_fig(name):
    path = DASH_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=plt.rcParams["figure.facecolor"])
    plt.close()
    print(f"  [SAVED] {path}")


# =============================================================================
# 5.1  Volume over time
# =============================================================================
def plot_volume_over_time(df):
    df = df.copy()
    df["class_name"] = df["label"].map(LABEL_MAP)
    df["date_label"] = df["source_folder"].map(DATE_LABELS)

    pivot = (df.groupby(["source_folder", "date_label", "class_name"])
               .size().reset_index(name="count")
               .sort_values("source_folder"))

    # Line chart
    fig, ax = plt.subplots(figsize=(12, 5))
    for cls, color in PALETTE.items():
        sub = pivot[pivot["class_name"] == cls]
        ax.plot(sub["date_label"], sub["count"],
                marker="o", color=color, label=cls, lw=2.5, markersize=8)
        ax.fill_between(sub["date_label"], sub["count"],
                        alpha=0.1, color=color)
    ax.set_title("Misinformation Volume Over Time",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Dataset Version"); ax.set_ylabel("Post Count")
    ax.legend(); ax.grid(alpha=0.3)
    save_fig("01_volume_over_time")

    # Stacked bar chart
    classes     = list(LABEL_MAP.values())
    date_lbls   = [DATE_LABELS[d] for d in DATE_ORDER]
    bar_data    = {cls: [] for cls in classes}
    for d in DATE_ORDER:
        dl = DATE_LABELS[d]
        for cls in classes:
            val = pivot.loc[
                (pivot["date_label"] == dl) &
                (pivot["class_name"] == cls), "count"]
            bar_data[cls].append(int(val.values[0]) if len(val) else 0)

    fig, ax = plt.subplots(figsize=(10, 5))
    bottoms = np.zeros(len(date_lbls))
    for cls in classes:
        vals = np.array(bar_data[cls])
        ax.bar(date_lbls, vals, bottom=bottoms,
               color=PALETTE[cls], label=cls, alpha=0.85)
        bottoms += vals
    ax.set_title("Post Volume - Stacked Bar",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Dataset Version"); ax.set_ylabel("Post Count")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    save_fig("02_volume_stacked")

    pivot.to_csv(DASH_DIR / "tableau_volume_over_time.csv", index=False)


# =============================================================================
# 5.2  VADER Sentiment trend
# =============================================================================
def plot_sentiment_trend(df):
    if "vader_compound" not in df.columns:
        print("[INFO] No VADER scores - skipping (run 02_eda.py first)")
        return

    df = df.copy()
    df["class_name"] = df["label"].map(LABEL_MAP)
    df["date_label"] = df["source_folder"].map(DATE_LABELS)

    sent = (df.groupby(["source_folder", "date_label", "class_name"])
              ["vader_compound"].mean().reset_index()
              .sort_values("source_folder"))

    fig, ax = plt.subplots(figsize=(12, 5))
    for cls, color in PALETTE.items():
        sub = sent[sent["class_name"] == cls]
        ax.plot(sub["date_label"], sub["vader_compound"],
                marker="o", color=color, label=cls, lw=2.5, markersize=8)
    ax.axhline(0, color="#8b949e", linestyle="--", lw=1.5, alpha=0.7)
    ax.set_title("VADER Sentiment Trend by Class",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Dataset Version")
    ax.set_ylabel("Avg Compound Sentiment")
    ax.legend(); ax.grid(alpha=0.3)
    save_fig("03_sentiment_trend")

    sent.to_csv(DASH_DIR / "tableau_sentiment_trend.csv", index=False)


# =============================================================================
# 5.3  Engagement metrics
# =============================================================================
def plot_engagement_dashboard(df):
    eng_cols = [c for c in ["engagement_score", "retweet_count",
                             "reply_count", "likes"] if c in df.columns]
    if not eng_cols:
        print("[INFO] No engagement columns found - skipping")
        return

    df = df.copy()
    df["class_name"] = df["label"].map(LABEL_MAP)

    fig, axes = plt.subplots(1, len(eng_cols),
                              figsize=(6 * len(eng_cols), 5))
    if len(eng_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, eng_cols):
        tmp = df.copy()
        tmp[col] = np.log1p(tmp[col].clip(lower=0).fillna(0))
        sns.boxplot(data=tmp, x="class_name", y=col,
                    palette=list(PALETTE.values()),
                    order=list(LABEL_MAP.values()),
                    ax=ax, showfliers=False)
        ax.set_title(col.replace("_", " ").title(),
                     fontsize=11, fontweight="bold")
        ax.set_xlabel(""); ax.set_ylabel(f"log(1 + {col})")
        ax.tick_params(axis="x", rotation=15)

    plt.suptitle("Engagement Metrics by Class (log scale)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("04_engagement_dashboard")

    df[["class_name"] + eng_cols].to_csv(
        DASH_DIR / "tableau_engagement.csv", index=False)


# =============================================================================
# 5.4  Topic cluster projection
# =============================================================================
def plot_topic_clusters(df):
    print("[INFO] Computing topic cluster projection (TF-IDF + SVD) ...")
    sample = df.sample(min(2000, len(df)), random_state=42).copy()
    sample["class_name"] = sample["label"].map(LABEL_MAP)

    try:
        vec  = TfidfVectorizer(max_features=5000, stop_words="english")
        X    = vec.fit_transform(sample["text_tokens"].fillna(""))
        svd  = TruncatedSVD(n_components=2, random_state=42)
        proj = svd.fit_transform(X)
        sample["x"] = proj[:, 0]
        sample["y"] = proj[:, 1]

        fig, ax = plt.subplots(figsize=(10, 8))
        for cls, color in PALETTE.items():
            sub = sample[sample["class_name"] == cls]
            ax.scatter(sub["x"], sub["y"], alpha=0.4, s=12,
                       color=color, label=cls)
        ax.set_title("Topic Cluster Projection (TF-IDF + SVD)",
                     fontsize=13, fontweight="bold", pad=15)
        ax.set_xlabel("Component 1"); ax.set_ylabel("Component 2")
        ax.legend(); ax.grid(alpha=0.2)
        save_fig("05_topic_clusters")

        sample[["class_name", "x", "y"]].to_csv(
            DASH_DIR / "tableau_topic_clusters.csv", index=False)

    except Exception as e:
        print(f"[WARN] Topic cluster plot failed: {e}")


# =============================================================================
# 5.5  Spread heatmap
# =============================================================================
def plot_spread_heatmap(df):
    eng_cols = [c for c in ["retweet_count", "reply_count",
                             "likes", "shares"] if c in df.columns]
    if not eng_cols:
        print("[INFO] No engagement columns for spread heatmap - skipping")
        return

    df = df.copy()
    df["class_name"] = df["label"].map(LABEL_MAP)
    df["date_label"] = df["source_folder"].map(DATE_LABELS)

    pivot = (df.groupby(["date_label", "class_name"])[eng_cols]
               .mean().reset_index())
    for col in eng_cols:
        pivot[col] = np.log1p(pivot[col].fillna(0))

    classes   = list(LABEL_MAP.values())
    date_lbls = [DATE_LABELS[d] for d in DATE_ORDER
                 if DATE_LABELS[d] in pivot["date_label"].values]

    fig, axes = plt.subplots(1, len(eng_cols),
                              figsize=(5 * len(eng_cols), 4))
    if len(eng_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, eng_cols):
        # Build z-matrix: rows = classes, cols = dates
        z = []
        for cls in classes:
            row = []
            for dl in date_lbls:
                val = pivot.loc[
                    (pivot["class_name"] == cls) &
                    (pivot["date_label"] == dl), col]
                row.append(float(val.values[0]) if len(val) else 0.0)
            z.append(row)

        mat = pd.DataFrame(z, index=classes, columns=date_lbls)
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="Reds",
                    ax=ax, linewidths=0.5, linecolor="#30363d",
                    cbar_kws={"shrink": 0.8})
        ax.set_title(col.replace("_", " ").title(),
                     fontsize=11, fontweight="bold")
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=30)

    plt.suptitle("Misinformation Spread Heatmap (log engagement)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("06_spread_heatmap")


# =============================================================================
# 5.6  Model KPIs bar chart
# =============================================================================
def plot_model_kpis(summary_df):
    sorted_df = summary_df.sort_values("f1", ascending=True)
    colors    = plt.cm.RdYlGn(
        np.linspace(0.2, 0.9, len(sorted_df)))

    fig, ax = plt.subplots(figsize=(10, max(4, len(sorted_df) * 0.8)))
    bars = ax.barh(
        sorted_df["model"].str.replace("_", " ").str.title(),
        sorted_df["f1"], color=colors, edgecolor="#30363d", height=0.6)

    # Value labels on bars
    for bar, val in zip(bars, sorted_df["f1"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9, color="#c9d1d9")

    ax.set_xlim([0, min(1.15, sorted_df["f1"].max() + 0.1)])
    ax.set_title("Model F1-Score Comparison",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("F1-Score (Weighted)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    save_fig("07_model_kpis")


# =============================================================================
# 5.7  Radar chart
# =============================================================================
def plot_radar_chart(summary_df):
    metrics = [c for c in ["accuracy", "precision", "recall",
                            "f1", "roc_auc"]
               if c in summary_df.columns]
    if len(metrics) < 3:
        print("[INFO] Not enough metrics for radar chart - skipping")
        return

    n      = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8),
                            subplot_kw=dict(polar=True))
    ax.set_facecolor("#161b22")
    fig.patch.set_facecolor("#0d1117")

    colors = ["#4a90d9", "#e05c5c", "#2ecc71",
              "#f39c12", "#9b59b6", "#1abc9c"]

    for (_, row), color in zip(summary_df.iterrows(), colors):
        vals  = [float(row.get(m, 0)) for m in metrics]
        vals += vals[:1]
        ax.plot(angles, vals, lw=2, color=color,
                label=str(row["model"]).replace("_", " ").title())
        ax.fill(angles, vals, alpha=0.1, color=color)

    ax.set_thetagrids(
        np.degrees(angles[:-1]),
        [m.replace("_", " ").title() for m in metrics],
        fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_rlabel_position(30)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.grid(color="#30363d", alpha=0.6)
    ax.spines["polar"].set_color("#30363d")

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1),
              fontsize=9)
    ax.set_title("Model Comparison Radar Chart",
                 fontsize=13, fontweight="bold", pad=20, color="#c9d1d9")

    plt.tight_layout()
    save_fig("08_radar_chart")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":

    print("[INFO] Loading data ...")
    df = pd.read_csv(CLEAN_PATH)

    # Use EDA-enriched version if available (has VADER scores)
    enriched = Path("data/clean/coaid_eda_enriched.csv")
    if enriched.exists():
        df = pd.read_csv(enriched)
        print("[INFO] Using EDA-enriched dataset (includes VADER scores)")

    # Load model evaluation summary
    summary_path = EVAL_DIR / "final_summary.csv"
    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
        print(f"[INFO] Loaded model summary: {len(summary_df)} models")
    else:
        print("[WARN] No evaluation summary found - run 04_model_evaluation.py first")
        summary_df = pd.DataFrame([{
            "model": "placeholder", "accuracy": 0,
            "precision": 0, "recall": 0, "f1": 0, "roc_auc": 0}])

    print("\n-- 5.1  Volume Over Time --")
    plot_volume_over_time(df)

    print("-- 5.2  Sentiment Trend --")
    plot_sentiment_trend(df)

    print("-- 5.3  Engagement Dashboard --")
    plot_engagement_dashboard(df)

    print("-- 5.4  Topic Clusters --")
    plot_topic_clusters(df)

    print("-- 5.5  Spread Heatmap --")
    plot_spread_heatmap(df)

    print("-- 5.6  Model KPIs --")
    plot_model_kpis(summary_df)

    print("-- 5.7  Radar Chart --")
    plot_radar_chart(summary_df)

    print(f"\nDone. All charts saved to: {DASH_DIR.resolve()}")
    print("\nFiles saved:")
    for f in sorted(DASH_DIR.glob("*.png")):
        print(f"  {f.name}")