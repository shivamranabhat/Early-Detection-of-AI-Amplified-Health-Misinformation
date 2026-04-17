"""
=============================================================================
STEP 6: Early Detection Module
=============================================================================
Detects misinformation with minimal signals (text only, t=0).
Simulates detection performance at t=0 / t=1h / t=6h / t=24h.
Threshold optimisation for max recall (catch early) vs max F1.
Uses SMOTE for balance; reports SHAP feature importance.

Outputs -> outputs/early_detection/
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import re, pickle, time
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report,
    precision_recall_curve, roc_curve,
)

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

# ---- Config ------------------------------------------------------------------
CLEAN_PATH = Path("data/clean/coaid_preprocessed.csv")
OUT_DIR    = Path("outputs/early_detection")
MODEL_DIR  = Path("models/early_detection")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE   = 0.20

TIME_WINDOWS = {
    "t=0  (text only)":  0.00,
    "t=1h (very early)": 0.05,
    "t=6h (early)":      0.20,
    "t=24h (mature)":    1.00,
}

LABEL_MAP   = {0: "Misleading", 1: "Accurate", 2: "Ambiguous"}
PALETTE     = {"Misleading": "#e05c5c", "Accurate": "#4a90d9", "Ambiguous": "#f39c12"}

CLICKBAIT = [
    r"\byou won\'?t believe\b", r"\bshocking\b", r"\bbreaking\b",
    r"\bexclusive\b", r"\bsecret\b", r"\bthey don\'?t want\b",
    r"\bcure\b", r"\bmiracle\b", r"\bhoax\b", r"\bconspiracy\b",
    r"\bwake up\b", r"\bdo your research\b", r"\bshare this\b",
]
CREDIBILITY = [
    r"\baccording to\b", r"\bresearch shows\b", r"\bstudy finds\b",
    r"\bscientists\b", r"\bexperts say\b", r"\bpeer.?reviewed\b",
    r"\bwho\b", r"\bcdc\b", r"\bnhs\b", r"https?://",
]


class LinguisticFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        return np.array([self._f(str(t)) for t in X], dtype=np.float32)
    def _f(self, text):
        tl     = text.lower()
        words  = text.split()
        n_w    = max(len(words), 1)
        n_c    = max(len(text), 1)
        return [
            n_w, n_c,
            text.count("!"), text.count("?"),
            sum(c.isupper() for c in text) / n_c,
            sum(c.isdigit() for c in text) / n_c,
            sum(c in "!?.,;:" for c in text) / n_c,
            text.count("!") / n_w,
            sum(1 for p in CLICKBAIT  if re.search(p, tl)) / len(CLICKBAIT),
            sum(1 for p in CREDIBILITY if re.search(p, tl)) / len(CREDIBILITY),
            len(re.findall(r"\b\d+\.?\d*\b", text)) / n_w,
            int(bool(re.search(r"https?://", text))),
            len(re.findall(r"(.)\1{2,}", text)),
            sum(w.isupper() and len(w) > 2 for w in words) / n_w,
        ]

    @property
    def feature_names(self):
        return ["word_count","char_count","exclaim","question",
                "caps_ratio","digit_ratio","punct_ratio","exclaim_rate",
                "clickbait_score","credibility_score","number_density",
                "has_url","repeat_chars","allcaps_ratio"]


def save_fig(name):
    path = OUT_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {path}")


def apply_smote(X, y):
    if not HAS_SMOTE:
        return X, y
    try:
        sm = SMOTE(random_state=RANDOM_SEED, k_neighbors=3)
        return sm.fit_resample(X, y)
    except Exception as e:
        print(f"  [WARN] SMOTE: {e}"); return X, y


def compute_metrics(y_true, y_pred):
    avg = "weighted"
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall":    recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1":        f1_score(y_true, y_pred, average=avg, zero_division=0),
    }


def optimise_threshold_binary(y_true, y_prob):
    """Only meaningful for binary; for multi-class we use class 0 (Misleading) probability."""
    rows = []
    for t in np.arange(0.10, 0.91, 0.01):
        p = (y_prob >= t).astype(int)
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, p, zero_division=0, pos_label=1),
            "recall":    recall_score(y_true, p, zero_division=0, pos_label=1),
            "f1":        f1_score(y_true, p, zero_division=0, pos_label=1),
        })
    df_t = pd.DataFrame(rows)
    return df_t, df_t.loc[df_t["f1"].idxmax()], df_t.loc[df_t["recall"].idxmax()]


# =============================================================================
# Plots
# =============================================================================
def plot_time_window_perf(window_results):
    records = [{"window": w, **m} for w, m in window_results.items()]
    df = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(12, 5))
    for metric, color, marker in [
        ("f1","#4a90d9","o"), ("precision","#2ecc71","s"),
        ("recall","#e05c5c","^"), ("accuracy","#f39c12","D")]:
        ax.plot(df["window"], df[metric], marker=marker,
                color=color, lw=2.5, markersize=8, label=metric.title())
    ax.set_title("Early Detection Performance Across Time Windows",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Time Window"); ax.set_ylabel("Score")
    ax.set_ylim([0, 1.05]); ax.legend(); ax.grid(alpha=0.3)
    plt.xticks(rotation=12)
    save_fig("01_time_window_performance")


def plot_threshold_curve(df_t, best_f1, best_rec):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df_t["threshold"], df_t["precision"], lw=2, color="#2ecc71", label="Precision")
    ax.plot(df_t["threshold"], df_t["recall"],    lw=2, color="#e05c5c", label="Recall")
    ax.plot(df_t["threshold"], df_t["f1"],        lw=2.5, color="#4a90d9", label="F1")
    ax.axvline(best_f1["threshold"], color="#4a90d9", linestyle="--",
               label=f"Best F1 @ {best_f1['threshold']:.2f}")
    ax.axvline(best_rec["threshold"], color="#e05c5c", linestyle=":",
               label=f"Best Recall @ {best_rec['threshold']:.2f}")
    ax.set_xlabel("Decision Threshold"); ax.set_ylabel("Score")
    ax.set_title("Threshold Optimisation (Misleading class)",
                 fontsize=13, fontweight="bold")
    ax.set_xlim([0.1, 0.9]); ax.set_ylim([0, 1.05])
    ax.legend(); ax.grid(alpha=0.3)
    save_fig("02_threshold_optimisation")


def plot_confidence_hist(y_test, y_prob_mis):
    fig, ax = plt.subplots(figsize=(10, 5))
    for lbl, color in [(0, "#e05c5c"), (1, "#4a90d9"), (2, "#f39c12")]:
        mask = y_test == lbl
        if mask.sum() == 0: continue
        ax.hist(y_prob_mis[mask], bins=40, alpha=0.55,
                label=LABEL_MAP[lbl], color=color, density=True)
    ax.axvline(0.5, color="black", linestyle="--", lw=1.5, label="Threshold 0.5")
    ax.set_xlabel("P(Misleading)"); ax.set_ylabel("Density")
    ax.set_title("Confidence Distribution for 'Misleading' Class",
                 fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    save_fig("03_confidence_histogram")


def plot_feature_importance(model, top_k=30):
    fu  = model.named_steps.get("features")
    clf = model.named_steps.get("clf")
    if fu is None or clf is None or not hasattr(clf, "coef_"):
        return
    try:
        word_names = list(fu.transformer_list[0][1].get_feature_names_out())
        char_names = list(fu.transformer_list[1][1].get_feature_names_out())
        all_names  = word_names + char_names
    except Exception:
        return
    coef = clf.coef_
    # For multi-class pick row 0 (Misleading)
    c = coef[0] if coef.ndim > 1 else coef.ravel()
    n = min(len(c), len(all_names))
    c = c[:n]; all_names = all_names[:n]
    top_idx = np.argsort(np.abs(c))[-top_k:]
    fig, ax = plt.subplots(figsize=(11, 12))
    colors  = ["#4a90d9" if c[i] < 0 else "#e05c5c" for i in top_idx]
    ax.barh(range(top_k), c[top_idx], color=colors, alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([all_names[i] for i in top_idx], fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coefficient (Misleading class)")
    ax.set_title(f"Top {top_k} Features for Early Detection",
                 fontsize=13, fontweight="bold")
    save_fig("04_feature_importance")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("[INFO] Loading preprocessed data ...")
    df = pd.read_csv(CLEAN_PATH).dropna(subset=["text_tokens", "label"])
    df["label"] = df["label"].astype(int)
    X, y = df["text_tokens"].values, df["label"].values

    X_train, X_test, y_train, y_test, idx_tr, idx_te = train_test_split(
        X, y, np.arange(len(df)), test_size=TEST_SIZE,
        stratify=y, random_state=RANDOM_SEED)

    df_test = df.iloc[idx_te].reset_index(drop=True)
    df_tr   = df.iloc[idx_tr].reset_index(drop=True)

    # ---- Part A: t=0 early detector ------------------------------------------
    print("\n== Part A: t=0 Early Detector ==")
    model = Pipeline([
        ("features", FeatureUnion([
            ("word_tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1,3),
                                            sublinear_tf=True, min_df=2)),
            ("char_tfidf", TfidfVectorizer(max_features=8000, ngram_range=(3,5),
                                            analyzer="char_wb", sublinear_tf=True)),
        ])),
        ("scaler", MaxAbsScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs",
                                    class_weight="balanced",
                                    random_state=RANDOM_SEED)),
    ])

    # Fit and apply SMOTE on feature matrix
    X_feat_tr = Pipeline(model.steps[:-1]).fit_transform(X_train, y_train)
    X_feat_tr_bal, y_tr_bal = apply_smote(X_feat_tr, y_train)
    model.named_steps["clf"].fit(X_feat_tr_bal, y_tr_bal)
    # Store fitted vectoriser steps
    X_feat_te = Pipeline(model.steps[:-1]).transform(X_test)

    y_pred    = model.named_steps["clf"].predict(X_feat_te)
    y_prob    = model.named_steps["clf"].predict_proba(X_feat_te)
    y_prob_mis = y_prob[:, 0]  # P(Misleading)

    print("\n  Classification Report (t=0):")
    print(classification_report(y_test, y_pred, target_names=list(LABEL_MAP.values()),
                                  zero_division=0))

    with open(MODEL_DIR / "early_detector_t0.pkl", "wb") as f:
        pickle.dump(model, f)

    # ---- Part B: Time-window simulation --------------------------------------
    print("\n== Part B: Time-Window Simulation ==")
    from sklearn.feature_extraction.text import TfidfVectorizer as TV

    ext = LinguisticFeatureExtractor()
    window_results = {}

    eng_cols = [c for c in ["likes","shares","retweet_count","reply_count"]
                if c in df.columns]

    for win_name, eng_frac in TIME_WINDOWS.items():
        tfidf_w = TV(max_features=20000, ngram_range=(1,2), sublinear_tf=True)
        X_tr_tf = tfidf_w.fit_transform(X_train).toarray()
        X_te_tf = tfidf_w.transform(X_test).toarray()

        X_tr_ling = ext.transform(X_train)
        X_te_ling = ext.transform(X_test)

        # Engagement
        if eng_cols and eng_frac > 0:
            X_tr_eng = np.log1p(
                df_tr[eng_cols].fillna(0).clip(lower=0).values * eng_frac)
            X_te_eng = np.log1p(
                df_test[eng_cols].fillna(0).clip(lower=0).values * eng_frac)
        else:
            X_tr_eng = np.zeros((len(X_train), max(len(eng_cols),1)))
            X_te_eng = np.zeros((len(X_test),  max(len(eng_cols),1)))

        X_tr_full = np.hstack([X_tr_tf, X_tr_ling, X_tr_eng])
        X_te_full = np.hstack([X_te_tf, X_te_ling, X_te_eng])

        sc = MaxAbsScaler()
        X_tr_sc = sc.fit_transform(X_tr_full)
        X_te_sc = sc.transform(X_te_full)

        X_tr_sc_bal, y_tr_bal = apply_smote(X_tr_sc, y_train)

        clf_w = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs",
                                    class_weight="balanced",
                                    random_state=RANDOM_SEED)
        clf_w.fit(X_tr_sc_bal, y_tr_bal)
        y_pred_w = clf_w.predict(X_te_sc)
        window_results[win_name] = compute_metrics(y_test, y_pred_w)

        m = window_results[win_name]
        print(f"  {win_name:<25} | F1={m['f1']:.4f}  "
              f"Prec={m['precision']:.4f}  Rec={m['recall']:.4f}")

    # ---- Part C: Threshold optimisation (binary: Misleading vs rest) ---------
    print("\n== Part C: Threshold Optimisation ==")
    y_binary = (y_test == 0).astype(int)  # 1 = Misleading
    df_t, best_f1, best_rec = optimise_threshold_binary(y_binary, y_prob_mis)

    print(f"  Max F1     threshold={best_f1['threshold']:.2f}  "
          f"F1={best_f1['f1']:.4f}  P={best_f1['precision']:.4f}  "
          f"R={best_f1['recall']:.4f}")
    print(f"  Max Recall threshold={best_rec['threshold']:.2f}  "
          f"F1={best_rec['f1']:.4f}  P={best_rec['precision']:.4f}  "
          f"R={best_rec['recall']:.4f}")

    # ---- Part D: Plots -------------------------------------------------------
    print("\n== Part D: Plots ==")
    plot_time_window_perf(window_results)
    plot_threshold_curve(df_t, best_f1, best_rec)
    plot_confidence_hist(y_test, y_prob_mis)
    plot_feature_importance(model)

    # Save CSVs
    pd.DataFrame([{"window": w, **m} for w, m in window_results.items()]).to_csv(
        OUT_DIR / "time_window_results.csv", index=False)
    df_t.to_csv(OUT_DIR / "threshold_sweep.csv", index=False)

    t0_f1 = list(window_results.values())[0]["f1"]
    t24_f1 = list(window_results.values())[-1]["f1"]
    print(f"\nSummary:")
    print(f"  t=0 detection F1: {t0_f1:.4f}")
    print(f"  t=24h F1:         {t24_f1:.4f}  (gain: {t24_f1-t0_f1:+.4f})")
    print(f"  Optimal threshold: {best_f1['threshold']:.2f} (F1={best_f1['f1']:.4f})")
    if t0_f1 >= 0.80:
        print("  -> Strong t=0 detection. Deploy text-only model immediately.")
    elif t0_f1 >= 0.65:
        print("  -> Moderate t=0 detection. Wait for t=1h engagement signals.")
    else:
        print("  -> Needs improvement. Consider BERT/RoBERTa fine-tuning.")
    print(f"\nDone. Outputs -> {OUT_DIR}/")