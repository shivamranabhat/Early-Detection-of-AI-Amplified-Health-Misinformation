"""
=============================================================================
STEP 4: Model Evaluation and Validation
=============================================================================
Methodology:
  - Accuracy, Precision, Recall, F1-score, AUC (multi-class OVR)
  - SMOTE already applied during training; results here are on unseen test set
  - SHAP explainability (global feature importance + summary plot)
  - LIME local explanations (per-instance interpretation)
  - Confusion matrices, ROC curves, PR curves, CV results

Outputs -> outputs/evaluation/
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import pickle, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize

# SHAP
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("[WARN] shap not installed - SHAP plots skipped")
    print("       Install: pip install shap")

# LIME
try:
    from lime.lime_text import LimeTextExplainer
    HAS_LIME = True
except ImportError:
    HAS_LIME = False
    print("[WARN] lime not installed - LIME plots skipped")
    print("       Install: pip install lime")

# ---- Config ------------------------------------------------------------------
CLEAN_PATH  = Path("data/clean/coaid_preprocessed.csv")
MODEL_DIR   = Path("models")
TRAIN_DIR   = Path("outputs/training")
EVAL_DIR    = Path("outputs/evaluation")
EVAL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE   = 0.20
CV_FOLDS    = 5
LABEL_NAMES = ["Misleading", "Accurate", "Ambiguous"]
PALETTE     = ["#e05c5c", "#4a90d9", "#f39c12"]
MODEL_COLORS = ["#4a90d9","#e05c5c","#2ecc71","#f39c12","#9b59b6","#1abc9c"]


def save_fig(name):
    path = EVAL_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {path}")


# =============================================================================
# Load data + models
# =============================================================================
def load_splits():
    df = pd.read_csv(CLEAN_PATH).dropna(subset=["text_tokens", "label"])
    df["label"] = df["label"].astype(int)
    X, y = df["text_tokens"].values, df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)
    return X_train, X_test, y_train, y_test


def load_models():
    models = {}
    for pkl_path in sorted(MODEL_DIR.glob("*.pkl")):
        with open(pkl_path, "rb") as f:
            bundle = pickle.load(f)
        # bundle may be {"clf": ..., "tfidf": ...} or a plain pipeline
        models[pkl_path.stem] = bundle
        print(f"  [LOADED] {pkl_path.stem}")
    return models


def predict(bundle, X):
    if isinstance(bundle, dict):
        clf, tfidf = bundle["clf"], bundle["tfidf"]
        X_tf = tfidf.transform(X)
        y_pred = clf.predict(X_tf)
        y_prob = clf.predict_proba(X_tf) if hasattr(clf, "predict_proba") else None
    else:
        y_pred = bundle.predict(X)
        y_prob = bundle.predict_proba(X) if hasattr(bundle, "predict_proba") else None
    return y_pred, y_prob


# =============================================================================
# 4.1  Confusion matrices
# =============================================================================
def plot_confusion_matrices(models, X_test, y_test):
    n = len(models)
    cols = min(3, n); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = np.array(axes).flatten()

    for ax, (name, bundle) in zip(axes, models.items()):
        y_pred, _ = predict(bundle, X_test)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name.replace("_", " ").title(), fontsize=11, fontweight="bold")

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Confusion Matrices - Test Set", fontsize=15, fontweight="bold")
    plt.tight_layout()
    save_fig("01_confusion_matrices")


# =============================================================================
# 4.2  Multi-class ROC curves (One-vs-Rest)
# =============================================================================
def plot_roc_curves(models, X_test, y_test):
    n_classes = len(LABEL_NAMES)
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, axes = plt.subplots(1, n_classes, figsize=(7 * n_classes, 6))
    fig.suptitle("ROC Curves (One-vs-Rest) per Class", fontsize=15, fontweight="bold")

    roc_records = []
    for ax, cls_idx, cls_name in zip(axes, range(n_classes), LABEL_NAMES):
        for (name, bundle), color in zip(models.items(), MODEL_COLORS):
            _, y_prob = predict(bundle, X_test)
            if y_prob is None or y_prob.shape[1] <= cls_idx:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, cls_idx], y_prob[:, cls_idx])
            auc = roc_auc_score(y_bin[:, cls_idx], y_prob[:, cls_idx])
            ax.plot(fpr, tpr, lw=2, color=color,
                    label=f"{name.replace('_',' ').title()} (AUC={auc:.3f})")
            roc_records.append({"model": name, "class": cls_name, "auc": auc})

        ax.plot([0, 1], [0, 1], "k--", lw=1.5)
        ax.set_title(f"Class: {cls_name}"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)

    save_fig("02_roc_curves_ovr")
    return pd.DataFrame(roc_records)


# =============================================================================
# 4.3  Precision-Recall curves
# =============================================================================
def plot_pr_curves(models, X_test, y_test):
    n_classes = len(LABEL_NAMES)
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, axes = plt.subplots(1, n_classes, figsize=(7 * n_classes, 6))
    fig.suptitle("Precision-Recall Curves per Class", fontsize=14, fontweight="bold")

    for ax, cls_idx, cls_name in zip(axes, range(n_classes), LABEL_NAMES):
        for (name, bundle), color in zip(models.items(), MODEL_COLORS):
            _, y_prob = predict(bundle, X_test)
            if y_prob is None or y_prob.shape[1] <= cls_idx:
                continue
            prec, rec, _ = precision_recall_curve(
                y_bin[:, cls_idx], y_prob[:, cls_idx])
            ap = average_precision_score(y_bin[:, cls_idx], y_prob[:, cls_idx])
            ax.plot(rec, prec, lw=2, color=color,
                    label=f"{name.replace('_',' ').title()} (AP={ap:.3f})")

        ax.set_title(f"Class: {cls_name}")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)

    save_fig("03_pr_curves")


# =============================================================================
# 4.4  Metrics comparison
# =============================================================================
def build_test_metrics(models, X_test, y_test):
    records = []
    for name, bundle in models.items():
        y_pred, y_prob = predict(bundle, X_test)
        m = {
            "model":     name,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall":    recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1":        f1_score(y_test, y_pred, average="weighted", zero_division=0),
        }
        if y_prob is not None:
            try:
                m["roc_auc"] = roc_auc_score(
                    y_test, y_prob, multi_class="ovr", average="weighted")
            except Exception:
                m["roc_auc"] = np.nan
        records.append(m)
    return pd.DataFrame(records)


def plot_metric_comparison(df_metrics):
    metrics = [c for c in ["accuracy","precision","recall","f1","roc_auc"]
               if c in df_metrics.columns]
    melted = df_metrics.melt(id_vars="model", value_vars=metrics,
                              var_name="metric", value_name="score")

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.barplot(data=melted, x="model", y="score", hue="metric",
                palette="Set2", ax=ax)
    ax.set_title("Model Performance Comparison - Test Set",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel(""); ax.set_ylabel("Score"); ax.set_ylim([0, 1.1])
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Metric", bbox_to_anchor=(1.01, 1))
    save_fig("04_metric_comparison")


# =============================================================================
# 4.5  Cross-Validation
# =============================================================================
def run_cross_validation(models, X_trainval, y_trainval):
    cv  = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    print(f"\n-- {CV_FOLDS}-fold Cross-Validation --")
    for name, bundle in models.items():
        if isinstance(bundle, dict):
            from sklearn.pipeline import Pipeline
            clf   = bundle["clf"]
            tfidf = bundle["tfidf"]
            pipe  = Pipeline([("tfidf", tfidf), ("clf", clf)])
        else:
            pipe = bundle

        res = cross_validate(pipe, X_trainval, y_trainval, cv=cv,
                              scoring={"f1":"f1_weighted","accuracy":"accuracy"},
                              n_jobs=-1)
        row = {"model": name,
               "cv_f1_mean":  res["test_f1"].mean(),
               "cv_f1_std":   res["test_f1"].std(),
               "cv_acc_mean": res["test_accuracy"].mean()}
        rows.append(row)
        print(f"  {name:<30} F1={row['cv_f1_mean']:.4f} +/- {row['cv_f1_std']:.4f}")

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(EVAL_DIR / "cross_validation.csv", index=False)
    return cv_df


# =============================================================================
# 4.6  SHAP Explainability
# =============================================================================
def run_shap(models, X_test):
    if not HAS_SHAP:
        return
    print("\n-- SHAP Explainability --")

    for name, bundle in models.items():
        if not isinstance(bundle, dict):
            continue
        clf, tfidf = bundle["clf"], bundle["tfidf"]

        # Use a small background sample (SHAP can be slow on large data)
        background = shap.sample(X_test, min(100, len(X_test)), random_state=42)
        bg_tfidf   = tfidf.transform(background).toarray()

        if not hasattr(clf, "predict_proba"):
            print(f"  [SKIP] {name} - no predict_proba for SHAP")
            continue

        try:
            explainer = shap.KernelExplainer(
                lambda x: clf.predict_proba(x), bg_tfidf)
            sample    = tfidf.transform(X_test[:50]).toarray()
            shap_vals = explainer.shap_values(sample, nsamples=100)

            feature_names = tfidf.get_feature_names_out()

            fig, ax = plt.subplots(figsize=(12, 8))
            # For multi-class pick class 0 (Misleading)
            vals = shap_vals[0] if isinstance(shap_vals, list) else shap_vals
            shap.summary_plot(vals, sample, feature_names=feature_names,
                               show=False, max_display=20)
            plt.title(f"SHAP Summary - {name} (Misleading class)",
                      fontsize=13, fontweight="bold")
            save_fig(f"05_shap_{name}")
            print(f"  [SAVED] SHAP plot for {name}")
        except Exception as e:
            print(f"  [WARN] SHAP failed for {name}: {e}")


# =============================================================================
# 4.7  LIME Explanations
# =============================================================================
def run_lime(models, X_test, y_test, n_samples=3):
    if not HAS_LIME:
        return
    print("\n-- LIME Local Explanations --")

    for name, bundle in models.items():
        if not isinstance(bundle, dict):
            continue
        clf, tfidf = bundle["clf"], bundle["tfidf"]
        if not hasattr(clf, "predict_proba"):
            continue

        def predict_fn(texts):
            X_tf = tfidf.transform(texts)
            return clf.predict_proba(X_tf)

        explainer = LimeTextExplainer(class_names=LABEL_NAMES)

        # Explain a few misclassified instances for insight
        y_pred, _ = predict(bundle, X_test)
        wrong_idx = np.where(y_pred != y_test)[0]
        sample_idx = wrong_idx[:n_samples] if len(wrong_idx) >= n_samples \
                     else np.arange(min(n_samples, len(X_test)))

        fig, axes = plt.subplots(1, len(sample_idx), figsize=(10 * len(sample_idx), 8))
        if len(sample_idx) == 1:
            axes = [axes]

        for ax, idx in zip(axes, sample_idx):
            try:
                exp = explainer.explain_instance(
                    str(X_test[idx]), predict_fn,
                    num_features=12, num_samples=300)
                exp_list = exp.as_list()
                words  = [e[0] for e in exp_list]
                scores = [e[1] for e in exp_list]
                colors = ["#e05c5c" if s < 0 else "#4a90d9" for s in scores]
                ax.barh(words, scores, color=colors)
                ax.axvline(0, color="black", lw=0.8)
                ax.set_title(f"LIME: Sample {idx}\nTrue={LABEL_NAMES[y_test[idx]]} "
                              f"Pred={LABEL_NAMES[y_pred[idx]]}", fontsize=10)
            except Exception as e:
                ax.text(0.5, 0.5, f"LIME failed:\n{e}", ha="center", transform=ax.transAxes)

        plt.suptitle(f"LIME Local Explanations - {name}",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        save_fig(f"06_lime_{name}")
        print(f"  [SAVED] LIME plot for {name}")


# =============================================================================
# 4.8  Classification reports + Final Summary
# =============================================================================
def save_classification_reports(models, X_test, y_test):
    rows = []
    for name, bundle in models.items():
        y_pred, _ = predict(bundle, X_test)
        rpt = classification_report(y_test, y_pred, target_names=LABEL_NAMES,
                                     output_dict=True, zero_division=0)
        for cls in LABEL_NAMES + ["macro avg", "weighted avg"]:
            if cls in rpt:
                row = {"model": name, "class": cls}
                row.update(rpt[cls])
                rows.append(row)
    pd.DataFrame(rows).to_csv(EVAL_DIR / "classification_reports.csv", index=False)
    print(f"  [SAVED] {EVAL_DIR / 'classification_reports.csv'}")


def print_final_summary(metrics_df, cv_df):
    summary = metrics_df.merge(
        cv_df[["model","cv_f1_mean","cv_f1_std"]], on="model", how="left")
    summary = summary.sort_values("f1", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 72)
    print("  FINAL MODEL COMPARISON SUMMARY")
    print("=" * 72)
    cols = [c for c in ["model","accuracy","precision","recall","f1",
                          "roc_auc","cv_f1_mean","cv_f1_std"]
            if c in summary.columns]
    print(summary[cols].to_string(index=False, float_format="{:.4f}".format))
    print("=" * 72)

    best = summary.iloc[0]
    print(f"\nBest model by F1: {best['model'].replace('_',' ').title()} "
          f"(F1={best['f1']:.4f})")
    summary.to_csv(EVAL_DIR / "final_summary.csv", index=False)
    print(f"[SAVED] {EVAL_DIR / 'final_summary.csv'}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_splits()
    X_trainval = np.concatenate([X_train, X_test])
    y_trainval = np.concatenate([y_train, y_test])

    print("[INFO] Loading models ...")
    models = load_models()
    if not models:
        raise RuntimeError("No models found. Run 03_model_training.py first.")

    print("\n-- 4.1  Confusion Matrices --")
    plot_confusion_matrices(models, X_test, y_test)

    print("-- 4.2  ROC Curves (OvR) --")
    roc_df = plot_roc_curves(models, X_test, y_test)

    print("-- 4.3  Precision-Recall Curves --")
    plot_pr_curves(models, X_test, y_test)

    print("-- 4.4  Metrics Comparison --")
    metrics_df = build_test_metrics(models, X_test, y_test)
    plot_metric_comparison(metrics_df)

    print("-- 4.5  Cross-Validation --")
    cv_df = run_cross_validation(models, X_trainval, y_trainval)

    print("-- 4.6  SHAP Explainability --")
    run_shap(models, X_test)

    print("-- 4.7  LIME Explanations --")
    run_lime(models, X_test, y_test)

    print("-- 4.8  Classification Reports --")
    save_classification_reports(models, X_test, y_test)

    print_final_summary(metrics_df, cv_df)
    print("\nDone. Proceed to 05_visualization_dashboard.py")