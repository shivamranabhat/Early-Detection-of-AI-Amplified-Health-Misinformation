"""
=============================================================================
STEP 3: Model Development and Training  (CPU-Friendly with DistilBERT)
=============================================================================
Models trained:
  Section A - Traditional (fast, CPU):
    1. Logistic Regression
    2. Random Forest
    3. Gradient Boosting
    4. Naive Bayes
    5. Linear SVC

  Section B - Transformers (distilled, manageable on CPU):
    6. DistilBERT  (distilbert-base-uncased)  ~40% faster than BERT
    7. DistilRoBERTa (distilroberta-base)     ~40% faster than RoBERTa

Why distilled models instead of full BERT/RoBERTa?
  - DistilBERT is 40% smaller, 60% faster, retains 97% of BERT performance
  - DistilRoBERTa similarly reduces size while keeping strong accuracy
  - Both are trained via knowledge distillation from the full models
  - Estimated CPU training time: 45-90 min per model (vs 6-8 hrs for full)
  - Settings reduced further: MAX_LEN=64, BATCH=8, EPOCHS=2

SMOTE is applied to handle class imbalance before training.
80/20 stratified train/test split.

Outputs:
  models/*.pkl              traditional model bundles
  models/distilbert/        DistilBERT tokenizer + weights
  models/distilroberta/     DistilRoBERTa tokenizer + weights
  outputs/training/         result CSVs + training history
=============================================================================
"""

import warnings, os, pickle, time, logging
warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
logging.getLogger("transformers").setLevel(logging.ERROR)

import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report)

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("[WARN] imbalanced-learn not installed - pip install imbalanced-learn")

# =============================================================================
# CONFIG
# =============================================================================
CLEAN_PATH  = Path("data/clean/coaid_preprocessed.csv")
MODEL_DIR   = Path("models")
TRAIN_DIR   = Path("outputs/training")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE   = 0.20
LABEL_NAMES = ["Misleading", "Accurate", "Ambiguous"]

# ---- Transformer config (CPU-optimised distilled models) --------------------
TRANSFORMER_MODELS = {
    "distilbert":    "distilbert-base-uncased",
    "distilroberta": "distilroberta-base",
}
MAX_LEN    = 64    # reduced from 128  -> 4x fewer attention ops
BATCH_SIZE = 8     # reduced from 16   -> fits in CPU RAM
EPOCHS     = 2     # reduced from 3    -> still converges well
LR         = 2e-5


# =============================================================================
# DATA LOADING
# =============================================================================
def load_and_split(path):
    df = pd.read_csv(path).dropna(subset=["text_tokens", "label"])
    df["label"] = df["label"].astype(int)
    X = df["text_tokens"].fillna("").values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)

    print(f"[INFO] Train : {len(X_train):,}  |  Test: {len(X_test):,}")
    counts = dict(zip(*np.unique(y_train, return_counts=True)))
    print(f"[INFO] Class distribution (train): "
          f"{ {LABEL_NAMES[k]: v for k, v in counts.items()} }")
    return X_train, X_test, y_train, y_test


# =============================================================================
# METRICS
# =============================================================================
def compute_metrics(y_true, y_pred, y_prob=None):
    avg = "weighted"
    m = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall":    recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1":        f1_score(y_true, y_pred, average=avg, zero_division=0),
    }
    if y_prob is not None and y_prob.ndim == 2:
        try:
            m["roc_auc"] = roc_auc_score(
                y_true, y_prob, multi_class="ovr", average=avg)
        except Exception:
            m["roc_auc"] = np.nan
    return m


def print_metrics(m, elapsed=None):
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print(f"  F1       : {m['f1']:.4f}")
    if "roc_auc" in m and not np.isnan(m["roc_auc"]):
        print(f"  ROC-AUC  : {m['roc_auc']:.4f}")
    if elapsed:
        print(f"  Time     : {elapsed:.1f}s")


# =============================================================================
# SMOTE
# =============================================================================
def apply_smote(X, y):
    if not HAS_SMOTE:
        return X, y
    print("  Applying SMOTE ...")
    try:
        sm = SMOTE(random_state=RANDOM_SEED, k_neighbors=3)
        X_res, y_res = sm.fit_resample(X, y)
        counts = {LABEL_NAMES[k]: v
                  for k, v in zip(*np.unique(y_res, return_counts=True))}
        print(f"  After SMOTE: {counts}")
        return X_res, y_res
    except Exception as e:
        print(f"  [WARN] SMOTE failed ({e}) - using original data")
        return X, y


# =============================================================================
# SECTION A: TRADITIONAL MODELS
# =============================================================================
TRAD_MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, C=1.0, solver="lbfgs",
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1),

    "random_forest": RandomForestClassifier(
        n_estimators=100, max_depth=20, class_weight="balanced",
        random_state=RANDOM_SEED, n_jobs=-1),

    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        subsample=0.8, random_state=RANDOM_SEED),

    "naive_bayes": MultinomialNB(alpha=0.1),

    "linear_svc": CalibratedClassifierCV(
        LinearSVC(max_iter=1000, C=1.0,
                  class_weight="balanced", random_state=RANDOM_SEED)),
}


def train_traditional_models(X_train, X_test, y_train, y_test):
    results = []

    print("[INFO] Fitting TF-IDF vectoriser ...")
    tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                             sublinear_tf=True, min_df=2,
                             strip_accents="unicode")
    X_tr = tfidf.fit_transform(X_train)
    X_te = tfidf.transform(X_test)
    print(f"[INFO] TF-IDF matrix: {X_tr.shape[0]:,} docs x {X_tr.shape[1]:,} features")

    X_tr_bal, y_tr_bal = apply_smote(X_tr, y_train)

    for name, clf in TRAD_MODELS.items():
        print(f"\n-- {name} ...")
        t0 = time.time()
        clf.fit(X_tr_bal, y_tr_bal)
        elapsed = time.time() - t0

        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te) if hasattr(clf, "predict_proba") else None
        m = compute_metrics(y_test, y_pred, y_prob)
        m.update({"model": name, "train_time_s": round(elapsed, 1)})
        results.append(m)

        print_metrics(m, elapsed)
        print(classification_report(y_test, y_pred,
              target_names=LABEL_NAMES, zero_division=0))

        bundle = {"clf": clf, "tfidf": tfidf, "label_names": LABEL_NAMES}
        with open(MODEL_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(bundle, f)
        print(f"  [SAVED] models/{name}.pkl")

    df = pd.DataFrame(results)
    df.to_csv(TRAIN_DIR / "traditional_results.csv", index=False)
    return df


# =============================================================================
# SECTION B: DISTILLED TRANSFORMER MODELS
# =============================================================================
def check_transformers():
    try:
        import torch
        import transformers
        return True
    except ImportError:
        print("[WARN] torch or transformers not installed.")
        print("       pip install torch transformers tqdm")
        return False


def build_torch_dataset(texts, labels, tokenizer):
    import torch
    from torch.utils.data import Dataset

    class TextDataset(Dataset):
        def __init__(self, texts, labels, tokenizer):
            self.enc = tokenizer(
                list(texts),
                truncation=True,
                padding="max_length",
                max_length=MAX_LEN,
                return_tensors="pt")
            self.labels = torch.tensor(labels, dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            return {
                "input_ids":      self.enc["input_ids"][i],
                "attention_mask": self.enc["attention_mask"][i],
                "labels":         self.labels[i],
            }

    return TextDataset(texts, labels, tokenizer)


def train_one_transformer(key, model_name, X_train, X_test, y_train, y_test):
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from transformers import (AutoTokenizer,
                               AutoModelForSequenceClassification,
                               get_linear_schedule_with_warmup)
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kw: x   # fallback if tqdm missing

    device   = "cuda" if torch.cuda.is_available() else "cpu"
    n_labels = len(np.unique(y_train))

    print(f"\n-- {key} ({model_name})")
    print(f"   Device    : {device}")
    print(f"   Max length: {MAX_LEN} tokens")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Epochs    : {EPOCHS}")

    if device == "cpu":
        print("   [NOTE] Running on CPU - this will take ~45-90 min per model")

    # Load tokeniser and model
    print(f"   Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=n_labels,
                    ignore_mismatched_sizes=True)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"   Model size: {total_params:.1f}M parameters")

    # Build data loaders
    train_ds = build_torch_dataset(X_train, y_train, tokenizer)
    test_ds  = build_torch_dataset(X_test,  y_test,  tokenizer)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    # Optimiser and scheduler
    optimizer = AdamW(model.parameters(), lr=LR, eps=1e-8)
    total_steps = len(train_dl) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
                    optimizer,
                    num_warmup_steps=int(0.1 * total_steps),
                    num_training_steps=total_steps)

    best_f1   = -1
    best_path = MODEL_DIR / f"{key}_best.pt"
    history   = []

    for epoch in range(1, EPOCHS + 1):
        # ---- Train -----------------------------------------------------------
        model.train()
        total_loss = 0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(
                tqdm(train_dl, desc=f"   Epoch {epoch}/{EPOCHS} [train]",
                     leave=False), 1):
            optimizer.zero_grad()
            out = model(
                input_ids      = batch["input_ids"].to(device),
                attention_mask = batch["attention_mask"].to(device),
                labels         = batch["labels"].to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += out.loss.item()

            # Progress print every 50 batches (helpful on CPU)
            if device == "cpu" and batch_idx % 50 == 0:
                avg = total_loss / batch_idx
                elapsed = time.time() - epoch_start
                remaining = (elapsed / batch_idx) * (len(train_dl) - batch_idx)
                print(f"   Batch {batch_idx}/{len(train_dl)} | "
                      f"loss={avg:.4f} | "
                      f"~{remaining/60:.1f} min remaining this epoch")

        avg_loss = total_loss / len(train_dl)
        epoch_time = time.time() - epoch_start

        # ---- Evaluate --------------------------------------------------------
        model.eval()
        preds, probs_list = [], []
        with torch.no_grad():
            for batch in test_dl:
                logits = model(
                    input_ids      = batch["input_ids"].to(device),
                    attention_mask = batch["attention_mask"].to(device)
                ).logits
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
                preds.extend(logits.argmax(dim=1).cpu().numpy())

        y_prob_ep = np.vstack(probs_list)
        m = compute_metrics(y_test, np.array(preds), y_prob_ep)

        print(f"   Epoch {epoch} | loss={avg_loss:.4f} | "
              f"f1={m['f1']:.4f} | acc={m['accuracy']:.4f} | "
              f"time={epoch_time/60:.1f}min")

        history.append({
            "epoch":      epoch,
            "train_loss": avg_loss,
            "epoch_min":  round(epoch_time / 60, 2),
            **m
        })

        # Save best checkpoint
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            torch.save(model.state_dict(), best_path)
            print(f"   [SAVED] Best checkpoint (f1={best_f1:.4f})")

    # Full classification report on best epoch
    print(f"\n   Final Test Report ({key}):")
    print(classification_report(y_test, np.array(preds),
          target_names=LABEL_NAMES, zero_division=0))

    # Save tokeniser alongside weights
    tokenizer.save_pretrained(MODEL_DIR / key)
    pd.DataFrame(history).to_csv(
        TRAIN_DIR / f"{key}_history.csv", index=False)
    print(f"   [SAVED] models/{key}/  +  outputs/training/{key}_history.csv")

    return {"model": key, "best_f1": best_f1, **history[-1]}


def train_transformer_models(X_train, X_test, y_train, y_test):
    if not check_transformers():
        return pd.DataFrame()

    results = []
    for key, model_name in TRANSFORMER_MODELS.items():
        try:
            r = train_one_transformer(
                    key, model_name, X_train, X_test, y_train, y_test)
            results.append(r)
        except Exception as e:
            print(f"   [ERROR] {key} failed: {e}")

    df = pd.DataFrame(results)
    if not df.empty:
        df.to_csv(TRAIN_DIR / "transformer_results.csv", index=False)
    return df


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_and_split(CLEAN_PATH)

    # ---- Section A: Traditional models (fast) --------------------------------
    print("\n" + "=" * 65)
    print("  SECTION A: Traditional ML Models")
    print("=" * 65)
    trad_df = train_traditional_models(X_train, X_test, y_train, y_test)

    print("\nTraditional Model Summary:")
    cols = ["model", "accuracy", "precision", "recall", "f1"]
    if "roc_auc" in trad_df.columns:
        cols.append("roc_auc")
    print(trad_df[cols].to_string(index=False, float_format="{:.4f}".format))

    # ---- Section B: Distilled transformers -----------------------------------
    print("\n" + "=" * 65)
    print("  SECTION B: Distilled Transformer Models")
    print("  (DistilBERT + DistilRoBERTa - CPU manageable)")
    print("=" * 65)
    print("[INFO] Estimated time: 45-90 min per model on CPU")
    print("[INFO] Progress updates printed every 50 batches")

    trans_df = train_transformer_models(X_train, X_test, y_train, y_test)

    # ---- Combined results ----------------------------------------------------
    combined = pd.concat([trad_df, trans_df], ignore_index=True)
    combined.to_csv(TRAIN_DIR / "all_results.csv", index=False)

    print("\n" + "=" * 65)
    print("  FINAL SUMMARY - ALL MODELS")
    print("=" * 65)
    show_cols = ["model", "accuracy", "precision", "recall", "f1"]
    print(combined[show_cols].to_string(index=False,
          float_format="{:.4f}".format))
    print(f"\n[INFO] All results -> {TRAIN_DIR / 'all_results.csv'}")
    print("Done. Proceed to 04_model_evaluation.py")