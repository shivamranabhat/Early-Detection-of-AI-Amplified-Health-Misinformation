"""
=============================================================================
STEP 1: Data Collection and Preprocessing
=============================================================================
Methodology:
  a. Text Normalisation  - remove URLs, emojis, punctuation, stop words
                           using NLTK and spaCy
  b. Tokenisation        - word tokenisation + lemmatisation via spaCy
  c. Label Assignment    - 3-class hybrid: 'accurate', 'misleading',
                           'ambiguous' using CoAID ground truth +
                           keyword-based heuristics
  d. Feature Extraction  - timestamps, engagement counts, author
                           attributes appended as metadata columns

USAGE:
  Place the unzipped CoAID-master folder inside data/raw/ so the
  structure looks like:
      data/raw/CoAID-master/05-01-2020/...
      data/raw/CoAID-master/07-01-2020/...
      data/raw/CoAID-master/09-01-2020/...
      data/raw/CoAID-master/11-01-2020/...

  Then run:  python 01_data_collection_preparation.py

Outputs:
  data/raw/coaid_merged_raw.csv
  data/clean/coaid_preprocessed.csv
=============================================================================
"""

import os, re, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path

# ---- NLTK setup --------------------------------------------------------------
import nltk
for pkg in ("punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"):
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

from nltk.corpus import stopwords as nltk_stopwords
NLTK_STOPS = set(nltk_stopwords.words("english"))

# ---- spaCy setup -------------------------------------------------------------
try:
    import spacy
    try:
        NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError:
        os.system("python -m spacy download en_core_web_sm")
        NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False
    print("[WARN] spaCy not installed - using NLTK WordNetLemmatizer instead")
    from nltk.stem import WordNetLemmatizer
    WN_LEM = WordNetLemmatizer()

# ---- Config ------------------------------------------------------------------
RAW_DIR    = Path("data/raw")
CLEAN_DIR  = Path("data/clean")
RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Point directly at the already-unzipped folder inside data/raw/
REPO_DIR     = RAW_DIR / "CoAID-master"
DATE_FOLDERS = ["05-01-2020", "07-01-2020", "09-01-2020", "11-01-2020"]

# Emoji pattern
EMOJI_PATTERN = re.compile(
    "["
    u"\U0001F600-\U0001F64F"
    u"\U0001F300-\U0001F5FF"
    u"\U0001F680-\U0001F9FF"
    u"\U00002702-\U000027B0"
    u"\U000024C2-\U0001F251"
    "]+", flags=re.UNICODE)

# Keywords that suggest ambiguity
AMBIGUOUS_KEYWORDS = [
    "unverified", "unconfirmed", "rumour", "rumor", "alleged",
    "reportedly", "claims", "speculation", "unclear", "disputed",
    "mixed", "partially", "some experts", "debated",
]

# Strong misinformation markers
MISINFO_KEYWORDS = [
    "hoax", "fake", "false", "misinformation", "conspiracy",
    "debunked", "myth", "fabricated", "disproven", "misleading",
]


# =============================================================================
# 1. LOAD & MERGE  (reads directly from local unzipped folder)
# =============================================================================

def check_repo_exists():
    """Verify the CoAID-master folder is present before proceeding."""
    if not REPO_DIR.exists():
        raise FileNotFoundError(
            f"\n[ERROR] Could not find: {REPO_DIR}\n"
            f"Please make sure the unzipped CoAID-master folder is placed at:\n"
            f"  {REPO_DIR.resolve()}\n"
            f"Expected structure:\n"
            f"  data/raw/CoAID-master/05-01-2020/\n"
            f"  data/raw/CoAID-master/07-01-2020/\n"
            f"  data/raw/CoAID-master/09-01-2020/\n"
            f"  data/raw/CoAID-master/11-01-2020/\n"
        )
    print(f"[INFO] Found dataset folder: {REPO_DIR.resolve()}")


def load_all_files(repo_dir):
    """
    Walk every date folder, read every CSV/Excel file, tag each row
    with its source folder and filename, then merge into one DataFrame.
    """
    frames = []
    for folder in DATE_FOLDERS:
        folder_path = repo_dir / folder
        if not folder_path.exists():
            print(f"[WARN] Date folder not found: {folder_path}")
            continue

        files_found = sorted(folder_path.iterdir())
        csv_xlsx    = [f for f in files_found
                       if f.suffix.lower() in {".csv", ".xlsx", ".xls"}]

        if not csv_xlsx:
            print(f"[WARN] No CSV/Excel files in {folder_path}")
            continue

        for fpath in csv_xlsx:
            try:
                # ---- Read with encoding fallback (handles Windows charmap) ---
                if fpath.suffix.lower() == ".csv":
                    df = None
                    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
                        try:
                            df = pd.read_csv(fpath, encoding=enc, low_memory=False)
                            break
                        except (UnicodeDecodeError, UnicodeEncodeError):
                            continue
                    if df is None:
                        df = pd.read_csv(fpath, encoding="utf-8",
                                         encoding_errors="replace",
                                         low_memory=False)
                else:
                    df = pd.read_excel(fpath)

                # Tag provenance
                df["source_folder"] = folder
                df["source_file"]   = fpath.name

                # Binary ground-truth label from filename
                name_lower = fpath.name.lower()
                if "fake" in name_lower:
                    df["binary_label"] = 0       # misinformation
                elif "real" in name_lower:
                    df["binary_label"] = 1       # genuine
                else:
                    df["binary_label"] = np.nan  # unknown

                frames.append(df)
                print(f"  [OK] {folder}/{fpath.name} -> {len(df):,} rows")

            except Exception as exc:
                print(f"  [ERROR] {fpath.name}: {exc}")

    if not frames:
        raise RuntimeError(
            "No data files loaded. Check that CoAID-master contains the "
            "expected date folders and CSV files."
        )

    merged = pd.concat(frames, ignore_index=True, sort=False)
    print(f"\n[INFO] Total rows after merging all files: {len(merged):,}")
    return merged


# =============================================================================
# 2a. TEXT NORMALISATION  (NLTK + spaCy)
# =============================================================================

def normalise_text(text):
    """
    Lowercase and remove:
      URLs, HTML tags, emojis, non-ASCII chars,
      digits, punctuation, and extra whitespace.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"<[^>]+>", " ", text)                  # HTML tags
    text = EMOJI_PATTERN.sub(" ", text)                   # Emojis
    text = re.sub(r"[^\x00-\x7f]", " ", text)            # Non-ASCII
    text = re.sub(r"\d+", " ", text)                      # Digits
    text = re.sub(r"[^\w\s]", " ", text)                  # Punctuation
    text = re.sub(r"\s+", " ", text).strip()              # Whitespace
    return text


def remove_stopwords_nltk(tokens):
    return [t for t in tokens if t not in NLTK_STOPS and len(t) > 2]


# =============================================================================
# 2b. TOKENISATION & LEMMATISATION
# =============================================================================

def tokenise_and_lemmatise(text):
    """
    Break text into tokens and reduce each to its lemma.
    Uses spaCy when available; falls back to NLTK WordNetLemmatizer.
    """
    if not text:
        return []
    if HAS_SPACY:
        doc = NLP(text[:100000])
        return [
            t.lemma_ for t in doc
            if not t.is_stop and not t.is_punct
            and t.is_alpha and len(t.text) > 2
        ]
    else:
        raw    = nltk.word_tokenize(text)
        tokens = [WN_LEM.lemmatize(t) for t in raw
                  if t.isalpha() and len(t) > 2]
        return remove_stopwords_nltk(tokens)


# =============================================================================
# 2c. LABEL ASSIGNMENT  (3-class hybrid)
# =============================================================================

def assign_three_class_label(row):
    """
    Hybrid strategy:
      - Start with CoAID binary ground-truth (0=fake, 1=real)
      - Promote to 'ambiguous' if text contains ambiguity keywords
        but lacks explicit misinformation markers
      - Downgrade 'real' to 'ambiguous' if it contains misinformation
        language (e.g. a fact-check article that quotes false claims)
    Final labels: 'misleading' | 'accurate' | 'ambiguous'
    """
    binary         = row.get("binary_label")
    text           = str(row.get("text_clean", "")).lower()
    is_ambiguous   = any(kw in text for kw in AMBIGUOUS_KEYWORDS)
    has_misinfo_kw = any(kw in text for kw in MISINFO_KEYWORDS)

    if pd.isna(binary):
        return "ambiguous"
    if binary == 0:
        return "ambiguous" if (is_ambiguous and not has_misinfo_kw) else "misleading"
    if binary == 1:
        return "ambiguous" if has_misinfo_kw else "accurate"
    return "ambiguous"


LABEL_ENCODE = {"misleading": 0, "accurate": 1, "ambiguous": 2}


# =============================================================================
# 2d. FEATURE EXTRACTION  (metadata)
# =============================================================================

def extract_metadata_features(df):
    """
    Append derived metadata columns for temporal and engagement analysis:
      Text-derived : word_count, char_count, exclamation_count,
                     question_count, caps_ratio, has_url, token_count
      Engagement   : engagement_score (sum), log_engagement
      Author       : log_followers, is_verified  (if columns exist)
      Temporal     : hour_of_day, day_of_week, month  (if date column exists)
    """
    df  = df.copy()
    raw = df["text"].fillna("")

    df["word_count"]        = raw.str.split().str.len().fillna(0).astype(int)
    df["char_count"]        = raw.str.len().fillna(0).astype(int)
    df["exclamation_count"] = raw.str.count("!").fillna(0).astype(int)
    df["question_count"]    = raw.str.count(r"\?").fillna(0).astype(int)
    df["caps_ratio"]        = raw.apply(
        lambda t: sum(1 for c in str(t) if c.isupper()) / max(len(str(t)), 1))
    df["has_url"]           = raw.str.contains(
        r"https?://|www\.", regex=True, na=False).astype(int)
    df["token_count"]       = df["tokens"].apply(len)

    # Engagement composite
    eng_cols = [c for c in ["likes", "shares", "retweet_count",
                             "reply_count", "comment_count"]
                if c in df.columns]
    if eng_cols:
        df["engagement_score"] = df[eng_cols].fillna(0).clip(lower=0).sum(axis=1)
        df["log_engagement"]   = np.log1p(df["engagement_score"])
    else:
        df["engagement_score"] = 0
        df["log_engagement"]   = 0.0

    # Author metadata
    if "user_followers_count" in df.columns:
        df["log_followers"] = np.log1p(
            df["user_followers_count"].fillna(0).clip(lower=0))
    if "user_verified" in df.columns:
        df["is_verified"] = df["user_verified"].fillna(False).astype(int)

    # Timestamp features
    for date_col in ["publish_date", "created_at", "date"]:
        if date_col in df.columns:
            try:
                dt = pd.to_datetime(df[date_col], errors="coerce",
                                    infer_datetime_format=True)
                df["hour_of_day"] = dt.dt.hour.fillna(-1).astype(int)
                df["day_of_week"] = dt.dt.dayofweek.fillna(-1).astype(int)
                df["month"]       = dt.dt.month.fillna(-1).astype(int)
                break
            except Exception:
                pass
    return df


# =============================================================================
# HELPERS
# =============================================================================

def normalise_columns(df):
    """Lowercase, strip, and sanitise all column names."""
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(r"[^\w]", "_", regex=True)
                  .str.replace(r"_+", "_", regex=True)
                  .str.strip("_")
    )
    return df


def find_text_column(df):
    """Return the best candidate column for primary text content."""
    for col in ["title", "content", "text", "claim", "body", "headline"]:
        if col in df.columns:
            return col
    str_cols = df.select_dtypes("object").columns.tolist()
    if not str_cols:
        raise ValueError("No string column found in dataset.")
    return max(str_cols,
               key=lambda c: df[c].dropna().str.len().mean()
               if len(df[c].dropna()) else 0)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    # ----- Verify local folder exists -----------------------------------------
    check_repo_exists()

    # ----- 1. Merge all files from local folder --------------------------------
    print("\n[STEP 1] Merging all CSV/Excel files ...")
    df_raw = load_all_files(REPO_DIR)
    df_raw = normalise_columns(df_raw)

    # Save raw merged file for reference
    raw_out = RAW_DIR / "coaid_merged_raw.csv"
    df_raw.to_csv(raw_out, index=False)
    print(f"[INFO] Raw merged file saved -> {raw_out}")

    # ----- Build unified text column ------------------------------------------
    text_col = find_text_column(df_raw)
    print(f"[INFO] Primary text column identified: '{text_col}'")

    if "title" in df_raw.columns and "content" in df_raw.columns:
        # Combine title + content for richer text representation
        df_raw["text"] = (
            df_raw["title"].fillna("") + " " + df_raw["content"].fillna("")
        ).str.strip()
    elif text_col != "text":
        df_raw["text"] = df_raw[text_col].fillna("")
    else:
        df_raw["text"] = df_raw["text"].fillna("")

    # ----- 2a. Text Normalisation (NLTK + spaCy) ------------------------------
    print("\n[STEP 2a] Normalising text ...")
    df_raw["text_clean"] = df_raw["text"].apply(normalise_text)

    # Drop rows with negligible text after cleaning
    before = len(df_raw)
    df_raw = df_raw[df_raw["text_clean"].str.len() > 15].copy()
    print(f"[INFO] Removed {before - len(df_raw):,} rows with empty/short text")

    # Drop exact-duplicate cleaned texts
    before = len(df_raw)
    df_raw = df_raw.drop_duplicates(subset=["text_clean"]).reset_index(drop=True)
    print(f"[INFO] Removed {before - len(df_raw):,} duplicate rows")

    # ----- 2b. Tokenisation & Lemmatisation ------------------------------------
    print("\n[STEP 2b] Tokenising and lemmatising (this may take a few minutes) ...")
    df_raw["tokens"]      = df_raw["text_clean"].apply(tokenise_and_lemmatise)
    df_raw["text_tokens"] = df_raw["tokens"].apply(lambda t: " ".join(t))

    # Drop rows where tokenisation yields nothing useful
    before = len(df_raw)
    df_raw = df_raw[df_raw["text_tokens"].str.len() > 5].copy()
    print(f"[INFO] Removed {before - len(df_raw):,} rows with empty token strings")

    # ----- 2c. Label Assignment (3-class hybrid) ------------------------------
    print("\n[STEP 2c] Assigning 3-class labels ...")
    df_raw = df_raw.dropna(subset=["binary_label"]).copy()
    df_raw["label_name"] = df_raw.apply(assign_three_class_label, axis=1)
    df_raw["label"]      = df_raw["label_name"].map(LABEL_ENCODE)

    print("[INFO] Label distribution:")
    dist = df_raw["label_name"].value_counts()
    for lbl, cnt in dist.items():
        pct = 100 * cnt / len(df_raw)
        print(f"  {lbl:<15} {cnt:>6,}  ({pct:.1f}%)")

    # ----- 2d. Metadata Feature Extraction ------------------------------------
    print("\n[STEP 2d] Extracting metadata features ...")
    df_proc = extract_metadata_features(df_raw)

    # ----- Final column selection & save --------------------------------------
    core = ["text", "text_clean", "text_tokens",
            "label", "label_name", "binary_label",
            "source_folder", "source_file"]
    meta = ["word_count", "char_count", "token_count",
            "exclamation_count", "question_count", "caps_ratio",
            "has_url", "engagement_score", "log_engagement"]
    opt  = ["log_followers", "is_verified",
            "hour_of_day", "day_of_week", "month",
            "likes", "shares", "retweet_count", "reply_count",
            "user_followers_count", "user_verified"]

    keep   = core + meta + [c for c in opt if c in df_proc.columns]
    df_out = df_proc[
        [c for c in keep if c in df_proc.columns]
    ].reset_index(drop=True)

    out_path = CLEAN_DIR / "coaid_preprocessed.csv"
    df_out.to_csv(out_path, index=False)

    print(f"\n[INFO] Preprocessed dataset saved -> {out_path}")
    print(f"[INFO] Final shape: {df_out.shape[0]:,} rows x {df_out.shape[1]} columns")
    print(f"\nDone. Proceed to 02_eda.py")