# src/preprocess.py

import os
import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# =============================
# DOWNLOAD NLTK DATA (sekali)
# =============================
nltk.download("stopwords")

# =============================
# SETUP
# =============================
STOPWORDS = set(stopwords.words("english"))  # BOOKSUMMARIES = ENGLISH
stemmer = PorterStemmer()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =============================
# 1. CLEANING & CASE FOLDING
# =============================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# =============================
# 2. PREPROCESS PIPELINE
# =============================
def preprocess(text):
    text = clean_text(text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)

# =============================
# 3. PREPROCESS BOOKSUMMARIES.TXT
# =============================
def preprocess_booksummaries():
    input_path = os.path.join(
        BASE_DIR,
        "data",
        "raw",
        "booksummaries.txt"
    )

    output_path = os.path.join(
        BASE_DIR,
        "data",
        "processed",
        "books_processed.csv"
    )

    columns = [
        "wiki_id",
        "freebase_id",
        "title",
        "author",
        "publication_date",
        "genres",
        "summary"
    ]

    df = pd.read_csv(
        input_path,
        sep="\t",
        names=columns,
        encoding="utf-8",
        on_bad_lines="skip"
    )

    df = df[["title", "summary"]]
    df["summary"] = df["summary"].fillna("")

    df["processed_text"] = df["summary"].apply(preprocess)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print("✅ PREPROCESSING BOOKSUMMARIES SELESAI")
    print(f"Input  : {input_path}")
    print(f"Output : {output_path}")
    print(df.head())

# =============================
# 4. MAIN
# =============================
if __name__ == "__main__":
    preprocess_booksummaries()
