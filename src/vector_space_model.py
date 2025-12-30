# src/vector_space_model.py

import os
import sys

# =============================
# FIX IMPORT PATH
# =============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =============================
# 1. LOAD DATASET
# =============================
def load_dataset(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["processed_text"])
    df = df.reset_index(drop=True)
    return df


# =============================
# 2. BUILD TF-IDF
# =============================
def build_tfidf(corpus):
    vectorizer = TfidfVectorizer(
        min_df=2,
        max_df=0.9
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, tfidf_matrix


# =============================
# 3. SEARCH (COSINE SIMILARITY)
# =============================
def search(query, df, vectorizer, tfidf_matrix, preprocess_fn, top_k=5):
    query_clean = preprocess_fn(query)
    query_vec = vectorizer.transform([query_clean])

    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    result = df.copy()
    result["similarity"] = scores

    return (
        result
        .sort_values("similarity", ascending=False)
        .head(top_k)[["title", "similarity"]]
    )


# =============================
# 4. MAIN TEST
# =============================
if __name__ == "__main__":
    from src.preprocess import preprocess

    DATA_PATH = os.path.join(
        BASE_DIR,
        "data",
        "processed",
        "books_processed.csv"
    )

    df = load_dataset(DATA_PATH)
    print(f"Total dokumen: {len(df)}")

    vectorizer, tfidf_matrix = build_tfidf(df["processed_text"])

    queries = [
        "political satire animals revolution",
        "dystopian future violence psychology",
        "space science fiction galaxy war"
    ]

    for q in queries:
        print("=" * 60)
        print("Query:", q)
        print(
            search(
                q, df, vectorizer, tfidf_matrix, preprocess, top_k=5
            ).to_string(index=False)
        )
