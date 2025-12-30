# =============================
# FIX PYTHON PATH (WAJIB)
# =============================
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

# =============================
# IMPORT
# =============================
import pandas as pd
from src.preprocess import preprocess
from src.word2vec_model import (
    train_word2vec,
    build_doc_vectors,
    search_word2vec
)

# =============================
# LOAD DATASET
# =============================
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "books_processed.csv"
)

df = pd.read_csv(DATA_PATH)

print(f"Jumlah dokumen: {len(df)}")

# =============================
# TOKENISASI DOKUMEN
# =============================
tokenized_docs = df["processed_text"].astype(str).apply(str.split).tolist()

# =============================
# TRAIN WORD2VEC
# =============================
print("Training Word2Vec...")
w2v_model = train_word2vec(tokenized_docs)

# =============================
# REPRESENTASI DOKUMEN
# =============================
doc_vectors = build_doc_vectors(w2v_model, tokenized_docs)

# =============================
# QUERY UJI
# =============================
query = "political satire animal revolution"

results = search_word2vec(
    query=query,
    df=df,
    model=w2v_model,
    doc_vectors=doc_vectors,
    preprocess_fn=preprocess,
    top_k=5
)

print("\nHASIL PENCARIAN (Word2Vec):")
print(results)
