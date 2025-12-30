# =============================
# FIX IMPORT PATH (WAJIB)
# =============================
import sys
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

# =============================
# IMPORT LIBRARY
# =============================
import tkinter as tk
from tkinter import scrolledtext, messagebox
import pandas as pd

from src.preprocess import preprocess
from src.vector_space_model import load_dataset, build_tfidf, search as tfidf_search
from src.word2vec_model import (
    train_word2vec,
    build_doc_vectors,
    search_word2vec
)

# =============================
# LOAD DATA & MODEL (SEKALI SAAT START)
# =============================
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "books_processed.csv"
)

try:
    df = load_dataset(DATA_PATH)
except Exception as e:
    messagebox.showerror("Error", f"Gagal load dataset:\n{e}")
    sys.exit(1)

# ---------- TF-IDF ----------
vectorizer, tfidf_matrix = build_tfidf(df["processed_text"])

# ---------- Word2Vec ----------
tokenized_docs = df["processed_text"].astype(str).apply(str.split).tolist()
w2v_model = train_word2vec(tokenized_docs)
doc_vectors = build_doc_vectors(w2v_model, tokenized_docs)

# =============================
# FUNGSI SEARCH
# =============================
def run_search():
    query = entry_query.get().strip()
    method = method_var.get()

    if not query:
        messagebox.showwarning(
            "Peringatan",
            "Masukkan ciri-ciri buku terlebih dahulu!"
        )
        return

    output.delete("1.0", tk.END)

    # =============================
    # TF-IDF SEARCH
    # =============================
    if method == 1:
        results = tfidf_search(
            query=query,
            df=df,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
            preprocess_fn=preprocess,
            top_k=5
        )

        output.insert(
            tk.END,
            "📘 Metode: TF-IDF (Vector Space Model)\n\n"
        )

        for i, row in enumerate(results.itertuples(), 1):
            output.insert(
                tk.END,
                f"{i}. {row.title}\n"
                f"   Similarity: {row.similarity:.4f}\n\n"
            )

    # =============================
    # WORD2VEC SEARCH
    # =============================
    elif method == 2:
        results = search_word2vec(
            query=query,
            df=df,
            model=w2v_model,
            doc_vectors=doc_vectors,
            preprocess_fn=preprocess,
            top_k=5
        )

        output.insert(
            tk.END,
            "📗 Metode: Word2Vec (Semantic Similarity)\n\n"
        )

        for i, row in enumerate(results.itertuples(), 1):
            output.insert(
                tk.END,
                f"{i}. {row.title}\n"
                f"   Similarity: {row.similarity:.4f}\n\n"
            )

# =============================
# GUI SETUP
# =============================
root = tk.Tk()
root.title("📚 Sistem Rekomendasi Buku - TA STKI")
root.geometry("820x560")
root.resizable(False, False)

tk.Label(
    root,
    text="Masukkan Ciri-ciri Buku(dgn bhs inggris):",
    font=("Arial", 12, "bold")
).pack(pady=8)

entry_query = tk.Entry(root, width=72, font=("Arial", 11))
entry_query.pack(pady=5)

method_var = tk.IntVar(value=1)

tk.Radiobutton(
    root,
    text="TF-IDF + Cosine Similarity (Utama)",
    variable=method_var,
    value=1,
    font=("Arial", 10)
).pack()

tk.Radiobutton(
    root,
    text="Word2Vec + Cosine Similarity (Pengembangan)",
    variable=method_var,
    value=2,
    font=("Arial", 10)
).pack()

tk.Button(
    root,
    text="🔍 Cari Buku",
    command=run_search,
    bg="#4CAF50",
    fg="white",
    font=("Arial", 11),
    width=22
).pack(pady=12)

output = scrolledtext.ScrolledText(
    root,
    width=96,
    height=18,
    font=("Consolas", 10)
)
output.pack(padx=10, pady=10)

root.mainloop()
