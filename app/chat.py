# app/chat.py

import pandas as pd
from src.preprocess import preprocess
from src.vector_space_model import load_dataset, build_tfidf, search as tfidf_search
from src.word2vec_model import train_word2vec, document_vector, search_word2vec


def main():
    DATA_PATH = "data/processed/books_processed.csv"

    print("=" * 70)
    print("📚 SISTEM REKOMENDASI BUKU BERBASIS TEKS")
    print("Metode: TF-IDF (VSM) vs Word2Vec (Semantic)")
    print("=" * 70)

    # =============================
    # LOAD DATA
    # =============================
    df = load_dataset(DATA_PATH)

    # =============================
    # TF-IDF SETUP (UTAMA)
    # =============================
    vectorizer, tfidf_matrix = build_tfidf(df["processed_text"])

    # =============================
    # WORD2VEC SETUP (PENGEMBANGAN)
    # =============================
    tokenized_docs = df["processed_text"].apply(str.split).tolist()
    w2v_model = train_word2vec(tokenized_docs)

    doc_vectors = [
        document_vector(w2v_model, tokens)
        for tokens in tokenized_docs
    ]

    # =============================
    # CHAT LOOP
    # =============================
    while True:
        print("\nPilih metode pencarian:")
        print("1. TF-IDF + Cosine Similarity (UTAMA)")
        print("2. Word2Vec + Cosine Similarity (PENGEMBANGAN)")
        print("Ketik 'exit' untuk keluar")

        choice = input("Metode (1/2): ").strip()
        if choice.lower() == "exit":
            print("👋 Sistem selesai.")
            break

        query = input("🔍 Masukkan query: ").strip()

        print("\n📖 HASIL REKOMENDASI:")
        print("-" * 70)

        # =============================
        # TF-IDF
        # =============================
        if choice == "1":
            results = tfidf_search(
                query=query,
                df=df,
                vectorizer=vectorizer,
                tfidf_matrix=tfidf_matrix,
                preprocess_fn=preprocess,
                top_k=5
            )

            print("Metode: TF-IDF (Vector Space Model)\n")
            for i, row in enumerate(results.itertuples(), 1):
                print(f"{i}. {row.title} (similarity={row.similarity:.4f})")

        # =============================
        # WORD2VEC
        # =============================
        elif choice == "2":
            query_tokens = preprocess(query).split()
            results = search_word2vec(
                query_tokens=query_tokens,
                doc_vectors=doc_vectors,
                df=df,
                model=w2v_model,
                top_k=5
            )

            print("Metode: Word2Vec (Semantic Similarity)\n")
            for i, row in enumerate(results.itertuples(), 1):
                print(f"{i}. {row.title} (similarity={row.similarity:.4f})")

        else:
            print("⚠️ Pilihan tidak valid.")

        print("-" * 70)


if __name__ == "__main__":
    main()
