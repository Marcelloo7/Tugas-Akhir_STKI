from gensim.models import Word2Vec
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# =============================
# TRAIN WORD2VEC
# =============================
def train_word2vec(tokenized_docs, vector_size=100, window=5):
    model = Word2Vec(
        sentences=tokenized_docs,
        vector_size=vector_size,
        window=window,
        min_count=2,
        workers=4
    )
    return model


# =============================
# VEKTOR DOKUMEN (MEAN)
# =============================
def document_vector(model, tokens):
    vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)


def build_doc_vectors(model, tokenized_docs):
    return [
        document_vector(model, tokens)
        for tokens in tokenized_docs
    ]


# =============================
# SEARCH WORD2VEC
# =============================
def search_word2vec(
    query,
    df,
    model,
    doc_vectors,
    preprocess_fn,
    top_k=5
):
    query_clean = preprocess_fn(query)
    query_tokens = query_clean.split()

    query_vec = document_vector(model, query_tokens)

    scores = cosine_similarity(
        [query_vec],
        doc_vectors
    ).flatten()

    df_result = df.copy()
    df_result["similarity"] = scores

    return df_result.sort_values(
        by="similarity",
        ascending=False
    ).head(top_k)[["title", "similarity"]]
