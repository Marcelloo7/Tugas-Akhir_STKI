from sklearn.metrics.pairwise import cosine_similarity

def rank_documents(query_vec, doc_matrix, df, top_k=5):
    scores = cosine_similarity(query_vec, doc_matrix).flatten()
    df_result = df.copy()
    df_result["similarity"] = scores
    return df_result.sort_values(
        by="similarity", ascending=False
    ).head(top_k)
