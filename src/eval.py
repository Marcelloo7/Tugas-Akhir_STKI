def precision_at_k(recommended_titles, relevant_titles, k):
    recommended_k = recommended_titles[:k]
    relevant = set(relevant_titles)
    hit = sum(1 for title in recommended_k if title in relevant)
    return hit / k if k > 0 else 0
