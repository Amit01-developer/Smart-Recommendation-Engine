import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_item_similarity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build item-item similarity matrix using collaborative filtering.
    """

    user_item_matrix = df.pivot_table(
        index="StudentID",
        columns="ItemName",
        values="RentalCount",
        aggfunc="sum",
        fill_value=0
    )

    item_similarity = cosine_similarity(user_item_matrix.T)

    item_similarity_df = pd.DataFrame(
        item_similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )

    return item_similarity_df


def recommend_items(item_name: str, similarity_df: pd.DataFrame, top_n: int = 5):
    """
    Recommend similar items based on cosine similarity.
    """

    if item_name not in similarity_df.columns:
        return []

    similar_items = similarity_df[item_name].sort_values(ascending=False)[1:top_n + 1]

    recommendations = [
        {
            "item": item,
            "similarity_score": round(float(score), 4)
        }
        for item, score in similar_items.items()
    ]

    return recommendations
