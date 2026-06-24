import os
import joblib
import pandas as pd

from src.recommendation import recommend_items


MODEL_DIR = "models"


def load_models():
    demand_model = joblib.load(os.path.join(MODEL_DIR, "demand_model.pkl"))
    price_model = joblib.load(os.path.join(MODEL_DIR, "price_model.pkl"))
    item_similarity = joblib.load(os.path.join(MODEL_DIR, "item_similarity.pkl"))
    item_encoder = joblib.load(os.path.join(MODEL_DIR, "item_encoder.pkl"))

    return demand_model, price_model, item_similarity, item_encoder


def predict_demand(item_id: str, week: int, month: int):
    demand_model, _, _, item_encoder = load_models()

    if item_id not in item_encoder.classes_:
        return None

    item_encoded = item_encoder.transform([item_id])[0]
    prediction = demand_model.predict([[item_encoded, week, month]])[0]

    return round(float(prediction), 2)


def suggest_price(item_id: str, rental_count: int, month: int, week: int):
    _, price_model, _, item_encoder = load_models()

    if item_id not in item_encoder.classes_:
        return None

    item_encoded = item_encoder.transform([item_id])[0]
    prediction = price_model.predict([[item_encoded, rental_count, month, week]])[0]

    return round(float(prediction), 2)


def get_recommendations(item_name: str, top_n: int = 5):
    _, _, item_similarity, _ = load_models()
    return recommend_items(item_name, item_similarity, top_n)
