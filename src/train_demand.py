import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cleaning import load_data, clean_data
from src.recommendation import build_item_similarity


DATA_PATH = "data/Online Retail.xlsx"
MODEL_DIR = "models"


def train_models():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading dataset...")
    raw_df = load_data(DATA_PATH)

    print("Cleaning dataset...")
    df = clean_data(raw_df)

    print("Building recommendation model...")
    item_similarity_df = build_item_similarity(df)

    print("Preparing demand prediction dataset...")
    demand_df = df.groupby(["ItemID", "ItemName", "Week", "Month"])["RentalCount"].sum().reset_index()

    item_encoder = LabelEncoder()
    demand_df["ItemID_encoded"] = item_encoder.fit_transform(demand_df["ItemID"])

    X = demand_df[["ItemID_encoded", "Week", "Month"]]
    y = demand_df["RentalCount"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    demand_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=15
    )

    print("Training demand prediction model...")
    demand_model.fit(X_train, y_train)

    y_pred = demand_model.predict(X_test)

    print("\nDemand Model Evaluation")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("R2 Score:", r2_score(y_test, y_pred))

    print("\nPreparing price prediction dataset...")
    price_df = df.groupby(["ItemID", "ItemName", "RentalCount", "Month", "Week"])["RentPrice"].mean().reset_index()

    price_df["ItemID_encoded"] = item_encoder.transform(price_df["ItemID"])

    X_price = price_df[["ItemID_encoded", "RentalCount", "Month", "Week"]]
    y_price = price_df["RentPrice"]

    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X_price, y_price, test_size=0.2, random_state=42
    )

    price_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=15
    )

    print("Training price prediction model...")
    price_model.fit(X_train_p, y_train_p)

    price_pred = price_model.predict(X_test_p)

    print("\nPrice Model Evaluation")
    print("MAE:", mean_absolute_error(y_test_p, price_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test_p, price_pred)))
    print("R2 Score:", r2_score(y_test_p, price_pred))

    print("\nSaving models...")
    joblib.dump(demand_model, os.path.join(MODEL_DIR, "demand_model.pkl"))
    joblib.dump(price_model, os.path.join(MODEL_DIR, "price_model.pkl"))
    joblib.dump(item_similarity_df, os.path.join(MODEL_DIR, "item_similarity.pkl"))
    joblib.dump(item_encoder, os.path.join(MODEL_DIR, "item_encoder.pkl"))
    joblib.dump(df, os.path.join(MODEL_DIR, "cleaned_data.pkl"))

    print("\nAll models saved successfully inside models/ folder.")


if __name__ == "__main__":
    train_models()
