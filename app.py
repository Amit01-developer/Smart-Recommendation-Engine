import os
import sys
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.predict import predict_demand, suggest_price, get_recommendations


st.set_page_config(
    page_title="CampusMitra Smart Recommendation Engine",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 CampusMitra Smart Recommendation Engine")
st.write("ML-powered item recommendation, demand forecasting, and rental price suggestion system.")

MODEL_DIR = "models"

required_files = [
    "demand_model.pkl",
    "price_model.pkl",
    "item_similarity.pkl",
    "item_encoder.pkl",
    "cleaned_data.pkl"
]

missing_files = [
    file for file in required_files
    if not os.path.exists(os.path.join(MODEL_DIR, file))
]

if missing_files:
    st.error("Models not found. Please run this command first:")
    st.code("python src/train_demand.py")
    st.stop()

df = joblib.load(os.path.join(MODEL_DIR, "cleaned_data.pkl"))
item_encoder = joblib.load(os.path.join(MODEL_DIR, "item_encoder.pkl"))

st.sidebar.header("Input Panel")

item_names = sorted(df["ItemName"].dropna().unique().tolist())
selected_item_name = st.sidebar.selectbox("Select Item for Recommendation", item_names)

item_map = df[["ItemID", "ItemName"]].drop_duplicates()
selected_item_id = item_map[item_map["ItemName"] == selected_item_name]["ItemID"].iloc[0]

week = st.sidebar.slider("Week Number", 1, 52, 25)
month = st.sidebar.slider("Month", 1, 12, 6)
expected_rental_count = st.sidebar.slider("Expected Rental Count", 1, 100, 10)

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🔁 Recommended Items")
    recommendations = get_recommendations(selected_item_name, 5)

    if recommendations:
        for rec in recommendations:
            st.write(f"**{rec['item']}**")
            st.caption(f"Similarity Score: {rec['similarity_score']}")
    else:
        st.warning("No recommendations found.")

with col2:
    st.subheader("📈 Demand Prediction")
    demand = predict_demand(selected_item_id, week, month)

    if demand is not None:
        st.metric("Predicted Demand", demand)
    else:
        st.warning("Item not found in trained model.")

with col3:
    st.subheader("💰 Price Suggestion")
    price = suggest_price(selected_item_id, expected_rental_count, month, week)

    if price is not None:
        st.metric("Suggested Rent Price", f"₹{price}")
    else:
        st.warning("Item not found in trained model.")

st.divider()

st.subheader("📊 Top 10 Most Rented Items")

top_items = df["ItemName"].value_counts().head(10)

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(top_items.index, top_items.values)
ax.set_xlabel("Rental Count")
ax.set_ylabel("Item Name")
ax.set_title("Top 10 Most Rented Items")
ax.invert_yaxis()
st.pyplot(fig)

st.subheader("📅 Monthly Rental Demand")

monthly_demand = df.groupby("Month")["RentalCount"].sum()

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.bar(monthly_demand.index.astype(str), monthly_demand.values)
ax2.set_xlabel("Month")
ax2.set_ylabel("Total Rentals")
ax2.set_title("Monthly Rental Demand")
st.pyplot(fig2)

st.divider()

st.subheader("📄 Sample Cleaned Data")
st.dataframe(df.head(20))
