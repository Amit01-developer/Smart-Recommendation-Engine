# CampusMitra Smart Recommendation Engine

CampusMitra is a machine learning based recommendation system for campus rentals. It helps students discover similar rental items, predicts future item demand, and suggests a suitable rental price using historical transaction data.

The project is designed around a real campus use case where students often rent or borrow items such as books, calculators, lab coats, bicycles, electronics, and academic tools.

## Highlights

- Item-to-item recommendation engine using collaborative filtering
- Demand forecasting with Random Forest Regression
- Rental price suggestion with Random Forest Regression
- Data cleaning pipeline for transforming retail transactions into campus rental data
- Saved model artifacts with Joblib for repeatable predictions
- Streamlit dashboard for interactive recommendations, predictions, charts, and sample data
- Notebook-based experimentation plus reusable Python source files

## Problem Statement

Campus rental platforms need to answer three practical questions:

1. Which items should be recommended when a student selects an item?
2. How much demand can be expected for an item in a given week or month?
3. What rent price should be suggested based on item demand and timing?

CampusMitra solves these using a combination of collaborative filtering and regression-based machine learning models.

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Recommendation Logic | Cosine Similarity |
| Model Storage | Joblib |
| Visualization | Matplotlib, Seaborn |
| Web App | Streamlit |
| Dataset Format | Excel |

## Dataset

This project uses the Online Retail dataset as a base dataset and maps it into a campus rental context.

Expected dataset path:

```bash
data/Online Retail.xlsx
```

Column mapping:

| Original Column | CampusMitra Column | Meaning |
|---|---|---|
| CustomerID | StudentID | Student or renter identifier |
| StockCode | ItemID | Unique rental item identifier |
| Description | ItemName | Rental item name |
| InvoiceDate | RentalDate | Date of rental activity |
| Quantity | RentalCount | Number of rentals |
| UnitPrice | RentPrice | Rental price |

During preprocessing, the project removes missing records, filters invalid quantity/price values, standardizes IDs, removes duplicates, and creates time-based features such as month, day, day of week, and week number.

## Project Structure

```text
CampusMitra-Smart-Recommendation-Engine/
|-- app.py
|-- requirements.txt
|-- README.md
|-- data/
|   `-- Online Retail.xlsx
|-- models/
|   |-- cleaned_data.pkl
|   |-- demand_model.pkl
|   |-- item_encoder.pkl
|   |-- item_similarity.pkl
|   `-- price_model.pkl
|-- notebooks/
|   `-- CampusMitra_Smart_Recommendation_Engine.ipynb
`-- src/
    |-- cleaning.py
    |-- predict.py
    |-- recommendation.py
    `-- train_demand.py
```

## How It Works

### 1. Data Cleaning

`src/cleaning.py` loads the Excel dataset and converts raw retail transactions into CampusMitra rental records. It also creates additional features used by the demand and price models.

### 2. Recommendation Engine

`src/recommendation.py` builds a user-item matrix using student rental behavior. Cosine similarity is then used to find items that are frequently rented in similar patterns.

### 3. Demand Prediction

`src/train_demand.py` groups rental activity by item, week, and month. A Random Forest Regressor is trained to predict expected rental demand.

### 4. Price Suggestion

The price model uses item identity, rental count, month, and week number to suggest an estimated rent price.

### 5. Streamlit Dashboard

`app.py` loads the saved models and provides an interactive dashboard where users can:

- Select an item and view similar recommended items
- Predict demand for a selected week and month
- Suggest a rental price based on expected rental count
- View top rented items
- View monthly rental demand
- Inspect sample cleaned data

## Setup Instructions

### 1. Clone or Open the Project

```bash
cd CampusMitra-Smart-Recommendation-Engine
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Dataset

Place the dataset at:

```bash
data/Online Retail.xlsx
```

## Train the Models

Run:

```bash
python src/train_demand.py
```

This trains the recommendation, demand prediction, and price suggestion models.

Generated files:

```text
models/cleaned_data.pkl
models/demand_model.pkl
models/item_encoder.pkl
models/item_similarity.pkl
models/price_model.pkl
```

The training script also prints evaluation metrics such as MAE, RMSE, and R2 Score for the regression models.

## Run the App

Start the Streamlit dashboard:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Dashboard Preview

The Streamlit app includes:

- Recommendation panel for similar rental items
- Demand prediction metric
- Rent price suggestion metric
- Top 10 most rented items chart
- Monthly rental demand chart
- Sample cleaned dataset table

## Model Details

| Model | Method | Input Features | Output |
|---|---|---|---|
| Recommendation Engine | Cosine Similarity | Student-item rental matrix | Similar items |
| Demand Prediction | Random Forest Regressor | ItemID, Week, Month | Predicted rental demand |
| Price Suggestion | Random Forest Regressor | ItemID, RentalCount, Month, Week | Suggested rent price |

## Troubleshooting

### Models not found

If the app shows a missing model error, run:

```bash
python src/train_demand.py
```

### Dataset not found

Make sure the Excel file exists at:

```bash
data/Online Retail.xlsx
```

### Excel loading error

Install dependencies again:

```bash
pip install -r requirements.txt
```

The `openpyxl` package is required for reading `.xlsx` files.

## Future Enhancements

- Add student login and personalized recommendations
- Include availability status for rental items
- Add item category filters
- Improve price prediction using seasonality and item condition
- Deploy the Streamlit app online
- Connect the system with a real campus inventory database

## Resume Line

Built CampusMitra, an ML-powered smart recommendation engine for campus rentals using collaborative filtering, Random Forest based demand forecasting, and rental price prediction with an interactive Streamlit dashboard.

## Author

Developed as a machine learning project for campus item discovery, demand prediction, and rental price optimization.
