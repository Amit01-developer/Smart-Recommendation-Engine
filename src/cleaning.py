import pandas as pd


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load Online Retail Excel dataset.
    """
    df = pd.read_excel(file_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and map Online Retail dataset into CampusMitra-style rental data.
    """

    df = df.rename(columns={
        "CustomerID": "StudentID",
        "StockCode": "ItemID",
        "Description": "ItemName",
        "InvoiceDate": "RentalDate",
        "Quantity": "RentalCount",
        "UnitPrice": "RentPrice"
    })

    required_columns = [
        "StudentID",
        "ItemID",
        "ItemName",
        "RentalDate",
        "RentalCount",
        "RentPrice"
    ]

    df = df[required_columns]

    df = df.dropna(subset=["StudentID", "ItemName"])

    df = df[df["RentalCount"] > 0]
    df = df[df["RentPrice"] > 0]

    df["StudentID"] = df["StudentID"].astype(int).astype(str)
    df["ItemID"] = df["ItemID"].astype(str)
    df["ItemName"] = df["ItemName"].astype(str).str.strip()
    df["RentalDate"] = pd.to_datetime(df["RentalDate"])

    df = df.drop_duplicates()

    df["TotalRent"] = df["RentalCount"] * df["RentPrice"]
    df["Month"] = df["RentalDate"].dt.month
    df["Day"] = df["RentalDate"].dt.day
    df["DayOfWeek"] = df["RentalDate"].dt.dayofweek
    df["Week"] = df["RentalDate"].dt.isocalendar().week.astype(int)

    return df


if __name__ == "__main__":
    data = load_data("data/Online Retail.xlsx")
    cleaned_data = clean_data(data)
    print(cleaned_data.head())
    print(cleaned_data.shape)
