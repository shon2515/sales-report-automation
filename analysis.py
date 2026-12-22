import pandas as pd


def analyze_sales(file):

    df = pd.read_excel(file)

    original_count = len(df)

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()

    required = [
        "date", "product",
        "quantity", "unit_price"
    ]

    # Check required columns
    if not set(required).issubset(df.columns):
        raise ValueError("Required columns are missing.")

    # Convert data types
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df["product"] = (
        df["product"].astype("string").str.strip()
    )

    for col in ["quantity", "unit_price"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    # Remove invalid rows
    df = df.dropna(subset=required)

    df = df[
        (df["product"] != "") &
        (df["quantity"] > 0) &
        (df["quantity"] < float("inf")) &
        (df["unit_price"] >= 0) &
        (df["unit_price"] < float("inf"))
    ].copy()

    # Calculate sales
    df["sales"] = df["quantity"] * df["unit_price"]

    removed_rows = original_count - len(df)

    return df, removed_rows


if __name__ == "__main__":

    df, removed = analyze_sales(
        "data/sample_sales.xlsx"
    )

    print(df)
    print("Total Sales:", df["sales"].sum())
    print("Removed Rows:", removed)