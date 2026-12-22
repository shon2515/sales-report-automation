import pandas as pd
import streamlit as st
from analysis import analyze_sales
from io import BytesIO

st.set_page_config(
    page_title="Sales Report Automation",
    layout="wide"
)

st.title("Sales Report Automation")

uploaded_file = st.file_uploader(
    "Upload your Excel file",
    type=["xlsx"]
)

if uploaded_file is not None:

    try:
        df, removed = analyze_sales(uploaded_file)

    except Exception as e:
        st.error(f"Cannot analyze file: {e}")
        st.stop()

    if df.empty:
        st.warning("No valid sales data found.")
        st.stop()

    st.caption(f"Invalid rows removed: {removed}")

    # Key metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Revenue",
        f"₩{df['sales'].sum():,.0f}"
    )

    col2.metric(
        "Units Sold",
        f"{df['quantity'].sum():,.0f}"
    )

    col3.metric(
        "Product Types",
        df["product"].nunique()
    )

    # Cleaned data
    st.subheader("Sales Data")

    st.dataframe(df)

    # Product analysis
    st.subheader("Sales by Product")

    product_sales = (
        df.groupby("product")["sales"].sum()
    )

    st.bar_chart(product_sales)

    # Monthly analysis
    st.subheader("Monthly Sales Trend")

    monthly_sales = (
        df.groupby(
            df["date"].dt.to_period("M").astype(str)
        )["sales"].sum()
    )

    st.line_chart(monthly_sales)
        # Generate Excel report
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Cleaned Data", index=False)
        product_sales.to_excel(writer, sheet_name="Product Sales")
        monthly_sales.to_excel(writer, sheet_name="Monthly Sales")

    # Download report
    st.subheader("Download Report")

    st.download_button(
        label="Download Excel Report",
        data=output.getvalue(),
        file_name="Sales_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )