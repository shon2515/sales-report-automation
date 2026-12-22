import streamlit as st
import pandas as pd

from analysis import summarize, make_report

st.set_page_config(
    page_title="Universal Excel Analyzer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Universal Excel Analyzer")

st.write(
    "Upload any structured Excel dataset "
    "to explore, analyze and generate reports."
)

uploaded_file = st.file_uploader(
    "Upload Excel file",
    type=["xlsx", "xls", "xlsm"]
)

if uploaded_file is None:
    st.info("Please upload an Excel file.")
    st.stop()

# Load workbook and select a sheet

try:

    with pd.ExcelFile(uploaded_file) as workbook:

        sheet = st.sidebar.selectbox(
            "Select sheet",
            workbook.sheet_names
        )

        header_row = st.sidebar.number_input(
            "Header row",
            min_value=1,
            max_value=100,
            value=1
        )

        df = pd.read_excel(
            workbook,
            sheet_name=sheet,
            header=int(header_row) - 1
        )

except Exception as e:

    st.error(f"Cannot read Excel file: {e}")
    st.stop()


# Data cleaning options

st.sidebar.header("Data Cleaning")

if st.sidebar.checkbox("Remove empty rows", value=True):
    df = df.dropna(how="all")

if st.sidebar.checkbox("Remove duplicate rows"):
    df = df.drop_duplicates()

if df.empty:
    st.warning("No data found in this sheet.")
    st.stop()


# Overview

st.header("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Rows", f"{len(df):,}")
col2.metric("Columns", len(df.columns))
col3.metric("Missing Values", int(df.isna().sum().sum()))
col4.metric("Duplicate Rows", int(df.duplicated().sum()))

st.subheader("Data Preview")

st.dataframe(df.head(100))


# Statistical analysis

profile, stats = summarize(df)

st.header("Data Quality Analysis")

st.dataframe(profile)

st.bar_chart(
    profile.set_index("Column")["Missing"]
)

st.header("Statistical Summary")

if not stats.empty:
    st.dataframe(stats)
else:
    st.info("No numeric columns detected.")


# Select columns for analysis

numeric_cols = df.select_dtypes(
    include="number"
).columns.tolist()

st.header("Interactive Data Analysis")

group_col = st.selectbox(
    "Group by column",
    df.columns.tolist()
)

metric_options = [None] + numeric_cols

metric_col = st.selectbox(
    "Select metric",
    metric_options,
    format_func=lambda x: (
        "Row count" if x is None else str(x)
    )
)

aggregation = "sum"

if metric_col is None:

    grouped = df.groupby(
        group_col, sort=False
    ).size()

else:

    aggregation = st.selectbox(
        "Aggregation method",
        ["sum", "mean", "min", "max", "count"]
    )

    grouped = df.groupby(
        group_col, sort=False
    )[metric_col].agg(aggregation)

grouped = grouped.sort_values(ascending=False)

chart_data = grouped.head(20).copy()
chart_data.index = chart_data.index.map(str)

st.bar_chart(chart_data)

st.dataframe(grouped.to_frame("Value"))


# Monthly trend analysis

st.header("Time Series Analysis")

monthly = None

date_cols = [
    c for c in df.columns
    if c not in numeric_cols
]

date_col = st.selectbox(
    "Select date column",
    [None] + date_cols,
    format_func=lambda x: (
        "None" if x is None else str(x)
    )
)

if date_col is not None:

    dates = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    if dates.notna().any():

        month_key = dates.dt.to_period("M").astype("string")

        if metric_col is None:

            monthly = df.groupby(month_key).size()

        else:

            monthly = df.groupby(month_key)[
                metric_col
            ].agg(aggregation)

        st.line_chart(monthly)

    else:

        st.warning("No valid dates found.")


# Export report

st.header("Download Report")

report = make_report(
    df, profile, stats, grouped, monthly
)

st.download_button(
    label="Download Excel Analysis Report",
    data=report,
    file_name="Excel_Analysis_Report.xlsx",
    mime=(
        "application/vnd.openxmlformats-"
        "officedocument.spreadsheetml.sheet"
    )
)