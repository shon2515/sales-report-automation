"""Smart Data Analysis Assistant — Streamlit workspace."""
from io import BytesIO
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_ui import business_dashboard, ml_workspace
from analysis import (
    prepare_data, sample_data, numeric_data, summarize, quality_metrics,
    group_analysis, trend_analysis, outlier_report, make_report, parse_dates,
)

st.set_page_config(page_title="Smart Data Analysis Assistant", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1650px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {
    border: 1px solid rgba(110,130,154,.22); border-radius: 13px;
    padding: 17px 16px; min-height: 110px;
}
[data-testid="stSidebar"] {border-right: 1px solid rgba(110,130,154,.16);}
h1 {letter-spacing: -.035em; font-size: 2.25rem;}
h2 {letter-spacing: -.025em;}
</style>
""", unsafe_allow_html=True)

PALETTE = ["#2563EB", "#0D9488", "#7C3AED", "#E59A32", "#64748B", "#DB5E78"]
MAX_ROWS, MAX_COLS = 150_000, 200

def show_chart(fig, height=350):
    fig.update_layout(
        height=height, margin=dict(l=12, r=12, t=18, b=12),
        colorway=PALETTE, legend_title_text="",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

def display_series(series, label="Group"):
    result = pd.DataFrame({label: series.index.to_list(), "Value": series.to_numpy()})
    result[label] = result[label].map(lambda x: "(Missing)" if pd.isna(x) else str(x))
    result["Value"] = pd.to_numeric(result["Value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return result

def group_chart(grouped, chart_kind, top_n):
    chart_data = display_series(grouped.head(top_n)).dropna(subset=["Value"])
    if chart_data.empty:
        st.info("No valid values to chart for this selection.")
        return
    if chart_kind == "Donut":
        if (chart_data["Value"] < 0).any() or chart_data["Value"].sum() <= 0:
            st.info("Donut charts require non-negative values with a positive total.")
            return
        fig = px.pie(chart_data, names="Group", values="Value", hole=.56, color_discrete_sequence=PALETTE)
    else:
        chart_data = chart_data.iloc[::-1]
        fig = px.bar(chart_data, x="Value", y="Group", orientation="h",
                     color_discrete_sequence=[PALETTE[0]])
        fig.update_yaxes(categoryorder="array", categoryarray=chart_data["Group"].tolist())
    show_chart(fig, min(640, max(310, 100 + len(chart_data)*24)))

st.sidebar.title("Smart Data")
st.sidebar.caption("ANALYSIS ASSISTANT")
page = st.sidebar.radio("Workspace", [
    "Overview", "Business Dashboard", "Data Explorer", "Data Quality", "Advanced Analysis", "Machine Learning", "Export Reports"
], label_visibility="collapsed", key="navigation")
st.sidebar.divider()
source = st.sidebar.radio("Data source", ["Try sample dataset", "Upload own file"], key="source")
is_demo = source == "Try sample dataset"

if is_demo:
    raw = sample_data()
    file_name = "Synthetic sales demo"
    source_note = "Synthetic demo • 360 simulated orders, plus deliberately added quality issues"
else:
    uploaded = st.sidebar.file_uploader("Upload Excel or CSV", type=["xlsx", "xls", "xlsm", "csv"])
    if uploaded is None:
        st.title("Smart Data Analysis Assistant")
        st.write("Explore, clean, visualize and report on structured Excel and CSV data.")
        st.info("Choose a file in the sidebar or select **Try sample dataset** to explore the demo.")
        st.stop()
    file_name = uploaded.name
    source_note = "Uploaded dataset"
    extension = Path(file_name).suffix.lower()
    try:
        if extension == ".csv":
            encoding = st.sidebar.selectbox("CSV encoding", ["utf-8-sig", "cp949", "latin-1"])
            separator = st.sidebar.selectbox("CSV separator", ["Auto", ",", ";", "Tab"])
            header_row = st.sidebar.number_input("Header row", min_value=1, max_value=100, value=1)
            if separator == "Auto":
                try:
                    text_sample = uploaded.getvalue()[:16384].decode(encoding, errors="replace")
                    sep = csv.Sniffer().sniff(text_sample, delimiters=",;\t|").delimiter
                except csv.Error:
                    sep = ","
            else:
                sep = "\t" if separator == "Tab" else separator
            raw = pd.read_csv(BytesIO(uploaded.getvalue()), sep=sep, engine="python",
                              encoding=encoding, header=int(header_row)-1)
        else:
            with pd.ExcelFile(BytesIO(uploaded.getvalue())) as workbook:
                sheet = st.sidebar.selectbox("Excel sheet", workbook.sheet_names)
                header_row = st.sidebar.number_input("Header row", min_value=1, max_value=100, value=1)
                raw = pd.read_excel(workbook, sheet_name=sheet, header=int(header_row)-1)
            source_note += f" • Sheet: {sheet}"
    except Exception as error:
        st.title("Smart Data Analysis Assistant")
        st.error(f"Could not read this file: {error}")
        st.info("Check the worksheet, header row, file type or CSV encoding.")
        st.stop()

raw = prepare_data(raw)
if raw.empty or len(raw.columns) == 0:
    st.warning("The selected file or sheet has no data. Try a different header row or sheet.")
    st.stop()
if len(raw) > MAX_ROWS or len(raw.columns) > MAX_COLS:
    st.warning(f"This demo supports up to {MAX_ROWS:,} rows and {MAX_COLS} columns. Please split large files.")
    st.stop()
raw_quality = quality_metrics(raw)
st.sidebar.divider()
with st.sidebar.expander("Cleaning & filters", expanded=False):
    remove_empty = st.checkbox("Remove fully empty rows", value=True)
    remove_duplicates = st.checkbox("Remove duplicate rows", value=False)
    replace_inf = st.checkbox("Replace infinite numbers with missing", value=True)
    clean = raw.copy()
    if remove_empty:
        clean = clean.dropna(how="all")
    if remove_duplicates:
        clean = clean.drop_duplicates()
    if replace_inf:
        clean = clean.replace([np.inf, -np.inf], np.nan)
    eligible_filters = [col for col in clean.columns if 1 <= clean[col].nunique() <= 100]
    filter_col = st.selectbox("Filter column", [None]+eligible_filters,
                              format_func=lambda x: "No filter" if x is None else x)
    df = clean
    if filter_col is not None:
        choices = sorted(clean[filter_col].dropna().astype(str).unique().tolist())
        selected = st.multiselect("Include values", choices, default=choices)
        include_missing = st.checkbox("Include missing values", value=True)
        mask = clean[filter_col].notna() & clean[filter_col].astype(str).isin(selected)
        if include_missing:
            mask |= clean[filter_col].isna()
        df = clean.loc[mask]
if df.empty:
    st.warning("No rows remain after cleaning or filtering. Adjust the sidebar settings.")
    st.stop()

numeric = numeric_data(df)
numeric_cols = numeric.columns.tolist()
profile, stats = summarize(df)
quality = quality_metrics(df)
# Group and trend choices shared by dashboard, analysis and export.
preferred_groups = [c for c in df.columns if str(c).lower() in ["category", "region", "product"]]
short_groups = [c for c in df.columns if 1 < df[c].nunique() <= 50]
group_default = (preferred_groups or short_groups or list(df.columns))[0]
metric_default = next((c for c in numeric_cols if c.lower() in ["sales", "revenue"]), None)
date_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
date_default = next((c for c in date_cols if pd.api.types.is_datetime64_any_dtype(df[c])), None)
if date_default is None:
    date_default = next((c for c in date_cols if "date" in c.lower()), None)
with st.sidebar.expander("Analysis settings", expanded=False):
    group_col = st.selectbox("Group by", list(df.columns),
                             index=list(df.columns).index(group_default))
    metric_options = [None]+numeric_cols
    metric_col = st.selectbox("Metric", metric_options,
                              index=metric_options.index(metric_default),
                              format_func=lambda x: "Row count" if x is None else x)
    agg = "sum" if metric_col is None else st.selectbox("Aggregation", ["sum", "mean", "median", "min", "max", "count"])
    date_options = [None]+date_cols
    date_col = st.selectbox("Date column", date_options, index=date_options.index(date_default),
                            format_func=lambda x: "No date selected" if x is None else x)
    grain = st.selectbox("Time interval", ["Monthly", "Quarterly", "Yearly", "Daily"])
    top_n = st.slider("Chart groups", 5, 25, 10)
# Numeric calculations use finite data, without altering the exported raw values.
analysis_df = df.copy()
if metric_col is not None:
    analysis_df[metric_col] = numeric[metric_col]
grouped = group_analysis(analysis_df, group_col, metric_col, agg)
monthly, valid_dates = None, 0
if date_col is not None:
    monthly, valid_dates = trend_analysis(analysis_df, date_col, metric_col, agg,
                                           {"Monthly":"M","Quarterly":"Q","Yearly":"Y","Daily":"D"}[grain])

metric_label = "Row count" if metric_col is None else f"{metric_col} · {agg}"
st.title("Smart Data Analysis Assistant")
st.caption(source_note)
st.markdown(f"**{page}**")
st.text(f"{file_name}  |  {len(df):,} rows × {len(df.columns)} columns")
if is_demo:
    st.caption("Example data only — not a real company or customer dataset.")

if page == "Overview":
    a,b,c,d = st.columns(4)
    a.metric("Rows", f"{quality['rows']:,}")
    b.metric("Columns", f"{quality['columns']:,}")
    c.metric("Completeness", f"{quality['completeness']:.1f}%")
    d.metric("Duplicate rows", f"{quality['duplicates']:,}")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader(f"{metric_label} by {group_col}")
        group_chart(grouped, "Bar", top_n)
        st.caption(f"Top {min(top_n,len(grouped))} groups; change metric and group in the sidebar.")
    with right:
        st.subheader("Time trend")
        if monthly is not None and not monthly.empty:
            trend = display_series(monthly, "Period")
            show_chart(px.line(trend, x="Period", y="Value", markers=True,
                               color_discrete_sequence=[PALETTE[1]]))
            st.caption(f"{metric_label} • {valid_dates:,} of {len(df):,} rows have parsed dates.")
        else:
            st.info("Select a date column under Analysis settings to plot trends.")
    st.subheader("What the data shows")
    with st.container(border=True):
        st.write(f"• {quality['missing']:,} missing cells and {quality['duplicates']:,} duplicate rows in the current view.")
        valid = grouped.dropna()
        if not valid.empty:
            st.write(f"• The highest {metric_label} is {valid.iloc[0]:,.2f} for {valid.index[0]}.")
        if monthly is not None and not monthly.dropna().empty:
            best = monthly.dropna().idxmax()
            st.write(f"• The highest observed {grain.lower()} value is {monthly[best]:,.2f} in {best}.")
        st.caption("Rule-based descriptive insights, not AI-generated conclusions or predictions.")
    st.subheader("Data preview")
    st.dataframe(df.head(30), width="stretch", hide_index=True)

elif page == "Business Dashboard":
    business_dashboard(df, show_chart)

elif page == "Machine Learning":
    ml_workspace(df, show_chart)

elif page == "Data Explorer":
    st.subheader("Explore the current dataset")
    cols = st.multiselect("Visible columns", list(df.columns), default=list(df.columns),
                          key="explore_columns")
    rows = st.slider("Preview rows", 10, 500, 100)
    if cols:
        st.dataframe(df[cols].head(rows), hide_index=True, width="stretch")
    else:
        st.info("Select at least one column.")
    st.caption("The preview is limited; analysis and export use all rows in the current filtered dataset.")
    st.subheader("Group comparison")
    chart_type = st.radio("Chart", ["Bar", "Donut"], horizontal=True)
    group_chart(grouped, chart_type, top_n)
    st.dataframe(display_series(grouped), hide_index=True, width="stretch")
    st.subheader("Time trend")
    if monthly is not None and not monthly.empty:
        trend = display_series(monthly, "Period")
        show_chart(px.line(trend, x="Period", y="Value", markers=True,
                           color_discrete_sequence=[PALETTE[1]]))
        st.caption(f"Valid date rows: {valid_dates:,}/{len(df):,}. Periods without observations are not imputed.")
        st.dataframe(trend, hide_index=True, width="stretch")
    else:
        st.info("Choose a date column under Analysis settings.")

elif page == "Data Quality":
    a,b,c = st.columns(3)
    a.metric("Completeness", f"{quality['completeness']:.1f}%")
    b.metric("Missing cells", f"{quality['missing']:,}")
    c.metric("Duplicate rows", f"{quality['duplicates']:,}")
    st.caption("Completeness = non-missing cells ÷ total cells; it is not an overall accuracy score.")
    st.write(f"Source: {raw_quality['rows']:,} rows, {raw_quality['duplicates']:,} duplicates. "
             f"After cleaning: {len(clean):,} rows. Current filtered view: {len(df):,} rows.")
    bad = profile.sort_values("Missing (%)", ascending=False)
    st.subheader("Missingness by column")
    if bad["Missing"].sum():
        show_chart(px.bar(bad[bad["Missing"]>0].head(25).iloc[::-1],
                          x="Missing (%)", y="Column", orientation="h",
                          color_discrete_sequence=[PALETTE[3]]))
    else:
        st.success("No missing cells in the current filtered dataset.")
    st.subheader("Column profile")
    st.dataframe(profile, width="stretch", hide_index=True)
    st.subheader("Potential outliers (IQR)")
    outliers = outlier_report(df)
    if outliers.empty:
        st.info("No numeric columns have enough variation for the IQR method.")
    else:
        st.dataframe(outliers.round(3), width="stretch", hide_index=True)
        st.caption("Values beyond Q1 − 1.5×IQR or Q3 + 1.5×IQR are flagged. They are not automatically removed; a valid extreme observation is not necessarily an error.")

elif page == "Advanced Analysis":
    if not numeric_cols:
        st.info("No numeric columns were detected. Check data types and try a dataset with numeric measures.")
    else:
        st.subheader("Descriptive statistics")
        st.dataframe(stats.round(3), width="stretch")
        st.subheader("Distribution and potential outliers")
        value_col = st.selectbox("Numeric column", numeric_cols)
        values = numeric[[value_col]].dropna()
        if values.empty:
            st.info("This column has no finite numeric values.")
        else:
            left,right = st.columns(2)
            with left:
                show_chart(px.histogram(values, x=value_col, nbins=30,
                                        color_discrete_sequence=[PALETTE[0]]))
            with right:
                show_chart(px.box(values, y=value_col, points="outliers",
                                  color_discrete_sequence=[PALETTE[1]]))
        st.subheader("Correlation")
        if len(numeric_cols) >= 2:
            corr_cols = st.multiselect("Numeric columns (up to 20)", numeric_cols,
                                       default=numeric_cols[:8], max_selections=20)
            method = st.radio("Method", ["Pearson", "Spearman"], horizontal=True)
            if len(corr_cols) >= 2:
                corr = numeric[corr_cols].corr(method=method.lower(), min_periods=3)
                fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=corr.columns, y=corr.index,
                                           zmin=-1,zmax=1,colorscale="RdBu",reversescale=True,
                                           text=np.round(corr.to_numpy(),2), texttemplate="%{text:.2f}"))
                fig.update_yaxes(autorange="reversed")
                show_chart(fig, max(380, 100+35*len(corr_cols)))
                st.caption("Correlation uses paired non-missing values. It does not establish causation; undefined correlations are blank.")
            else:
                st.info("Choose at least two numeric columns.")
            st.subheader("Relationship between two measures")
            x,y = st.columns(2)
            with x:
                x_col = st.selectbox("X axis", numeric_cols, index=0)
            with y:
                y_col = st.selectbox("Y axis", numeric_cols, index=1)
            if x_col != y_col:
                paired = numeric[[x_col,y_col]].dropna()
                if len(paired):
                    plotted = paired.sample(min(5000,len(paired)), random_state=42)
                    show_chart(px.scatter(plotted, x=x_col,y=y_col,opacity=.7,
                                          color_discrete_sequence=[PALETTE[0]]))
                    st.caption(f"Plot shows {len(plotted):,} of {len(paired):,} complete pairs.")
                else:
                    st.info("No complete numeric pairs.")
            else:
                st.info("Choose different columns for the two axes.")
        else:
            st.info("Correlation and scatter plots require two or more numeric columns.")

else:
    st.subheader("Export Excel analysis report")
    st.write("Download the current filtered data, quality profile, descriptive statistics, group comparison, available time trend, correlation and potential outliers.")
    st.caption(f"Rows included: {len(df):,} • {metric_label} by {group_col}. Change the analysis settings in the sidebar before exporting.")
    export_corr = numeric[numeric_cols[:20]].corr(min_periods=3) if len(numeric_cols)>=2 else None
    if len(numeric_cols)>20:
        st.caption("Export correlation uses the first 20 numeric columns to limit report size.")
    try:
        report = make_report(df, profile, stats, grouped, monthly, export_corr, outlier_report(df))
        st.download_button("Download Excel report", data=report,
                           file_name="Smart_Data_Analysis_Report.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           type="primary")
        st.caption("Workbook includes formatted sheets and frozen headers. Uploaded strings remain plain text.")
    except Exception as error:
        st.error(f"Could not create the report: {error}")
