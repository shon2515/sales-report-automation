"""Reusable analysis and reporting functions for Smart Data Analysis Assistant."""
from io import BytesIO
import numpy as np
import pandas as pd


def prepare_data(df):
    """Make column labels unique without changing the data values."""
    df = df.copy()
    used = set()
    names = []
    for value in df.columns:
        base = str(value).strip() or "Column"
        name, i = base, 2
        while name in used:
            name = f"{base}_{i}"
            i += 1
        used.add(name)
        names.append(name)
    df.columns = names
    return df


def sample_data():
    """Deterministic synthetic demo: no real customer information."""
    rng = np.random.default_rng(42)
    n = 360
    catalog = {
        "Technology": [("Laptop", 720), ("Monitor", 190), ("Mouse", 28)],
        "Furniture": [("Desk", 240), ("Chair", 125), ("Bookshelf", 95)],
        "Office Supplies": [("Notebook", 8), ("Paper", 15), ("Pens", 5)],
    }
    categories = rng.choice(list(catalog), n)
    products = [catalog[c][rng.integers(0, 3)] for c in categories]
    quantity = rng.integers(1, 9, n)
    price = np.round([p[1] * rng.uniform(.88, 1.12) for p in products], 2)
    sales = np.round(quantity * price, 2)
    margin = np.array([.19 if c == "Technology" else .09 if c == "Furniture" else .23
                       for c in categories]) + rng.normal(0, .07, n)
    df = pd.DataFrame({
        "Order ID": [f"D-{i+1:04d}" for i in range(n)],
        "Customer ID": [f"C-{i:03d}" for i in rng.integers(1,61,n)],
        "Order Date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
        "Category": categories,
        "Product": [p[0] for p in products],
        "Region": rng.choice(["Central", "East", "South", "West"], n),
        "Quantity": quantity,
        "Unit Price": price,
        "Sales": sales,
        "Profit": np.round(sales * margin, 2),
    }).sort_values("Order Date").reset_index(drop=True)
    df.loc[[12, 55, 107], "Region"] = None
    df.loc[[21, 91], "Profit"] = np.nan
    return pd.concat([df, df.iloc[[5, 40]]], ignore_index=True)


def numeric_data(df):
    """Treat infinities as missing in statistical calculations."""
    return df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)


def summarize(df):
    missing = df.isna().sum()
    profile = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Type": df.dtypes.astype(str).tolist(),
        "Missing": missing.tolist(),
        "Missing (%)": (missing / max(len(df), 1) * 100).round(2).tolist(),
        "Unique": df.nunique(dropna=True).tolist(),
    })
    numeric = numeric_data(df)
    stats = numeric.describe().T if len(numeric.columns) else pd.DataFrame()
    if not stats.empty:
        stats["median"] = numeric.median()
        stats["skew"] = numeric.skew()
    return profile, stats


def quality_metrics(df):
    total = int(df.shape[0] * df.shape[1])
    missing = int(df.isna().sum().sum())
    return {
        "rows": len(df), "columns": len(df.columns), "missing": missing,
        "duplicates": int(df.duplicated().sum()),
        "completeness": 100 * (1 - missing / total) if total else 0.0,
    }


def group_analysis(df, group_col, metric_col=None, aggregation="sum"):
    gb = df.groupby(group_col, sort=False, dropna=False, observed=True)
    if metric_col is None:
        result = gb.size()
    elif aggregation == "sum":
        result = gb[metric_col].sum(min_count=1)
    else:
        result = gb[metric_col].agg(aggregation)
    return result.sort_values(ascending=False, na_position="last").rename("Value")


def parse_dates(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    return pd.to_datetime(series, errors="coerce", format="mixed", utc=True).dt.tz_convert(None)


def trend_analysis(df, date_col, metric_col=None, aggregation="sum", frequency="M"):
    dates = parse_dates(df[date_col])
    valid = dates.notna()
    if not valid.any():
        return pd.Series(dtype=float, name="Value"), 0
    selected = df.loc[valid].copy()
    periods = dates.loc[valid].dt.to_period(frequency)
    gb = selected.groupby(periods, sort=True)
    if metric_col is None:
        result = gb.size()
    elif aggregation == "sum":
        result = gb[metric_col].sum(min_count=1)
    else:
        result = gb[metric_col].agg(aggregation)
    result.index = result.index.astype(str)
    return result.rename("Value"), int(valid.sum())


def outlier_report(df):
    rows = []
    for col, values in numeric_data(df).items():
        values = values.dropna()
        if len(values) < 4:
            continue
        q1, q3 = values.quantile([.25, .75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        rows.append({"Column": col, "Valid values": len(values), "Lower fence": lower,
                     "Upper fence": upper, "Potential outliers": count,
                     "Outlier (%)": 100 * count / len(values)})
    return pd.DataFrame(rows, columns=["Column", "Valid values", "Lower fence", "Upper fence",
                                      "Potential outliers", "Outlier (%)"])


def make_report(df, profile, stats, grouped=None, monthly=None, correlation=None, outliers=None):
    """Write formatted XLSX report. User strings remain plain text."""
    output = BytesIO()
    quality = quality_metrics(df)
    with pd.ExcelWriter(output, engine="xlsxwriter",
                        engine_kwargs={"options": {"strings_to_formulas": False,
                                                   "strings_to_urls": False}}) as writer:
        summary = pd.DataFrame({
            "Metric": ["Rows", "Columns", "Missing cells", "Duplicate rows", "Completeness (%)"],
            "Value": [quality["rows"], quality["columns"], quality["missing"],
                      quality["duplicates"], round(quality["completeness"], 2)]
        })
        sheets = [("Overview", summary, False), ("Data", df, False),
                  ("Column Profile", profile, False)]
        if not stats.empty:
            sheets.append(("Numeric Summary", stats, True))
        if grouped is not None and not grouped.empty:
            sheets.append(("Group Analysis", grouped.rename_axis("Group").to_frame("Value"), True))
        if monthly is not None and not monthly.empty:
            sheets.append(("Time Trend", monthly.to_frame("Value"), True))
        if correlation is not None and not correlation.empty:
            sheets.append(("Correlation", correlation, True))
        if outliers is not None and not outliers.empty:
            sheets.append(("Potential Outliers", outliers, False))
        header = writer.book.add_format({"bold": True, "font_color": "#FFFFFF",
                                         "bg_color": "#244A70", "text_wrap": True})
        for name, table, index in sheets:
            table.to_excel(writer, sheet_name=name, index=index)
            ws = writer.sheets[name]
            ws.freeze_panes(1, int(index))
            labels = ([table.index.name or "Column"] if index else []) + list(table.columns)
            for i, label in enumerate(labels):
                ws.write_string(0, i, str(label), header)
                ws.set_column(i, i, min(35, max(15, len(str(label)) + 3)))
            if labels and len(table):
                ws.autofilter(0, 0, len(table), len(labels) - 1)
    return output.getvalue()
