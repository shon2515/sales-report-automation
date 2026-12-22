import pandas as pd
from io import BytesIO


def summarize(df):

    profile = pd.DataFrame({
        "Column": [str(c) for c in df.columns],
        "Type": df.dtypes.astype(str).tolist(),
        "Missing": df.isna().sum().tolist(),
        "Unique": df.nunique().tolist()
    })

    numeric = df.select_dtypes(include="number")

    stats = (
        numeric.describe().T
        if not numeric.empty
        else pd.DataFrame()
    )

    return profile, stats


def make_report(df, profile, stats, grouped, monthly):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {
                "strings_to_formulas": False,
                "strings_to_urls": False
            }
        }
    ) as writer:

        df.to_excel(
            writer,
            sheet_name="Data",
            index=False
        )

        profile.to_excel(
            writer,
            sheet_name="Column Profile",
            index=False
        )

        if not stats.empty:
            stats.to_excel(
                writer,
                sheet_name="Numeric Summary"
            )

        if grouped is not None:
            grouped.to_excel(
                writer,
                sheet_name="Group Analysis"
            )

        if monthly is not None:
            monthly.to_excel(
                writer,
                sheet_name="Monthly Trend"
            )

    return output.getvalue()