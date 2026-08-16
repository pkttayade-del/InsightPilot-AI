"""
kpi.py

Business KPI Generation Engine
"""

from __future__ import annotations

import pandas as pd


def generate_kpi_report(df, profile_df=None):
    """
    Generate business KPI report.

    Parameters
    ----------
    df : pandas.DataFrame
        Input business dataset.

    profile_df : pandas.DataFrame, optional
        Dataset profile. Currently not required by the KPI engine.

    Returns
    -------
    dict
        Business KPI report containing:
        - financial_kpis
        - category_performance
    """

    report = {
        "financial_kpis": {
            "total_revenue": None,
            "total_profit": None,
            "profit_margin": None,
            "average_transaction_value": None,
            "revenue_column": None,
            "profit_column": None,
        },
        "category_performance": {},
    }

    # --------------------------------------------------
    # Validate dataset
    # --------------------------------------------------

    if df is None or df.empty:
        return report

    # --------------------------------------------------
    # Detect numerical columns
    # --------------------------------------------------

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        return report

    # --------------------------------------------------
    # Revenue column detection
    # --------------------------------------------------

    revenue_keywords = [
        "revenue",
        "sales",
        "sale",
        "amount",
        "income",
        "turnover",
        "total_sales",
        "total revenue",
    ]

    profit_keywords = [
        "profit",
        "net_profit",
        "gross_profit",
        "earnings",
    ]

    revenue_column = None
    profit_column = None

    for column in numeric_columns:

        column_name = str(column).lower().strip()

        if revenue_column is None:

            if any(
                keyword in column_name
                for keyword in revenue_keywords
            ):
                revenue_column = column

        if profit_column is None:

            if any(
                keyword in column_name
                for keyword in profit_keywords
            ):
                profit_column = column

    # --------------------------------------------------
    # Revenue fallback
    # --------------------------------------------------

    if revenue_column is None:

        revenue_column = numeric_columns[0]

    # --------------------------------------------------
    # Calculate Revenue
    # --------------------------------------------------

    total_revenue = None
    average_transaction_value = None

    revenue_series = pd.to_numeric(
        df[revenue_column],
        errors="coerce",
    ).dropna()

    if not revenue_series.empty:

        total_revenue = float(
            revenue_series.sum()
        )

        average_transaction_value = float(
            revenue_series.mean()
        )

    # --------------------------------------------------
    # Calculate Profit
    # --------------------------------------------------

    total_profit = None

    if profit_column is not None:

        profit_series = pd.to_numeric(
            df[profit_column],
            errors="coerce",
        ).dropna()

        if not profit_series.empty:

            total_profit = float(
                profit_series.sum()
            )

    # --------------------------------------------------
    # Calculate Profit Margin
    # --------------------------------------------------

    profit_margin = None

    if (
        total_revenue is not None
        and total_revenue != 0
        and total_profit is not None
    ):

        profit_margin = (
            total_profit
            / total_revenue
            * 100
        )

    # --------------------------------------------------
    # Store Financial KPIs
    # --------------------------------------------------

    report["financial_kpis"] = {
        "total_revenue": total_revenue,
        "total_profit": total_profit,
        "profit_margin": profit_margin,
        "average_transaction_value":
            average_transaction_value,
        "revenue_column": revenue_column,
        "profit_column": profit_column,
    }

    # --------------------------------------------------
    # Detect categorical columns
    # --------------------------------------------------

    categorical_columns = df.select_dtypes(
        include=[
            "object",
            "string",
            "category",
        ]
    ).columns.tolist()

    # --------------------------------------------------
    # Category Performance
    # --------------------------------------------------

    if revenue_column is not None:

        for column in categorical_columns:

            try:

                temp = df[
                    [
                        column,
                        revenue_column,
                    ]
                ].copy()

                temp[revenue_column] = pd.to_numeric(
                    temp[revenue_column],
                    errors="coerce",
                )

                temp = temp.dropna(
                    subset=[
                        column,
                        revenue_column,
                    ]
                )

                if temp.empty:
                    continue

                grouped = (
                    temp
                    .groupby(column)[
                        revenue_column
                    ]
                    .sum()
                    .sort_values(
                        ascending=False
                    )
                )

                if grouped.empty:
                    continue

                top_value = grouped.index[0]
                bottom_value = grouped.index[-1]

                report[
                    "category_performance"
                ][column] = {

                    "top": {
                        "value": str(
                            top_value
                        ),
                        "revenue": float(
                            grouped.iloc[0]
                        ),
                    },

                    "bottom": {
                        "value": str(
                            bottom_value
                        ),
                        "revenue": float(
                            grouped.iloc[-1]
                        ),
                    },
                }

            except Exception:
                continue

    return report