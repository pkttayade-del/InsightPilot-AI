"""
analytics/kpis.py

KPI calculation utilities for the
AI Business Analytics Copilot.

This module provides reusable functions for:

- Revenue
- Profit
- Profit margin
- Cost
- Quantity
- Average order value
- Revenue growth
- Profit growth
- Business KPI summaries
- Automatic business-column detection

Built with:
- Pandas
"""

from __future__ import annotations

from typing import Optional

import pandas as pd


# ============================================================
# GENERAL HELPERS
# ============================================================

def _validate_dataframe(df: pd.DataFrame) -> bool:
    """
    Check whether the dataframe is valid and non-empty.
    """

    return (
        isinstance(df, pd.DataFrame)
        and not df.empty
    )


def _safe_numeric(
    df: pd.DataFrame,
    column: Optional[str]
) -> pd.Series:
    """
    Safely convert a dataframe column to numeric values.
    """

    if (
        not column
        or column not in df.columns
    ):
        return pd.Series(
            dtype="float64"
        )

    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


def _sum_column(
    df: pd.DataFrame,
    column: Optional[str]
) -> float:
    """
    Safely calculate the sum of a column.
    """

    values = _safe_numeric(
        df,
        column
    )

    if values.empty:
        return 0.0

    return float(
        values.sum()
    )


def _mean_column(
    df: pd.DataFrame,
    column: Optional[str]
) -> float:
    """
    Safely calculate the mean of a column.
    """

    values = _safe_numeric(
        df,
        column
    ).dropna()

    if values.empty:
        return 0.0

    return float(
        values.mean()
    )


# ============================================================
# BASIC KPI CALCULATIONS
# ============================================================

def calculate_total_revenue(
    df: pd.DataFrame,
    revenue_column: Optional[str]
) -> float:
    """
    Calculate total revenue.
    """

    if not _validate_dataframe(df):
        return 0.0

    return _sum_column(
        df,
        revenue_column
    )


def calculate_total_profit(
    df: pd.DataFrame,
    profit_column: Optional[str]
) -> float:
    """
    Calculate total profit.
    """

    if not _validate_dataframe(df):
        return 0.0

    return _sum_column(
        df,
        profit_column
    )


def calculate_total_cost(
    df: pd.DataFrame,
    cost_column: Optional[str]
) -> float:
    """
    Calculate total cost.
    """

    if not _validate_dataframe(df):
        return 0.0

    return _sum_column(
        df,
        cost_column
    )


def calculate_total_quantity(
    df: pd.DataFrame,
    quantity_column: Optional[str]
) -> float:
    """
    Calculate total quantity.
    """

    if not _validate_dataframe(df):
        return 0.0

    return _sum_column(
        df,
        quantity_column
    )


# ============================================================
# PROFIT MARGIN
# ============================================================

def calculate_profit_margin(
    revenue: float,
    profit: float
) -> float:
    """
    Calculate profit margin as a percentage.

    Formula:

        Profit Margin =
            (Profit / Revenue) * 100
    """

    if revenue == 0:
        return 0.0

    return float(
        (profit / revenue) * 100
    )


# ============================================================
# AVERAGE ORDER VALUE
# ============================================================

def calculate_average_order_value(
    df: pd.DataFrame,
    revenue_column: Optional[str]
) -> float:
    """
    Calculate average revenue per record/order.

    Formula:

        AOV = Total Revenue / Number of Records
    """

    if not _validate_dataframe(df):
        return 0.0

    revenue = calculate_total_revenue(
        df,
        revenue_column
    )

    record_count = len(df)

    if record_count == 0:
        return 0.0

    return float(
        revenue / record_count
    )


# ============================================================
# GROWTH CALCULATIONS
# ============================================================

def calculate_growth_percentage(
    current_value: float,
    previous_value: float
) -> float:
    """
    Calculate percentage growth.

    Formula:

        Growth % =
            ((Current - Previous) / Previous) * 100
    """

    if previous_value == 0:
        return 0.0

    return float(
        (
            (current_value - previous_value)
            / previous_value
        ) * 100
    )


def calculate_period_growth(
    df: pd.DataFrame,
    value_column: Optional[str],
    date_column: Optional[str]
) -> float:
    """
    Calculate growth between the previous and
    current time period.

    Uses monthly periods.

    Returns:
        Growth percentage.
    """

    if not _validate_dataframe(df):
        return 0.0

    if (
        not value_column
        or not date_column
        or value_column not in df.columns
        or date_column not in df.columns
    ):
        return 0.0

    temp = df[
        [
            date_column,
            value_column
        ]
    ].copy()

    temp[date_column] = pd.to_datetime(
        temp[date_column],
        errors="coerce"
    )

    temp[value_column] = pd.to_numeric(
        temp[value_column],
        errors="coerce"
    )

    temp = temp.dropna()

    if temp.empty:
        return 0.0

    monthly = (
        temp
        .set_index(date_column)
        .sort_index()[value_column]
        .resample("ME")
        .sum()
    )

    monthly = monthly.dropna()

    if len(monthly) < 2:
        return 0.0

    previous_value = float(
        monthly.iloc[-2]
    )

    current_value = float(
        monthly.iloc[-1]
    )

    return calculate_growth_percentage(
        current_value,
        previous_value
    )


# ============================================================
# BUSINESS COLUMN DETECTION
# ============================================================

def detect_kpi_columns(
    df: pd.DataFrame
) -> dict[str, Optional[str]]:
    """
    Automatically identify likely business columns.

    Returns:

        {
            "revenue": ...,
            "profit": ...,
            "cost": ...,
            "quantity": ...,
            "date": ...,
            "category": ...
        }
    """

    result = {
        "revenue": None,
        "profit": None,
        "cost": None,
        "quantity": None,
        "date": None,
        "category": None
    }

    if not _validate_dataframe(df):
        return result

    columns = list(
        df.columns
    )

    # --------------------------------------------------------
    # Revenue
    # --------------------------------------------------------

    revenue_keywords = [
        "revenue",
        "sales",
        "sale",
        "turnover"
    ]

    for column in columns:

        name = str(
            column
        ).lower().strip()

        if any(
            keyword in name
            for keyword in revenue_keywords
        ):

            if pd.api.types.is_numeric_dtype(
                df[column]
            ):

                result["revenue"] = column
                break

    # --------------------------------------------------------
    # Profit
    # --------------------------------------------------------

    for column in columns:

        name = str(
            column
        ).lower().strip()

        if "profit" in name:

            if pd.api.types.is_numeric_dtype(
                df[column]
            ):

                result["profit"] = column
                break

    # --------------------------------------------------------
    # Cost
    # --------------------------------------------------------

    cost_keywords = [
        "cost",
        "expense",
        "spending"
    ]

    for column in columns:

        name = str(
            column
        ).lower().strip()

        if any(
            keyword in name
            for keyword in cost_keywords
        ):

            if pd.api.types.is_numeric_dtype(
                df[column]
            ):

                result["cost"] = column
                break

    # --------------------------------------------------------
    # Quantity
    # --------------------------------------------------------

    quantity_keywords = [
        "quantity",
        "qty",
        "units"
    ]

    for column in columns:

        name = str(
            column
        ).lower().strip()

        if any(
            keyword in name
            for keyword in quantity_keywords
        ):

            if pd.api.types.is_numeric_dtype(
                df[column]
            ):

                result["quantity"] = column
                break

    # --------------------------------------------------------
    # Date
    # --------------------------------------------------------

    date_keywords = [
        "date",
        "time",
        "month",
        "year"
    ]

    for column in columns:

        name = str(
            column
        ).lower().strip()

        if any(
            keyword in name
            for keyword in date_keywords
        ):

            parsed = pd.to_datetime(
                df[column],
                errors="coerce"
            )

            if (
                len(df[column]) > 0
                and parsed.notna().mean() >= 0.7
            ):

                result["date"] = column
                break

    # --------------------------------------------------------
    # Category
    # --------------------------------------------------------

    categorical_columns = (
        df.select_dtypes(
            include=[
                "object",
                "string",
                "category"
            ]
        )
        .columns
        .tolist()
    )

    if categorical_columns:

        preferred_keywords = [
            "category",
            "product",
            "region",
            "segment",
            "department",
            "type"
        ]

        for column in categorical_columns:

            name = str(
                column
            ).lower().strip()

            if any(
                keyword in name
                for keyword in preferred_keywords
            ):

                result["category"] = column
                break

        if result["category"] is None:

            result["category"] = (
                categorical_columns[0]
            )

    return result


# ============================================================
# MAIN KPI SUMMARY
# ============================================================

def calculate_kpi_summary(
    df: pd.DataFrame,
    revenue_column: Optional[str] = None,
    profit_column: Optional[str] = None,
    cost_column: Optional[str] = None,
    quantity_column: Optional[str] = None,
    date_column: Optional[str] = None
) -> dict:
    """
    Calculate a complete business KPI summary.

    Parameters
    ----------
    df:
        Source dataframe.

    revenue_column:
        Column containing revenue/sales.

    profit_column:
        Column containing profit.

    cost_column:
        Column containing cost/expenses.

    quantity_column:
        Column containing quantity/units.

    date_column:
        Column containing dates.

    Returns
    -------
    dict
        Dictionary containing calculated KPIs.
    """

    # --------------------------------------------------------
    # Validate dataframe
    # --------------------------------------------------------

    if not _validate_dataframe(df):

        return {
            "total_revenue": 0.0,
            "total_profit": 0.0,
            "total_cost": 0.0,
            "total_quantity": 0.0,
            "profit_margin": 0.0,
            "average_order_value": 0.0,
            "revenue_growth": 0.0,
            "profit_growth": 0.0,
            "total_records": 0,
            "revenue_column": revenue_column,
            "profit_column": profit_column,
            "cost_column": cost_column,
            "quantity_column": quantity_column,
            "date_column": date_column
        }

    # --------------------------------------------------------
    # Auto-detect missing column selections
    # --------------------------------------------------------

    detected = detect_kpi_columns(
        df
    )

    if revenue_column is None:
        revenue_column = detected[
            "revenue"
        ]

    if profit_column is None:
        profit_column = detected[
            "profit"
        ]

    if cost_column is None:
        cost_column = detected[
            "cost"
        ]

    if quantity_column is None:
        quantity_column = detected[
            "quantity"
        ]

    if date_column is None:
        date_column = detected[
            "date"
        ]

    # --------------------------------------------------------
    # Calculate core KPIs
    # --------------------------------------------------------

    total_revenue = calculate_total_revenue(
        df,
        revenue_column
    )

    total_profit = calculate_total_profit(
        df,
        profit_column
    )

    total_cost = calculate_total_cost(
        df,
        cost_column
    )

    total_quantity = calculate_total_quantity(
        df,
        quantity_column
    )

    # --------------------------------------------------------
    # Derived KPIs
    # --------------------------------------------------------

    profit_margin = calculate_profit_margin(
        total_revenue,
        total_profit
    )

    average_order_value = (
        calculate_average_order_value(
            df,
            revenue_column
        )
    )

    # --------------------------------------------------------
    # Growth
    # --------------------------------------------------------

    revenue_growth = calculate_period_growth(
        df,
        revenue_column,
        date_column
    )

    profit_growth = calculate_period_growth(
        df,
        profit_column,
        date_column
    )

    # --------------------------------------------------------
    # Return summary
    # --------------------------------------------------------

    return {
        "total_revenue": round(
            total_revenue,
            2
        ),

        "total_profit": round(
            total_profit,
            2
        ),

        "total_cost": round(
            total_cost,
            2
        ),

        "total_quantity": round(
            total_quantity,
            2
        ),

        "profit_margin": round(
            profit_margin,
            2
        ),

        "average_order_value": round(
            average_order_value,
            2
        ),

        "revenue_growth": round(
            revenue_growth,
            2
        ),

        "profit_growth": round(
            profit_growth,
            2
        ),

        "total_records": int(
            len(df)
        ),

        "revenue_column": revenue_column,
        "profit_column": profit_column,
        "cost_column": cost_column,
        "quantity_column": quantity_column,
        "date_column": date_column
    }


# ============================================================
# KPI LABEL FORMATTER
# ============================================================

def format_kpi_value(
    value: float,
    prefix: str = "",
    suffix: str = ""
) -> str:
    """
    Format a KPI value for dashboard display.
    """

    try:

        return (
            f"{prefix}"
            f"{value:,.2f}"
            f"{suffix}"
        )

    except (
        TypeError,
        ValueError
    ):

        return f"{prefix}0.00{suffix}"


# ============================================================
# EXPORT
# ============================================================

__all__ = [
    "calculate_total_revenue",
    "calculate_total_profit",
    "calculate_total_cost",
    "calculate_total_quantity",
    "calculate_profit_margin",
    "calculate_average_order_value",
    "calculate_growth_percentage",
    "calculate_period_growth",
    "detect_kpi_columns",
    "calculate_kpi_summary",
    "format_kpi_value",
]