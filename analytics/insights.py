"""
analytics/insights.py

AI-style business insight generation utilities for the
AI Business Analytics Copilot.

This module provides reusable analytical insight functions
for:

- Revenue analysis
- Category analysis
- Trend analysis
- Correlation analysis
- Outlier analysis
- Combined business insights

The module is intentionally independent of Streamlit so it
can be used by the dashboard, tests, or other Python modules.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import math

import pandas as pd


# ============================================================
# GENERAL HELPERS
# ============================================================

def _safe_float(value: Any) -> Optional[float]:
    """
    Safely convert a value to float.

    Returns None when conversion is impossible.
    """

    if value is None:
        return None

    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (TypeError, ValueError):
        return None


def _format_number(
    value: Any,
    decimals: int = 2
) -> str:
    """
    Format a number safely for human-readable insights.
    """

    number = _safe_float(value)

    if number is None:
        return "N/A"

    return f"{number:,.{decimals}f}"


def _format_percent(
    value: Any,
    decimals: int = 1
) -> str:
    """
    Format a percentage.
    """

    number = _safe_float(value)

    if number is None:
        return "N/A"

    return f"{number:.{decimals}f}%"


def _validate_dataframe(
    df: Any
) -> bool:
    """
    Check whether a valid non-empty DataFrame was supplied.
    """

    return (
        isinstance(df, pd.DataFrame)
        and not df.empty
    )


def _numeric_columns(
    df: pd.DataFrame
) -> list[str]:
    """
    Return numerical columns.
    """

    if not _validate_dataframe(df):
        return []

    return df.select_dtypes(
        include="number"
    ).columns.tolist()


def _find_column(
    df: pd.DataFrame,
    keywords: Iterable[str]
) -> Optional[str]:
    """
    Find a likely column using keyword matching.

    Matching is case-insensitive.
    """

    if not _validate_dataframe(df):
        return None

    columns = list(df.columns)

    lowered = {
        str(column).lower().strip(): column
        for column in columns
    }

    # Exact match first
    for keyword in keywords:

        keyword_lower = keyword.lower().strip()

        if keyword_lower in lowered:
            return lowered[keyword_lower]

    # Partial match second
    for column in columns:

        column_name = str(column).lower().strip()

        for keyword in keywords:

            if keyword.lower() in column_name:
                return column

    return None


def _extract_value(
    data: Any,
    keys: Iterable[str]
) -> Any:
    """
    Extract a value from dictionaries or objects.

    Supports both dictionaries and simple objects.
    """

    if data is None:
        return None

    if isinstance(data, dict):

        for key in keys:

            if key in data:
                return data[key]

        # Case-insensitive fallback
        lowered = {
            str(key).lower(): value
            for key, value in data.items()
        }

        for key in keys:

            if key.lower() in lowered:
                return lowered[key.lower()]

    else:

        for key in keys:

            if hasattr(data, key):
                return getattr(data, key)

    return None


def _extract_list(
    data: Any,
    keys: Iterable[str]
) -> list[Any]:
    """
    Extract a list-like value from a dictionary/object.
    """

    value = _extract_value(
        data,
        keys
    )

    if value is None:
        return []

    if isinstance(value, (list, tuple, set)):
        return list(value)

    return [value]


# ============================================================
# REVENUE INSIGHTS
# ============================================================

def generate_revenue_insight(
    df: Optional[pd.DataFrame] = None,
    revenue_column: Optional[str] = None
) -> list[str]:
    """
    Generate revenue-related business insights.

    Detects:

    - Total revenue
    - Average revenue
    - Maximum revenue
    - Minimum revenue
    - Revenue concentration
    """

    insights: list[str] = []

    if not _validate_dataframe(df):
        return [
            "Revenue insight unavailable because no valid dataset was provided."
        ]

    if revenue_column is None:

        revenue_column = _find_column(
            df,
            [
                "revenue",
                "sales",
                "sale",
                "turnover",
                "income"
            ]
        )

    if revenue_column is None:
        return [
            "No revenue or sales column could be automatically identified."
        ]

    if revenue_column not in df.columns:
        return [
            f"Revenue column '{revenue_column}' was not found in the dataset."
        ]

    values = pd.to_numeric(
        df[revenue_column],
        errors="coerce"
    ).dropna()

    if values.empty:
        return [
            "No valid numerical revenue values were available for analysis."
        ]

    total = values.sum()
    average = values.mean()
    maximum = values.max()
    minimum = values.min()

    insights.append(
        f"Total revenue is {_format_number(total)}."
    )

    insights.append(
        f"Average revenue per record is {_format_number(average)}."
    )

    insights.append(
        f"The highest recorded revenue is {_format_number(maximum)}, "
        f"while the lowest is {_format_number(minimum)}."
    )

    if average != 0:

        spread = (
            (maximum - minimum)
            / abs(average)
        ) * 100

        if spread > 200:

            insights.append(
                "Revenue shows substantial variation across records, "
                "which may indicate a mix of high-value and low-value transactions."
            )

    if total < 0:

        insights.append(
            "Warning: total revenue is negative. "
            "Check the source data and transaction signs."
        )

    return insights


# ============================================================
# CATEGORY INSIGHTS
# ============================================================

def generate_category_insights(
    df: Optional[pd.DataFrame] = None,
    category_column: Optional[str] = None,
    value_column: Optional[str] = None,
    top_n: int = 5
) -> list[str]:
    """
    Generate insights about category performance.
    """

    insights: list[str] = []

    if not _validate_dataframe(df):

        return [
            "Category insight unavailable because no valid dataset was provided."
        ]

    if category_column is None:

        category_column = _find_column(
            df,
            [
                "category",
                "product_category",
                "segment",
                "department",
                "type"
            ]
        )

    if value_column is None:

        value_column = _find_column(
            df,
            [
                "revenue",
                "sales",
                "profit",
                "amount",
                "value"
            ]
        )

    if category_column is None:

        return [
            "No suitable category column could be automatically identified."
        ]

    if value_column is None:

        return [
            "No suitable numerical value column could be identified for category analysis."
        ]

    if (
        category_column not in df.columns
        or value_column not in df.columns
    ):

        return [
            "The selected category or value column does not exist."
        ]

    temp = df[
        [
            category_column,
            value_column
        ]
    ].copy()

    temp[value_column] = pd.to_numeric(
        temp[value_column],
        errors="coerce"
    )

    temp = temp.dropna(
        subset=[
            category_column,
            value_column
        ]
    )

    if temp.empty:

        return [
            "No valid category records were available."
        ]

    grouped = (
        temp
        .groupby(category_column)[value_column]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    if grouped.empty:

        return [
            "No category performance results were available."
        ]

    top_category = grouped.index[0]
    top_value = grouped.iloc[0]

    insights.append(
        f"'{top_category}' is the top-performing category "
        f"with {_format_number(top_value)} in {value_column.lower()}."
    )

    if len(grouped) > 1:

        second_category = grouped.index[1]
        second_value = grouped.iloc[1]

        insights.append(
            f"'{second_category}' ranks second with "
            f"{_format_number(second_value)}."
        )

    bottom_category = grouped.index[-1]
    bottom_value = grouped.iloc[-1]

    if len(grouped) > 1:

        insights.append(
            f"'{bottom_category}' is the lowest-performing category "
            f"with {_format_number(bottom_value)}."
        )

    total_value = grouped.sum()

    if total_value != 0:

        share = (
            top_value
            / abs(total_value)
        ) * 100

        insights.append(
            f"The top category contributes approximately "
            f"{_format_percent(share)} of the total."
        )

        if share >= 50:

            insights.append(
                "Business performance is highly concentrated in the "
                "top category, creating potential dependency risk."
            )

    return insights[:top_n + 4]


# ============================================================
# TREND INSIGHTS
# ============================================================

def generate_trend_insights(
    df: Optional[pd.DataFrame] = None,
    date_column: Optional[str] = None,
    value_column: Optional[str] = None,
    frequency: str = "M"
) -> list[str]:
    """
    Generate time-series trend insights.
    """

    insights: list[str] = []

    if not _validate_dataframe(df):

        return [
            "Trend insight unavailable because no valid dataset was provided."
        ]

    if date_column is None:

        date_column = _find_column(
            df,
            [
                "date",
                "order_date",
                "transaction_date",
                "sale_date",
                "timestamp"
            ]
        )

    if value_column is None:

        value_column = _find_column(
            df,
            [
                "revenue",
                "sales",
                "profit",
                "amount",
                "value"
            ]
        )

    if date_column is None:

        return [
            "No suitable date column could be automatically identified."
        ]

    if value_column is None:

        return [
            "No suitable numerical value column could be identified for trend analysis."
        ]

    if (
        date_column not in df.columns
        or value_column not in df.columns
    ):

        return [
            "The selected date or value column does not exist."
        ]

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

        return [
            "No valid date/value records were available for trend analysis."
        ]

    try:

        trend = (
            temp
            .set_index(date_column)
            .sort_index()[value_column]
            .resample(frequency)
            .sum()
            .dropna()
        )

    except Exception:

        return [
            "The selected time frequency could not be used for trend analysis."
        ]

    if len(trend) < 2:

        return [
            "At least two time periods are required to determine a trend."
        ]

    first_value = float(trend.iloc[0])
    last_value = float(trend.iloc[-1])

    if first_value != 0:

        growth = (
            (last_value - first_value)
            / abs(first_value)
        ) * 100

    else:

        growth = None

    if last_value > first_value:

        if growth is not None:

            insights.append(
                f"{value_column.title()} shows an upward trend, "
                f"with approximately {_format_percent(growth)} growth "
                f"from the first to the latest period."
            )

        else:

            insights.append(
                f"{value_column.title()} increased from the first "
                "to the latest period."
            )

    elif last_value < first_value:

        if growth is not None:

            insights.append(
                f"{value_column.title()} shows a downward trend, "
                f"changing by {_format_percent(growth)} "
                f"from the first to the latest period."
            )

        else:

            insights.append(
                f"{value_column.title()} decreased from the first "
                "to the latest period."
            )

    else:

        insights.append(
            f"{value_column.title()} remained relatively stable "
            "between the first and latest periods."
        )

    maximum_period = trend.idxmax()
    minimum_period = trend.idxmin()

    insights.append(
        f"The strongest period was {maximum_period.strftime('%b %Y')} "
        f"with {_format_number(trend.max())}."
    )

    insights.append(
        f"The weakest period was {minimum_period.strftime('%b %Y')} "
        f"with {_format_number(trend.min())}."
    )

    if len(trend) >= 3:

        recent = float(trend.iloc[-1])
        previous = float(trend.iloc[-2])

        if previous != 0:

            recent_change = (
                (recent - previous)
                / abs(previous)
            ) * 100

            if recent_change > 10:

                insights.append(
                    f"The latest period increased by "
                    f"{_format_percent(recent_change)} "
                    "compared with the previous period."
                )

            elif recent_change < -10:

                insights.append(
                    f"The latest period decreased by "
                    f"{_format_percent(abs(recent_change))} "
                    "compared with the previous period."
                )

    return insights


# ============================================================
# CORRELATION INSIGHTS
# ============================================================

def generate_correlation_insights(
    df: Optional[pd.DataFrame] = None,
    method: str = "pearson",
    threshold: float = 0.7
) -> list[str]:
    """
    Generate insights from numerical correlations.
    """

    insights: list[str] = []

    if not _validate_dataframe(df):

        return [
            "Correlation insight unavailable because no valid dataset was provided."
        ]

    numeric_df = df.select_dtypes(
        include="number"
    )

    if numeric_df.shape[1] < 2:

        return [
            "At least two numerical columns are required for correlation analysis."
        ]

    method = method.lower()

    if method not in [
        "pearson",
        "spearman",
        "kendall"
    ]:

        method = "pearson"

    correlation = numeric_df.corr(
        method=method
    )

    pairs = []

    columns = correlation.columns.tolist()

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            col_a = columns[i]
            col_b = columns[j]

            value = correlation.loc[
                col_a,
                col_b
            ]

            if pd.isna(value):
                continue

            pairs.append(
                (
                    col_a,
                    col_b,
                    float(value)
                )
            )

    if not pairs:

        return [
            "No valid correlations were found."
        ]

    pairs.sort(
        key=lambda item: abs(item[2]),
        reverse=True
    )

    strong_pairs = [
        pair
        for pair in pairs
        if abs(pair[2]) >= threshold
    ]

    if not strong_pairs:

        strongest = pairs[0]

        insights.append(
            f"The strongest relationship is between "
            f"'{strongest[0]}' and '{strongest[1]}' "
            f"with a correlation of {strongest[2]:.2f}."
        )

        insights.append(
            f"No correlations exceeded the configured "
            f"strong-correlation threshold of {threshold:.2f}."
        )

        return insights

    for col_a, col_b, value in strong_pairs[:5]:

        strength = abs(value)

        if strength >= 0.9:
            strength_label = "very strong"

        elif strength >= 0.7:
            strength_label = "strong"

        else:
            strength_label = "moderate"

        direction = (
            "positive"
            if value > 0
            else "negative"
        )

        insights.append(
            f"'{col_a}' and '{col_b}' have a "
            f"{strength_label} {direction} correlation "
            f"of {value:.2f}."
        )

    insights.append(
        "Correlation indicates association between variables "
        "and does not by itself prove causation."
    )

    return insights


# ============================================================
# OUTLIER INSIGHTS
# ============================================================

def generate_outlier_insights(
    df: Optional[pd.DataFrame] = None,
    columns: Optional[Iterable[str]] = None
) -> list[str]:
    """
    Detect numerical outliers using the IQR method.
    """

    insights: list[str] = []

    if not _validate_dataframe(df):

        return [
            "Outlier insight unavailable because no valid dataset was provided."
        ]

    if columns is None:

        columns = _numeric_columns(
            df
        )

    columns = [
        column
        for column in columns
        if column in df.columns
    ]

    if not columns:

        return [
            "No numerical columns were available for outlier analysis."
        ]

    results = []

    for column in columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (
            (values < lower)
            | (values > upper)
        )

        count = int(mask.sum())

        percentage = (
            count / len(values)
        ) * 100

        results.append(
            (
                column,
                count,
                percentage
            )
        )

    if not results:

        return [
            "No significant IQR-based outliers were detected."
        ]

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    for column, count, percentage in results[:5]:

        if percentage >= 10:

            severity = "high"

        elif percentage >= 5:

            severity = "moderate"

        else:

            severity = "low"

        insights.append(
            f"'{column}' contains {count} detected outlier(s), "
            f"representing {_format_percent(percentage)} of valid values "
            f"({severity} concentration)."
        )

    total_outliers = sum(
        item[1]
        for item in results
    )

    if total_outliers > 0:

        insights.append(
            "Outliers should be investigated before making major "
            "business decisions because they may represent either "
            "important events or data-quality issues."
        )

    return insights


# ============================================================
# BUSINESS INSIGHTS
# ============================================================

def generate_business_insights(
    kpi_report: Any = None,
    eda_report: Any = None,
    df: Optional[pd.DataFrame] = None
) -> dict[str, Any]:
    """
    Generate the complete business-insight package.

    Parameters
    ----------
    kpi_report:
        KPI analysis result.

    eda_report:
        EDA analysis result.

    df:
        Optional source dataframe.

    Returns
    -------
    dict
        Dictionary containing:

        revenue
        category
        trend
        correlation
        outlier
        all
        total_insights
    """

    revenue_insights: list[str] = []
    category_insights: list[str] = []
    trend_insights: list[str] = []
    correlation_insights: list[str] = []
    outlier_insights: list[str] = []

    # --------------------------------------------------------
    # Try to recover dataframe from reports when df is omitted
    # --------------------------------------------------------

    if not _validate_dataframe(df):

        possible_df = _extract_value(
            kpi_report,
            [
                "df",
                "dataframe",
                "data"
            ]
        )

        if _validate_dataframe(possible_df):

            df = possible_df

    if not _validate_dataframe(df):

        possible_df = _extract_value(
            eda_report,
            [
                "df",
                "dataframe",
                "data"
            ]
        )

        if _validate_dataframe(possible_df):

            df = possible_df

    # --------------------------------------------------------
    # Detect business columns
    # --------------------------------------------------------

    revenue_column = None
    profit_column = None
    category_column = None
    date_column = None

    if _validate_dataframe(df):

        revenue_column = _find_column(
            df,
            [
                "revenue",
                "sales",
                "sale",
                "turnover"
            ]
        )

        profit_column = _find_column(
            df,
            [
                "profit",
                "net_profit",
                "gross_profit"
            ]
        )

        category_column = _find_column(
            df,
            [
                "category",
                "product_category",
                "segment",
                "department",
                "type"
            ]
        )

        date_column = _find_column(
            df,
            [
                "date",
                "order_date",
                "transaction_date",
                "sale_date",
                "timestamp"
            ]
        )

    # --------------------------------------------------------
    # Revenue
    # --------------------------------------------------------

    if _validate_dataframe(df):

        revenue_insights = generate_revenue_insight(
            df=df,
            revenue_column=revenue_column
        )

    else:

        # Try KPI report fallback
        revenue_value = _extract_value(
            kpi_report,
            [
                "revenue",
                "total_revenue",
                "sales",
                "total_sales"
            ]
        )

        if revenue_value is not None:

            revenue_insights.append(
                f"Total revenue is {_format_number(revenue_value)}."
            )

        else:

            revenue_insights.append(
                "Revenue insights could not be generated because "
                "no source dataset or revenue KPI was available."
            )

    # --------------------------------------------------------
    # Category
    # --------------------------------------------------------

    if _validate_dataframe(df):

        category_insights = generate_category_insights(
            df=df,
            category_column=category_column,
            value_column=revenue_column
        )

    else:

        category_insights.append(
            "Category insights require a source dataset "
            "with category and numerical business data."
        )

    # --------------------------------------------------------
    # Trend
    # --------------------------------------------------------

    if _validate_dataframe(df):

        trend_value_column = (
            revenue_column
            or profit_column
        )

        trend_insights = generate_trend_insights(
            df=df,
            date_column=date_column,
            value_column=trend_value_column
        )

    else:

        trend_insights.append(
            "Trend insights require a source dataset "
            "containing date and numerical business columns."
        )

    # --------------------------------------------------------
    # Correlation
    # --------------------------------------------------------

    if _validate_dataframe(df):

        correlation_insights = (
            generate_correlation_insights(
                df=df
            )
        )

    else:

        correlation_insights.append(
            "Correlation insights require at least two "
            "numerical variables."
        )

    # --------------------------------------------------------
    # Outliers
    # --------------------------------------------------------

    if _validate_dataframe(df):

        outlier_insights = (
            generate_outlier_insights(
                df=df
            )
        )

    else:

        outlier_insights.append(
            "Outlier insights require a source dataset "
            "with numerical columns."
        )

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    all_insights = (
        revenue_insights
        + category_insights
        + trend_insights
        + correlation_insights
        + outlier_insights
    )

    # Remove empty values
    all_insights = [
        str(insight).strip()
        for insight in all_insights
        if insight is not None
        and str(insight).strip()
    ]

    return {
        "revenue": revenue_insights,
        "category": category_insights,
        "trend": trend_insights,
        "correlation": correlation_insights,
        "outlier": outlier_insights,
        "all": all_insights,
        "total_insights": len(all_insights)
    }


# ============================================================
# SIMPLE INSIGHT SUMMARY
# ============================================================

def summarize_business_insights(
    insights: Any
) -> str:
    """
    Convert the generated insight dictionary into a
    compact natural-language summary.
    """

    if not isinstance(insights, dict):

        return "No business insights are available."

    all_insights = insights.get(
        "all",
        []
    )

    if not all_insights:

        return "No business insights are available."

    total = len(all_insights)

    preview = all_insights[:3]

    summary = (
        f"{total} business insight(s) were generated."
    )

    for insight in preview:

        summary += f" {insight}"

    return summary


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "generate_revenue_insight",
    "generate_category_insights",
    "generate_trend_insights",
    "generate_correlation_insights",
    "generate_outlier_insights",
    "generate_business_insights",
    "summarize_business_insights",
]