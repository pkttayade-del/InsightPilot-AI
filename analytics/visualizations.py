"""
analytics/visualizations.py

Visualization utilities for AI Business Analytics Copilot.

This module provides both:
    create_*()
and
    plot_*()

function names so that the visualization layer remains compatible
with the application integration.
"""

from __future__ import annotations

from typing import Optional, Iterable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# GENERAL HELPERS
# ============================================================

def _empty_figure(title: str = "No data available") -> go.Figure:
    fig = go.Figure()

    fig.update_layout(
        title=title,
        template="plotly_white",
        height=450,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[
            {
                "text": "No suitable data available.",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 16},
            }
        ],
    )

    return fig


def _validate_dataframe(df: pd.DataFrame) -> bool:
    return isinstance(df, pd.DataFrame) and not df.empty


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    if not _validate_dataframe(df):
        return []

    return df.select_dtypes(include="number").columns.tolist()


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    if not _validate_dataframe(df):
        return []

    return df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()


def _apply_common_layout(
    fig: go.Figure,
    height: int = 450,
) -> go.Figure:

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(
            l=50,
            r=30,
            t=70,
            b=50,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    return fig


# ============================================================
# DATASET OVERVIEW
# ============================================================

def create_dataset_overview_chart(
    df: pd.DataFrame,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure("Dataset overview unavailable")

    numerical = len(_numeric_columns(df))
    categorical = len(_categorical_columns(df))
    other = max(
        0,
        len(df.columns) - numerical - categorical,
    )

    data = pd.DataFrame(
        {
            "Type": [
                "Numerical",
                "Categorical",
                "Other",
            ],
            "Count": [
                numerical,
                categorical,
                other,
            ],
        }
    )

    fig = px.bar(
        data,
        x="Type",
        y="Count",
        text="Count",
        title="Dataset Column Composition",
    )

    fig.update_traces(textposition="outside")

    return _apply_common_layout(fig)


# ============================================================
# MISSING VALUES
# ============================================================

def create_missing_values_chart(
    df: pd.DataFrame,
    top_n: int = 20,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure("Missing-value analysis unavailable")

    missing = (
        df.isna()
        .sum()
        .sort_values(ascending=False)
    )

    missing = missing[missing > 0].head(top_n)

    if missing.empty:
        return _empty_figure("No missing values detected")

    data = missing.reset_index()
    data.columns = ["Column", "Missing Values"]

    fig = px.bar(
        data,
        x="Missing Values",
        y="Column",
        orientation="h",
        text="Missing Values",
        title="Missing Values by Column",
    )

    fig.update_traces(textposition="outside")

    fig.update_layout(
        yaxis=dict(categoryorder="total ascending")
    )

    return _apply_common_layout(
        fig,
        height=max(450, len(data) * 30),
    )


# ============================================================
# REVENUE TREND
# ============================================================

def create_revenue_trend_chart(
    df: pd.DataFrame,
    date_column: str,
    revenue_column: str,
    frequency: str = "M",
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure("Revenue trend unavailable")

    if (
        date_column not in df.columns
        or revenue_column not in df.columns
    ):
        return _empty_figure(
            "Invalid date or revenue column"
        )

    temp = df[
        [date_column, revenue_column]
    ].copy()

    temp[date_column] = pd.to_datetime(
        temp[date_column],
        errors="coerce",
    )

    temp[revenue_column] = pd.to_numeric(
        temp[revenue_column],
        errors="coerce",
    )

    temp = temp.dropna()

    if temp.empty:
        return _empty_figure(
            "No valid revenue-date records"
        )

    temp = (
        temp
        .set_index(date_column)
        .sort_index()
    )

    trend = (
        temp[revenue_column]
        .resample(frequency)
        .sum()
        .reset_index()
    )

    fig = px.line(
        trend,
        x=date_column,
        y=revenue_column,
        markers=True,
        title="Revenue Trend",
    )

    fig.update_xaxes(title="Date")
    fig.update_yaxes(title="Revenue")

    return _apply_common_layout(fig)


# ============================================================
# REVENUE BY CATEGORY
# ============================================================

def create_category_performance_chart(
    df: pd.DataFrame,
    category_column: str,
    value_column: str,
    top_n: int = 10,
    aggregation: str = "sum",
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Category analysis unavailable"
        )

    if (
        category_column not in df.columns
        or value_column not in df.columns
    ):
        return _empty_figure(
            "Invalid category or value column"
        )

    temp = df[
        [category_column, value_column]
    ].copy()

    temp[value_column] = pd.to_numeric(
        temp[value_column],
        errors="coerce",
    )

    temp = temp.dropna(
        subset=[category_column]
    )

    if aggregation == "mean":
        grouped = temp.groupby(
            category_column
        )[value_column].mean()

    elif aggregation == "median":
        grouped = temp.groupby(
            category_column
        )[value_column].median()

    elif aggregation == "count":
        grouped = temp.groupby(
            category_column
        )[value_column].count()

    else:
        grouped = temp.groupby(
            category_column
        )[value_column].sum()

    grouped = (
        grouped
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )

    if grouped.empty:
        return _empty_figure(
            "No category results"
        )

    fig = px.bar(
        grouped,
        x=value_column,
        y=category_column,
        orientation="h",
        text=value_column,
        title=(
            f"Top {top_n} "
            f"{category_column} by "
            f"{aggregation.title()}"
        ),
    )

    fig.update_traces(
        texttemplate="%{text:,.2f}",
        textposition="outside",
    )

    fig.update_layout(
        yaxis=dict(
            categoryorder="total ascending"
        )
    )

    return _apply_common_layout(
        fig,
        height=max(450, len(grouped) * 40),
    )


# ============================================================
# REVENUE VS PROFIT
# ============================================================

def create_revenue_profit_chart(
    df: pd.DataFrame,
    revenue_column: str,
    profit_column: str,
    date_column: Optional[str] = None,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Revenue vs profit unavailable"
        )

    if (
        revenue_column not in df.columns
        or profit_column not in df.columns
    ):
        return _empty_figure(
            "Invalid revenue or profit column"
        )

    temp = df[
        [revenue_column, profit_column]
    ].copy()

    temp[revenue_column] = pd.to_numeric(
        temp[revenue_column],
        errors="coerce",
    )

    temp[profit_column] = pd.to_numeric(
        temp[profit_column],
        errors="coerce",
    )

    if date_column and date_column in df.columns:

        temp[date_column] = pd.to_datetime(
            df.loc[temp.index, date_column],
            errors="coerce",
        )

        temp = temp.dropna()

        if temp.empty:
            return _empty_figure(
                "No valid revenue/profit data"
            )

        temp = (
            temp
            .set_index(date_column)
            .sort_index()
            .resample("M")
            .sum()
            .reset_index()
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=temp[date_column],
                y=temp[revenue_column],
                mode="lines+markers",
                name="Revenue",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=temp[date_column],
                y=temp[profit_column],
                mode="lines+markers",
                name="Profit",
            )
        )

        fig.update_layout(
            title="Revenue vs Profit Trend",
            xaxis_title="Date",
            yaxis_title="Amount",
        )

    else:

        totals = pd.DataFrame(
            {
                "Metric": [
                    "Revenue",
                    "Profit",
                ],
                "Value": [
                    temp[revenue_column].sum(),
                    temp[profit_column].sum(),
                ],
            }
        )

        fig = px.bar(
            totals,
            x="Metric",
            y="Value",
            text="Value",
            title="Total Revenue vs Profit",
        )

        fig.update_traces(
            texttemplate="%{text:,.2f}",
            textposition="outside",
        )

    return _apply_common_layout(fig)


# ============================================================
# CATEGORY SHARE
# ============================================================

def create_category_share_chart(
    df: pd.DataFrame,
    category_column: str,
    value_column: str,
    top_n: int = 8,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Category share unavailable"
        )

    if (
        category_column not in df.columns
        or value_column not in df.columns
    ):
        return _empty_figure(
            "Invalid category or value column"
        )

    temp = df[
        [category_column, value_column]
    ].copy()

    temp[value_column] = pd.to_numeric(
        temp[value_column],
        errors="coerce",
    )

    temp = temp.dropna()

    if temp.empty:
        return _empty_figure(
            "No valid category data"
        )

    grouped = (
        temp
        .groupby(category_column)[value_column]
        .sum()
        .sort_values(ascending=False)
    )

    if len(grouped) > top_n:

        top = grouped.head(top_n).copy()

        other = grouped.iloc[top_n:].sum()

        if other > 0:
            top.loc["Other"] = other

        grouped = top

    data = grouped.reset_index()

    fig = px.pie(
        data,
        names=category_column,
        values=value_column,
        hole=0.4,
        title=(
            f"{value_column} Share by "
            f"{category_column}"
        ),
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
    )

    return _apply_common_layout(fig)


# ============================================================
# CORRELATION HEATMAP
# ============================================================

def create_correlation_heatmap(
    df: pd.DataFrame,
    method: str = "pearson",
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Correlation analysis unavailable"
        )

    numeric_df = df.select_dtypes(
        include="number"
    )

    if numeric_df.shape[1] < 2:
        return _empty_figure(
            "At least two numerical columns are required"
        )

    method = method.lower()

    if method not in [
        "pearson",
        "spearman",
        "kendall",
    ]:
        method = "pearson"

    correlation = numeric_df.corr(
        method=method
    )

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title=(
            f"Correlation Heatmap "
            f"({method.title()})"
        ),
    )

    return _apply_common_layout(
        fig,
        height=max(
            500,
            len(correlation.columns) * 35,
        ),
    )


# ============================================================
# NUMERICAL DISTRIBUTION
# ============================================================

def create_distribution_chart(
    df: pd.DataFrame,
    column: str,
    bins: int = 30,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Distribution unavailable"
        )

    if column not in df.columns:
        return _empty_figure(
            "Invalid numerical column"
        )

    values = pd.to_numeric(
        df[column],
        errors="coerce",
    ).dropna()

    if values.empty:
        return _empty_figure(
            "No numerical values available"
        )

    data = pd.DataFrame(
        {column: values}
    )

    fig = px.histogram(
        data,
        x=column,
        nbins=bins,
        title=f"Distribution of {column}",
    )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Frequency",
    )

    return _apply_common_layout(fig)


# ============================================================
# BOX PLOT
# ============================================================

def create_boxplot(
    df: pd.DataFrame,
    column: str,
    category_column: Optional[str] = None,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Boxplot unavailable"
        )

    if column not in df.columns:
        return _empty_figure(
            "Invalid numerical column"
        )

    temp = df.copy()

    temp[column] = pd.to_numeric(
        temp[column],
        errors="coerce",
    )

    temp = temp.dropna(
        subset=[column]
    )

    if temp.empty:
        return _empty_figure(
            "No valid numerical values"
        )

    if (
        category_column
        and category_column in temp.columns
    ):

        fig = px.box(
            temp,
            x=category_column,
            y=column,
            title=(
                f"{column} Distribution "
                f"by {category_column}"
            ),
        )

    else:

        fig = px.box(
            temp,
            y=column,
            title=f"{column} Boxplot",
        )

    return _apply_common_layout(fig)


# ============================================================
# SCATTER PLOT
# ============================================================

def create_scatter_plot(
    df: pd.DataFrame,
    x_column: str,
    y_column: str,
    category_column: Optional[str] = None,
    trendline: bool = False,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Scatter plot unavailable"
        )

    if (
        x_column not in df.columns
        or y_column not in df.columns
    ):
        return _empty_figure(
            "Invalid X or Y column"
        )

    temp = df.copy()

    temp[x_column] = pd.to_numeric(
        temp[x_column],
        errors="coerce",
    )

    temp[y_column] = pd.to_numeric(
        temp[y_column],
        errors="coerce",
    )

    temp = temp.dropna(
        subset=[
            x_column,
            y_column,
        ]
    )

    if temp.empty:
        return _empty_figure(
            "No valid numerical data"
        )

    kwargs = {
        "data_frame": temp,
        "x": x_column,
        "y": y_column,
        "title": f"{y_column} vs {x_column}",
    }

    if (
        category_column
        and category_column in temp.columns
    ):
        kwargs["color"] = category_column

    if trendline:
        kwargs["trendline"] = "ols"

    try:
        fig = px.scatter(**kwargs)
    except Exception:
        kwargs.pop("trendline", None)
        fig = px.scatter(**kwargs)

    return _apply_common_layout(fig)


# ============================================================
# OUTLIER ANALYSIS
# ============================================================

def create_outlier_chart(
    df: pd.DataFrame,
    column: str,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Outlier analysis unavailable"
        )

    if column not in df.columns:
        return _empty_figure(
            "Invalid column"
        )

    values = pd.to_numeric(
        df[column],
        errors="coerce",
    ).dropna()

    if values.empty:
        return _empty_figure(
            "No numerical values available"
        )

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask = (
        (values < lower)
        | (values > upper)
    )

    normal = values[~mask]
    outliers = values[mask]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=normal.index,
            y=normal.values,
            mode="markers",
            name="Normal values",
        )
    )

    if not outliers.empty:

        fig.add_trace(
            go.Scatter(
                x=outliers.index,
                y=outliers.values,
                mode="markers",
                name="Outliers",
                marker=dict(size=10),
            )
        )

    fig.add_hline(
        y=lower,
        line_dash="dash",
        annotation_text="Lower bound",
    )

    fig.add_hline(
        y=upper,
        line_dash="dash",
        annotation_text="Upper bound",
    )

    fig.update_layout(
        title=f"Outlier Detection: {column}",
        xaxis_title="Record",
        yaxis_title=column,
    )

    return _apply_common_layout(fig)


# ============================================================
# TIME SERIES
# ============================================================

def create_time_series_chart(
    df: pd.DataFrame,
    date_column: str,
    value_column: str,
    aggregation: str = "sum",
    frequency: str = "M",
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Time-series unavailable"
        )

    if (
        date_column not in df.columns
        or value_column not in df.columns
    ):
        return _empty_figure(
            "Invalid date or value column"
        )

    temp = df[
        [date_column, value_column]
    ].copy()

    temp[date_column] = pd.to_datetime(
        temp[date_column],
        errors="coerce",
    )

    temp[value_column] = pd.to_numeric(
        temp[value_column],
        errors="coerce",
    )

    temp = temp.dropna()

    if temp.empty:
        return _empty_figure(
            "No valid time-series data"
        )

    temp = (
        temp
        .set_index(date_column)
        .sort_index()
    )

    series = temp[value_column]

    operations = {
        "sum": series.resample(frequency).sum,
        "mean": series.resample(frequency).mean,
        "median": series.resample(frequency).median,
        "min": series.resample(frequency).min,
        "max": series.resample(frequency).max,
        "count": series.resample(frequency).count,
    }

    result = operations.get(
        aggregation,
        operations["sum"],
    )()

    result = result.dropna()

    if result.empty:
        return _empty_figure(
            "No aggregated time-series data"
        )

    data = result.reset_index()

    fig = px.line(
        data,
        x=date_column,
        y=value_column,
        markers=True,
        title=(
            f"{aggregation.title()} "
            f"{value_column} Over Time"
        ),
    )

    return _apply_common_layout(fig)


# ============================================================
# NUMERICAL SUMMARY
# ============================================================

def create_numerical_summary_chart(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Numerical summary unavailable"
        )

    numeric_columns = _numeric_columns(df)

    if columns is not None:
        numeric_columns = [
            c
            for c in columns
            if c in numeric_columns
        ]

    if not numeric_columns:
        return _empty_figure(
            "No numerical columns available"
        )

    rows = []

    for column in numeric_columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if not values.empty:
            rows.append(
                {
                    "Column": column,
                    "Mean": values.mean(),
                }
            )

    summary = pd.DataFrame(rows)

    if summary.empty:
        return _empty_figure(
            "No numerical summary available"
        )

    summary = summary.sort_values(
        "Mean",
        ascending=False,
    )

    fig = px.bar(
        summary,
        x="Mean",
        y="Column",
        orientation="h",
        text="Mean",
        title="Average Value by Numerical Column",
    )

    fig.update_traces(
        texttemplate="%{text:,.2f}",
        textposition="outside",
    )

    fig.update_layout(
        yaxis=dict(
            categoryorder="total ascending"
        )
    )

    return _apply_common_layout(
        fig,
        height=max(
            450,
            len(summary) * 35,
        ),
    )


# ============================================================
# DUPLICATES
# ============================================================

def create_duplicate_analysis_chart(
    df: pd.DataFrame,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Duplicate analysis unavailable"
        )

    total = len(df)
    duplicates = int(df.duplicated().sum())
    unique = total - duplicates

    data = pd.DataFrame(
        {
            "Type": [
                "Unique Rows",
                "Duplicate Rows",
            ],
            "Rows": [
                unique,
                duplicates,
            ],
        }
    )

    fig = px.pie(
        data,
        names="Type",
        values="Rows",
        hole=0.45,
        title="Unique vs Duplicate Rows",
    )

    fig.update_traces(
        textinfo="percent+label"
    )

    return _apply_common_layout(fig)


# ============================================================
# DATA TYPES
# ============================================================

def create_data_type_chart(
    df: pd.DataFrame,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Data-type analysis unavailable"
        )

    data = (
        df.dtypes
        .astype(str)
        .value_counts()
        .reset_index()
    )

    data.columns = [
        "Data Type",
        "Columns",
    ]

    fig = px.bar(
        data,
        x="Data Type",
        y="Columns",
        text="Columns",
        title="Column Data Types",
    )

    fig.update_traces(
        textposition="outside"
    )

    return _apply_common_layout(fig)


# ============================================================
# DATE DETECTION
# ============================================================

def detect_date_columns(
    df: pd.DataFrame,
    threshold: float = 0.7,
) -> list[str]:

    if not _validate_dataframe(df):
        return []

    detected = []

    for column in df.columns:

        series = df[column]

        if pd.api.types.is_datetime64_any_dtype(
            series
        ):
            detected.append(column)
            continue

        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            continue

        non_null = series.dropna()

        if non_null.empty:
            continue

        parsed = pd.to_datetime(
            non_null,
            errors="coerce",
        )

        if parsed.notna().mean() >= threshold:
            detected.append(column)

    return detected


# ============================================================
# BUSINESS COLUMN DETECTION
# ============================================================

def detect_numeric_business_columns(
    df: pd.DataFrame,
) -> dict[str, list[str]]:

    result = {
        "revenue": [],
        "profit": [],
        "quantity": [],
        "price": [],
        "cost": [],
    }

    if not _validate_dataframe(df):
        return result

    for column in _numeric_columns(df):

        name = column.lower().strip()

        if any(
            word in name
            for word in [
                "revenue",
                "sales",
                "sale",
                "turnover",
            ]
        ):
            result["revenue"].append(column)

        if "profit" in name:
            result["profit"].append(column)

        if any(
            word in name
            for word in [
                "quantity",
                "qty",
                "units",
            ]
        ):
            result["quantity"].append(column)

        if any(
            word in name
            for word in [
                "price",
                "unit_price",
                "selling_price",
            ]
        ):
            result["price"].append(column)

        if any(
            word in name
            for word in [
                "cost",
                "expense",
                "spending",
            ]
        ):
            result["cost"].append(column)

    return result


# ============================================================
# DEFAULT VISUALIZATIONS
# ============================================================

def generate_default_visualizations(
    df: pd.DataFrame,
    revenue_column: Optional[str] = None,
    profit_column: Optional[str] = None,
    date_column: Optional[str] = None,
    category_column: Optional[str] = None,
) -> dict[str, go.Figure]:

    charts = {}

    charts["dataset_overview"] = (
        create_dataset_overview_chart(df)
    )

    charts["missing_values"] = (
        create_missing_values_chart(df)
    )

    charts["duplicates"] = (
        create_duplicate_analysis_chart(df)
    )

    charts["data_types"] = (
        create_data_type_chart(df)
    )

    charts["correlation"] = (
        create_correlation_heatmap(df)
    )

    if revenue_column and date_column:

        charts["revenue_trend"] = (
            create_revenue_trend_chart(
                df,
                date_column,
                revenue_column,
            )
        )

    if revenue_column and profit_column:

        charts["revenue_profit"] = (
            create_revenue_profit_chart(
                df,
                revenue_column,
                profit_column,
                date_column,
            )
        )

    if category_column and revenue_column:

        charts["category_performance"] = (
            create_category_performance_chart(
                df,
                category_column,
                revenue_column,
            )
        )

        charts["category_share"] = (
            create_category_share_chart(
                df,
                category_column,
                revenue_column,
            )
        )

    return charts


# ============================================================
# APP.PY COMPATIBILITY FUNCTIONS
# ============================================================
#
# IMPORTANT:
# app.py imports plot_* names.
#
# The original module used create_* names.
# These wrappers provide the names expected by app.py.
# ============================================================

def plot_revenue_by_category(
    df: pd.DataFrame,
    category_column: str,
    revenue_column: str,
    top_n: int = 10,
) -> go.Figure:

    return create_category_performance_chart(
        df=df,
        category_column=category_column,
        value_column=revenue_column,
        top_n=top_n,
        aggregation="sum",
    )


def plot_revenue_trend(
    df: pd.DataFrame,
    date_column: str,
    revenue_column: str,
    frequency: str = "M",
) -> go.Figure:

    return create_revenue_trend_chart(
        df=df,
        date_column=date_column,
        revenue_column=revenue_column,
        frequency=frequency,
    )


def plot_profit_by_category(
    df: pd.DataFrame,
    category_column: str,
    profit_column: str,
    top_n: int = 10,
) -> go.Figure:

    return create_category_performance_chart(
        df=df,
        category_column=category_column,
        value_column=profit_column,
        top_n=top_n,
        aggregation="sum",
    )


def plot_correlation_heatmap(
    df: pd.DataFrame,
    method: str = "pearson",
) -> go.Figure:

    return create_correlation_heatmap(
        df=df,
        method=method,
    )


def plot_numeric_distributions(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Numerical distributions unavailable"
        )

    numeric_columns = _numeric_columns(df)

    if columns is not None:
        numeric_columns = [
            c
            for c in columns
            if c in numeric_columns
        ]

    if not numeric_columns:
        return _empty_figure(
            "No numerical columns available"
        )

    # If there is one numerical column, use the normal
    # distribution chart.
    if len(numeric_columns) == 1:

        return create_distribution_chart(
            df,
            numeric_columns[0],
        )

    # Multiple numerical columns.
    fig = go.Figure()

    for column in numeric_columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if values.empty:
            continue

        fig.add_trace(
            go.Histogram(
                x=values,
                name=column,
                opacity=0.65,
            )
        )

    fig.update_layout(
        title="Numerical Distributions",
        xaxis_title="Value",
        yaxis_title="Frequency",
        barmode="overlay",
    )

    return _apply_common_layout(fig)


def plot_outliers(
    df: pd.DataFrame,
    column: Optional[str] = None,
) -> go.Figure:

    if not _validate_dataframe(df):
        return _empty_figure(
            "Outlier analysis unavailable"
        )

    numeric_columns = _numeric_columns(df)

    if not numeric_columns:
        return _empty_figure(
            "No numerical columns available"
        )

    if column and column in numeric_columns:

        return create_outlier_chart(
            df,
            column,
        )

    # Automatically select the first numerical column.
    return create_outlier_chart(
        df,
        numeric_columns[0],
    )


# ============================================================
# EXPORTS
# ============================================================

__all__ = [

    # Original create_* API
    "create_dataset_overview_chart",
    "create_missing_values_chart",
    "create_revenue_trend_chart",
    "create_revenue_profit_chart",
    "create_category_performance_chart",
    "create_category_share_chart",
    "create_distribution_chart",
    "create_boxplot",
    "create_correlation_heatmap",
    "create_scatter_plot",
    "create_outlier_chart",
    "create_time_series_chart",
    "create_numerical_summary_chart",
    "create_duplicate_analysis_chart",
    "create_data_type_chart",

    # Detection
    "detect_date_columns",
    "detect_numeric_business_columns",

    # Dashboard
    "generate_default_visualizations",

    # app.py compatibility API
    "plot_revenue_by_category",
    "plot_revenue_trend",
    "plot_profit_by_category",
    "plot_correlation_heatmap",
    "plot_numeric_distributions",
    "plot_outliers",
]