import pandas as pd
import numpy as np


# ============================================================
# BASIC NUMERICAL ANALYSIS
# ============================================================

def analyze_numerical_columns(df: pd.DataFrame) -> dict:
    """
    Generate descriptive statistics for numerical columns.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    results = {}

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        results[column] = {
            "mean": float(series.mean()),
            "median": float(series.median()),
            "minimum": float(series.min()),
            "maximum": float(series.max()),
            "standard_deviation": float(series.std()),
            "count": int(series.count())
        }

    return results


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def calculate_correlations(
    df: pd.DataFrame,
    threshold: float = 0.5
) -> list:
    """
    Find strong correlations between numerical columns.

    Returns only unique column pairs.
    """

    numerical_df = df.select_dtypes(
        include=np.number
    )

    if numerical_df.shape[1] < 2:
        return []

    correlation_matrix = numerical_df.corr(
        numeric_only=True
    )

    results = []

    columns = correlation_matrix.columns

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            column_a = columns[i]
            column_b = columns[j]

            correlation = correlation_matrix.loc[
                column_a,
                column_b
            ]

            if pd.isna(correlation):
                continue

            if abs(correlation) >= threshold:

                results.append({
                    "column_1": column_a,
                    "column_2": column_b,
                    "correlation": round(
                        float(correlation),
                        4
                    ),
                    "strength": (
                        "Strong positive"
                        if correlation >= threshold
                        else "Strong negative"
                    )
                })

    results.sort(
        key=lambda x: abs(
            x["correlation"]
        ),
        reverse=True
    )

    return results


# ============================================================
# CATEGORY RANKING
# ============================================================

def rank_categories(
    df: pd.DataFrame,
    category_column: str,
    value_column: str,
    top_n: int = 10
) -> dict:
    """
    Rank categories according to a numerical metric.
    """

    if category_column not in df.columns:
        return {}

    if value_column not in df.columns:
        return {}

    values = pd.to_numeric(
        df[value_column],
        errors="coerce"
    )

    working_df = pd.DataFrame({
        "category": df[category_column],
        "value": values
    })

    working_df = working_df.dropna(
        subset=["category", "value"]
    )

    if working_df.empty:
        return {}

    grouped = (
        working_df
        .groupby("category")["value"]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    top = grouped.head(
        top_n
    )

    bottom = grouped.tail(
        top_n
    ).sort_values(
        ascending=True
    )

    return {
        "top": {
            str(index): float(value)
            for index, value
            in top.items()
        },
        "bottom": {
            str(index): float(value)
            for index, value
            in bottom.items()
        },
        "total_categories": int(
            len(grouped)
        )
    }


# ============================================================
# OUTLIER DETECTION
# ============================================================

def detect_outliers(
    df: pd.DataFrame,
    multiplier: float = 1.5
) -> dict:
    """
    Detect numerical outliers using the IQR method.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    results = {}

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = (
            q1 - multiplier * iqr
        )

        upper_bound = (
            q3 + multiplier * iqr
        )

        outlier_mask = (
            (series < lower_bound)
            | (series > upper_bound)
        )

        outlier_count = int(
            outlier_mask.sum()
        )

        results[column] = {
            "outlier_count": outlier_count,
            "outlier_percentage": round(
                (
                    outlier_count
                    / len(series)
                ) * 100,
                2
            ),
            "lower_bound": float(
                lower_bound
            ),
            "upper_bound": float(
                upper_bound
            )
        }

    return results


# ============================================================
# TIME SERIES ANALYSIS
# ============================================================

def analyze_time_series(
    df: pd.DataFrame,
    date_column: str,
    value_column: str,
    frequency: str = "ME"
) -> dict:
    """
    Analyze a numerical metric over time.
    """

    if date_column not in df.columns:
        return {}

    if value_column not in df.columns:
        return {}

    dates = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    values = pd.to_numeric(
        df[value_column],
        errors="coerce"
    )

    working_df = pd.DataFrame({
        "date": dates,
        "value": values
    })

    working_df = working_df.dropna()

    if working_df.empty:
        return {}

    working_df = working_df.sort_values(
        "date"
    )

    trend = (
        working_df
        .set_index("date")["value"]
        .resample(frequency)
        .sum()
    )

    if trend.empty:
        return {}

    result = {
        "date_column": date_column,
        "value_column": value_column,
        "trend": {
            str(index.date()): float(value)
            for index, value
            in trend.items()
        }
    }

    # --------------------------------------------------------
    # Growth
    # --------------------------------------------------------

    if len(trend) >= 2:

        first_value = trend.iloc[0]
        last_value = trend.iloc[-1]

        if first_value != 0:

            growth = (
                (
                    last_value
                    - first_value
                )
                / abs(first_value)
            ) * 100

            result[
                "growth_percentage"
            ] = round(
                float(growth),
                2
            )

    return result


# ============================================================
# CATEGORY DISCOVERY
# ============================================================

def discover_categorical_columns(
    df: pd.DataFrame,
    max_unique_values: int = 100
) -> list:
    """
    Find suitable categorical columns for EDA.
    """

    categorical_columns = df.select_dtypes(
        include=[
            "object",
            "string",
            "category"
        ]
    ).columns

    results = []

    for column in categorical_columns:

        unique_count = df[column].nunique(
            dropna=True
        )

        if (
            unique_count > 1
            and unique_count <= max_unique_values
        ):
            results.append(column)

    return results


# ============================================================
# AUTOMATED EDA ENGINE
# ============================================================

def generate_eda_report(
    df: pd.DataFrame,
    profile_df: pd.DataFrame | None = None
) -> dict:
    """
    Generate a complete automated EDA report.

    The engine is intentionally independent from Streamlit.
    """

    numerical_analysis = (
        analyze_numerical_columns(df)
    )

    correlations = calculate_correlations(
        df
    )

    outliers = detect_outliers(
        df
    )

    categorical_columns = (
        discover_categorical_columns(df)
    )

    return {
        "numerical_analysis":
            numerical_analysis,

        "correlations":
            correlations,

        "outliers":
            outliers,

        "categorical_columns":
            categorical_columns,

        "rows":
            int(len(df)),

        "columns":
            int(len(df.columns))
    }