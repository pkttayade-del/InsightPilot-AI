import pandas as pd
import numpy as np


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _is_date_column(series: pd.Series) -> bool:
    """
    Determine whether a column is likely to contain dates.
    """

    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    if series.empty:
        return False

    # Already numeric columns should not normally be dates
    if pd.api.types.is_numeric_dtype(series):
        return False

    non_null = series.dropna()

    if non_null.empty:
        return False

    # Explicit date-like column names
    name = str(series.name).lower()

    date_keywords = [
        "date",
        "time",
        "timestamp",
        "year",
        "month",
        "day"
    ]

    if any(keyword in name for keyword in date_keywords):

        parsed = pd.to_datetime(
            non_null,
            errors="coerce"
        )

        valid_ratio = (
            parsed.notna().mean()
        )

        return valid_ratio >= 0.80

    # General date inference
    parsed = pd.to_datetime(
        non_null,
        errors="coerce"
    )

    valid_ratio = (
        parsed.notna().mean()
    )

    return valid_ratio >= 0.90


def _is_identifier_column(
    column_name: str,
    series: pd.Series
) -> bool:
    """
    Detect identifier columns.
    """

    name = column_name.lower()

    identifier_keywords = [
        "id",
        "code",
        "number",
        "no",
        "key"
    ]

    if any(
        keyword == name
        or name.endswith("_" + keyword)
        or name.startswith(keyword + "_")
        for keyword in identifier_keywords
    ):
        return True

    # High uniqueness can indicate an identifier,
    # but avoid treating very small numeric business
    # columns as identifiers.
    if len(series) > 0:

        unique_ratio = (
            series.nunique(dropna=True)
            / len(series)
        )

        if (
            unique_ratio >= 0.98
            and len(series) >= 20
        ):
            return True

    return False


def _is_percentage_column(
    column_name: str,
    series: pd.Series
) -> bool:
    """
    Detect percentage columns.
    """

    name = column_name.lower()

    percentage_keywords = [
        "percent",
        "percentage",
        "pct",
        "rate",
        "margin",
        "discount"
    ]

    if any(
        keyword in name
        for keyword in percentage_keywords
    ):
        return True

    if pd.api.types.is_numeric_dtype(series):

        clean = series.dropna()

        if not clean.empty:

            # Values between 0 and 1 are often proportions.
            # Do not classify all such columns as percentages;
            # only use it when the column name supports it.
            return False

    return False


def _is_currency_column(
    column_name: str,
    series: pd.Series
) -> bool:
    """
    Detect monetary/currency columns.
    """

    name = column_name.lower()

    currency_keywords = [
        "sales",
        "revenue",
        "profit",
        "income",
        "amount",
        "price",
        "cost",
        "expense",
        "salary",
        "value",
        "turnover",
        "gmv",
        "aov"
    ]

    return any(
        keyword in name
        for keyword in currency_keywords
    )


# ============================================================
# SEMANTIC TYPE DETECTION
# ============================================================

def detect_semantic_type(
    column_name: str,
    series: pd.Series
) -> str:
    """
    Determine the semantic/business type of a column.
    """

    # --------------------------------------------------------
    # Date
    # --------------------------------------------------------

    if _is_date_column(series):
        return "Date"

    # --------------------------------------------------------
    # Identifier
    # --------------------------------------------------------

    if _is_identifier_column(
        column_name,
        series
    ):
        return "Identifier"

    # --------------------------------------------------------
    # Percentage
    # --------------------------------------------------------

    if _is_percentage_column(
        column_name,
        series
    ):
        return "Percentage"

    # --------------------------------------------------------
    # Currency
    # --------------------------------------------------------

    if _is_currency_column(
        column_name,
        series
    ):
        return "Currency"

    # --------------------------------------------------------
    # Numerical
    # --------------------------------------------------------

    if pd.api.types.is_numeric_dtype(series):
        return "Numerical"

    # --------------------------------------------------------
    # Categorical
    # --------------------------------------------------------

    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_categorical_dtype(series)
    ):
        return "Categorical"

    # --------------------------------------------------------
    # Default
    # --------------------------------------------------------

    return "Unknown"


# ============================================================
# DATASET PROFILER
# ============================================================

def profile_dataset(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Profile every column in a dataset.

    Returns a DataFrame containing:

    Column
    Data Type
    Semantic Type
    Missing Values
    Missing %
    Unique Values
    """
    
    profile = []

    for column in df.columns:

        series = df[column]

        semantic_type = detect_semantic_type(
            column,
            series
        )

        missing_values = int(
            series.isna().sum()
        )

        total_values = len(series)

        if total_values > 0:

            missing_percentage = (
                missing_values
                / total_values
            ) * 100

        else:

            missing_percentage = 0.0

        unique_values = int(
            series.nunique(
                dropna=True
            )
        )

        profile.append({

            "Column": column,

            "Data Type": str(
                series.dtype
            ),

            "Semantic Type":
                semantic_type,

            "Missing Values":
                missing_values,

            "Missing %":
                round(
                    missing_percentage,
                    2
                ),

            "Unique Values":
                unique_values
        })

    return pd.DataFrame(
        profile
    )