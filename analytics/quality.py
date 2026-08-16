import pandas as pd
import numpy as np


# ============================================================
# MISSING VALUE ANALYSIS
# ============================================================

def check_missing_values(df: pd.DataFrame) -> dict:
    """
    Analyze missing values in the dataset.
    """

    total_cells = df.shape[0] * df.shape[1]

    missing_cells = int(
        df.isna().sum().sum()
    )

    if total_cells > 0:
        missing_percentage = (
            missing_cells / total_cells
        ) * 100
    else:
        missing_percentage = 0.0

    columns_with_missing = (
        df.isna()
        .sum()
        .loc[lambda x: x > 0]
    )

    return {
        "missing_cells": missing_cells,
        "missing_percentage": round(
            missing_percentage,
            2
        ),
        "columns_affected": int(
            len(columns_with_missing)
        ),
        "column_details": {
            column: int(value)
            for column, value
            in columns_with_missing.items()
        }
    }


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

def check_duplicates(df: pd.DataFrame) -> dict:
    """
    Analyze duplicate rows.
    """

    duplicate_rows = int(
        df.duplicated().sum()
    )

    total_rows = len(df)

    if total_rows > 0:
        duplicate_percentage = (
            duplicate_rows / total_rows
        ) * 100
    else:
        duplicate_percentage = 0.0

    return {
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": round(
            duplicate_percentage,
            2
        )
    }


# ============================================================
# NEGATIVE VALUE ANALYSIS
# ============================================================

def check_negative_values(
    df: pd.DataFrame
) -> dict:
    """
    Detect negative values in numerical columns.

    Negative values are not automatically errors.
    They are reported as potential issues.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    negative_details = {}

    total_negative_values = 0

    for column in numerical_columns:

        negative_count = int(
            (df[column] < 0).sum()
        )

        if negative_count > 0:

            negative_details[column] = (
                negative_count
            )

            total_negative_values += (
                negative_count
            )

    return {
        "total_negative_values":
            total_negative_values,

        "columns_affected":
            len(negative_details),

        "column_details":
            negative_details
    }


# ============================================================
# CONSTANT COLUMN ANALYSIS
# ============================================================

def check_constant_columns(
    df: pd.DataFrame
) -> dict:
    """
    Detect columns containing only one unique value.
    """

    constant_columns = []

    for column in df.columns:

        unique_count = (
            df[column]
            .nunique(dropna=False)
        )

        if unique_count <= 1:

            constant_columns.append(
                column
            )

    return {
        "constant_columns":
            constant_columns,

        "count":
            len(constant_columns)
    }


# ============================================================
# CATEGORICAL COLUMN HELPER
# ============================================================

def get_categorical_columns(
    df: pd.DataFrame
) -> pd.Index:
    """
    Return categorical/text columns.

    Explicitly includes object, string and category dtypes
    to remain compatible with newer Pandas string handling.
    """

    return df.select_dtypes(
        include=[
            "object",
            "string",
            "category"
        ]
    ).columns


# ============================================================
# HIGH CARDINALITY ANALYSIS
# ============================================================

def check_high_cardinality(
    df: pd.DataFrame,
    threshold: float = 0.90
) -> dict:
    """
    Detect categorical columns with very high cardinality.

    Example:
    950 unique customers in 1000 rows = 95%.
    """

    high_cardinality_columns = {}

    total_rows = len(df)

    if total_rows == 0:

        return {
            "columns": {},
            "count": 0
        }

    categorical_columns = get_categorical_columns(df)

    for column in categorical_columns:

        unique_count = int(
            df[column]
            .nunique(dropna=True)
        )

        unique_ratio = (
            unique_count
            / total_rows
        )

        if unique_ratio >= threshold:

            high_cardinality_columns[column] = {

                "unique_values":
                    unique_count,

                "unique_percentage":
                    round(
                        unique_ratio * 100,
                        2
                    )
            }

    return {
        "columns":
            high_cardinality_columns,

        "count":
            len(high_cardinality_columns)
    }


# ============================================================
# INVALID NUMERICAL VALUES
# ============================================================

def check_invalid_numeric_values(
    df: pd.DataFrame
) -> dict:
    """
    Detect infinite numerical values.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    invalid_details = {}

    total_invalid = 0

    for column in numerical_columns:

        infinite_count = int(
            np.isinf(
                df[column]
            ).sum()
        )

        if infinite_count > 0:

            invalid_details[column] = (
                infinite_count
            )

            total_invalid += (
                infinite_count
            )

    return {
        "total_invalid_values":
            total_invalid,

        "columns_affected":
            len(invalid_details),

        "column_details":
            invalid_details
    }


# ============================================================
# CATEGORICAL INCONSISTENCY CHECK
# ============================================================

def check_categorical_consistency(
    df: pd.DataFrame
) -> dict:
    """
    Detect potentially inconsistent categorical values.

    Example:

    Mumbai
    mumbai
    MUMBAI
    Mumbai
    """

    categorical_columns = get_categorical_columns(df)

    inconsistent_columns = {}

    for column in categorical_columns:

        values = (
            df[column]
            .dropna()
            .astype(str)
            .str.strip()
        )

        if values.empty:
            continue

        normalized = (
            values
            .str.lower()
        )

        original_unique = int(
            values.nunique()
        )

        normalized_unique = int(
            normalized.nunique()
        )

        if original_unique > normalized_unique:

            inconsistent_columns[column] = {

                "original_unique":
                    original_unique,

                "normalized_unique":
                    normalized_unique,

                "possible_duplicates":
                    original_unique
                    - normalized_unique
            }

    return {
        "columns":
            inconsistent_columns,

        "count":
            len(inconsistent_columns)
    }


# ============================================================
# QUALITY SCORE
# ============================================================

def calculate_quality_score(
    df: pd.DataFrame,
    missing_result: dict,
    duplicate_result: dict,
    negative_result: dict,
    constant_result: dict,
    invalid_result: dict,
    consistency_result: dict
) -> float:
    """
    Calculate an overall dataset quality score from 0 to 100.

    This is a heuristic score and can be improved later.
    """

    score = 100.0

    # --------------------------------------------------------
    # Missing values penalty
    # --------------------------------------------------------

    missing_percentage = (
        missing_result[
            "missing_percentage"
        ]
    )

    score -= min(
        missing_percentage * 2,
        30
    )

    # --------------------------------------------------------
    # Duplicate penalty
    # --------------------------------------------------------

    duplicate_percentage = (
        duplicate_result[
            "duplicate_percentage"
        ]
    )

    score -= min(
        duplicate_percentage * 2,
        20
    )

    # --------------------------------------------------------
    # Negative value penalty
    # --------------------------------------------------------

    total_rows = len(df)

    negative_values = (
        negative_result[
            "total_negative_values"
        ]
    )

    if total_rows > 0:

        negative_ratio = (
            negative_values
            / total_rows
        )

        score -= min(
            negative_ratio * 10,
            10
        )

    # --------------------------------------------------------
    # Constant columns penalty
    # --------------------------------------------------------

    score -= min(
        constant_result["count"] * 3,
        10
    )

    # --------------------------------------------------------
    # Invalid numeric penalty
    # --------------------------------------------------------

    score -= min(
        invalid_result[
            "total_invalid_values"
        ] * 2,
        10
    )

    # --------------------------------------------------------
    # Categorical consistency penalty
    # --------------------------------------------------------

    score -= min(
        consistency_result[
            "count"
        ] * 2,
        10
    )

    return round(
        max(
            0,
            min(100, score)
        ),
        2
    )


# ============================================================
# MAIN QUALITY ANALYSIS
# ============================================================

def analyze_data_quality(
    df: pd.DataFrame
) -> dict:
    """
    Run all data-quality checks.
    """

    missing_result = (
        check_missing_values(df)
    )

    duplicate_result = (
        check_duplicates(df)
    )

    negative_result = (
        check_negative_values(df)
    )

    constant_result = (
        check_constant_columns(df)
    )

    high_cardinality_result = (
        check_high_cardinality(df)
    )

    invalid_result = (
        check_invalid_numeric_values(df)
    )

    consistency_result = (
        check_categorical_consistency(df)
    )

    quality_score = (
        calculate_quality_score(
            df,
            missing_result,
            duplicate_result,
            negative_result,
            constant_result,
            invalid_result,
            consistency_result
        )
    )

    return {

        "quality_score":
            quality_score,

        "missing":
            missing_result,

        "duplicates":
            duplicate_result,

        "negative_values":
            negative_result,

        "constant_columns":
            constant_result,

        "high_cardinality":
            high_cardinality_result,

        "invalid_numeric":
            invalid_result,

        "categorical_consistency":
            consistency_result
    }