import pandas as pd
import numpy as np

from analytics.quality import (
    check_missing_values,
    check_duplicates,
    check_negative_values,
    check_constant_columns,
    check_invalid_numeric_values,
    check_categorical_consistency,
    analyze_data_quality
)


def create_test_dataset():

    return pd.DataFrame({

        "Order_ID": [
            1001,
            1002,
            1002,
            1004
        ],

        "Sales": [
            1000,
            -500,
            2000,
            np.inf
        ],

        "Region": [
            "West",
            "west",
            "West ",
            "East"
        ],

        "Constant": [
            "A",
            "A",
            "A",
            "A"
        ],

        "Customer": [
            "Rahul",
            None,
            "Amit",
            "Priya"
        ]
    })


def test_missing_values():

    df = create_test_dataset()

    result = check_missing_values(df)

    assert result["missing_cells"] == 1

    assert result["columns_affected"] == 1


def test_duplicates():

    df = create_test_dataset()

    result = check_duplicates(df)

    assert result["duplicate_rows"] == 0


def test_negative_values():

    df = create_test_dataset()

    result = check_negative_values(df)

    assert result[
        "total_negative_values"
    ] == 1


def test_constant_columns():

    df = create_test_dataset()

    result = check_constant_columns(df)

    assert "Constant" in result[
        "constant_columns"
    ]


def test_invalid_numeric_values():

    df = create_test_dataset()

    result = check_invalid_numeric_values(df)

    assert result[
        "total_invalid_values"
    ] == 1


def test_categorical_consistency():

    df = create_test_dataset()

    result = check_categorical_consistency(df)

    assert "Region" in result["columns"]


def test_complete_quality_analysis():

    df = create_test_dataset()

    result = analyze_data_quality(df)

    assert "quality_score" in result

    assert (
        0 <= result["quality_score"] <= 100
    )