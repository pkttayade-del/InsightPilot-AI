import pandas as pd

from analytics.eda import (
    analyze_numerical_columns,
    calculate_correlations,
    rank_categories,
    detect_outliers,
    analyze_time_series,
    discover_categorical_columns,
    generate_eda_report
)


def create_eda_dataset():

    return pd.DataFrame({

        "Region": [
            "West",
            "East",
            "West",
            "North",
            "East",
            "West",
            "North",
            "South"
        ],

        "Sales": [
            1000,
            2000,
            1200,
            1500,
            2200,
            1300,
            1700,
            900
        ],

        "Profit": [
            200,
            400,
            240,
            300,
            440,
            260,
            340,
            180
        ],

        "Quantity": [
            10,
            20,
            12,
            15,
            22,
            13,
            17,
            9
        ],

        "Order_Date": [
            "2025-01-10",
            "2025-01-15",
            "2025-02-10",
            "2025-02-15",
            "2025-03-10",
            "2025-03-15",
            "2025-04-10",
            "2025-04-15"
        ]
    })


def test_numerical_analysis():

    df = create_eda_dataset()

    result = analyze_numerical_columns(
        df
    )

    assert "Sales" in result

    assert "Profit" in result

    assert result["Sales"]["maximum"] == 2200

    assert result["Sales"]["minimum"] == 900


def test_correlations():

    df = create_eda_dataset()

    result = calculate_correlations(
        df,
        threshold=0.8
    )

    assert len(result) > 0

    first = result[0]

    assert "column_1" in first

    assert "column_2" in first

    assert "correlation" in first


def test_category_ranking():

    df = create_eda_dataset()

    result = rank_categories(
        df,
        "Region",
        "Sales"
    )

    assert "top" in result

    assert "bottom" in result

    assert result[
        "total_categories"
    ] == 4

    assert (
        list(result["top"].keys())[0]
        == "East"
    )


def test_outlier_detection():

    df = create_eda_dataset()

    df.loc[
        len(df)
    ] = [
        "West",
        10000,
        2000,
        100,
        "2025-05-10"
    ]

    result = detect_outliers(
        df
    )

    assert "Sales" in result

    assert (
        result["Sales"]["outlier_count"]
        >= 1
    )


def test_time_series():

    df = create_eda_dataset()

    result = analyze_time_series(
        df,
        "Order_Date",
        "Sales"
    )

    assert result != {}

    assert "trend" in result

    assert len(
        result["trend"]
    ) == 4


def test_categorical_discovery():

    df = create_eda_dataset()

    result = discover_categorical_columns(
        df
    )

    assert "Region" in result


def test_complete_eda_report():

    df = create_eda_dataset()

    result = generate_eda_report(
        df
    )

    assert "numerical_analysis" in result

    assert "correlations" in result

    assert "outliers" in result

    assert "categorical_columns" in result

    assert result["rows"] == 8

    assert result["columns"] == 5