import pandas as pd

from analytics.profiler import profile_dataset
from analytics.kpi import (
    discover_columns,
    calculate_basic_metrics,
    calculate_financial_kpis,
    generate_kpi_report
)


def create_sales_dataset():

    return pd.DataFrame({

        "Order_ID": [
            1001,
            1002,
            1003,
            1004
        ],

        "Order_Date": [
            "2025-01-10",
            "2025-01-15",
            "2025-02-10",
            "2025-02-20"
        ],

        "Region": [
            "West",
            "East",
            "West",
            "North"
        ],

        "Product": [
            "Laptop",
            "Phone",
            "Laptop",
            "Tablet"
        ],

        "Quantity": [
            2,
            3,
            1,
            4
        ],

        "Sales": [
            2000,
            1500,
            1200,
            1800
        ],

        "Profit": [
            400,
            300,
            200,
            500
        ],

        "Discount": [
            0.10,
            0.05,
            0.15,
            0.10
        ]
    })


def test_discover_columns():

    df = create_sales_dataset()

    profile = profile_dataset(df)

    discovered = discover_columns(
        df,
        profile
    )

    assert "Sales" in discovered[
        "currency"
    ]

    assert "Profit" in discovered[
        "currency"
    ]

    assert "Order_Date" in discovered[
        "date"
    ]

    assert "Region" in discovered[
        "categorical"
    ]


def test_basic_metrics():

    df = create_sales_dataset()

    result = calculate_basic_metrics(df)

    assert result["rows"] == 4

    assert result["columns"] == 8


def test_financial_kpis():

    df = create_sales_dataset()

    profile = profile_dataset(df)

    discovered = discover_columns(
        df,
        profile
    )

    result = calculate_financial_kpis(
        df,
        discovered
    )

    assert result[
        "total_revenue"
    ] == 6500

    assert result[
        "total_profit"
    ] == 1400

    assert result[
        "profit_margin"
    ] == round(
        (1400 / 6500) * 100,
        2
    )


def test_complete_kpi_report():

    df = create_sales_dataset()

    profile = profile_dataset(df)

    report = generate_kpi_report(
        df,
        profile
    )

    assert "financial_kpis" in report

    assert "category_performance" in report

    assert "time_trends" in report

    assert (
        report[
            "financial_kpis"
        ]["total_revenue"]
        == 6500
    )