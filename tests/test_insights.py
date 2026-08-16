from analytics.insights import (
    generate_financial_insights,
    generate_category_insights,
    generate_trend_insights,
    generate_quality_insights,
    generate_eda_insights,
    generate_business_insights
)


def test_financial_insights():

    result = generate_financial_insights({

        "total_revenue": 5_000_000,

        "total_profit": 1_000_000,

        "profit_margin": 20,

        "average_transaction_value": 2500,

        "revenue_column": "Sales",

        "profit_column": "Profit"
    })

    assert result

    assert any(
        "revenue" in item.lower()
        for item in result
    )

    assert any(
        "profit" in item.lower()
        for item in result
    )


def test_category_insights():

    result = generate_category_insights({

        "Region": {

            "top": {
                "value": "West",
                "revenue": 4260000
            },

            "bottom": {
                "value": "South",
                "revenue": 2100000
            }
        }
    })

    assert len(result) == 2

    assert "West" in result[0]

    assert "South" in result[1]


def test_trend_insights():

    result = generate_trend_insights({

        "overall_growth_percentage": 18.4
    })

    assert len(result) == 1

    assert "18.40%" in result[0]


def test_negative_trend():

    result = generate_trend_insights({

        "overall_growth_percentage": -12.5
    })

    assert len(result) == 1

    assert "12.50%" in result[0]


def test_quality_insights():

    result = generate_quality_insights({

        "quality_score": 72,

        "missing": {
            "missing_cells": 100
        },

        "duplicates": {
            "duplicate_rows": 15
        },

        "negative_values": {
            "total_negative_values": 8
        }
    })

    assert result

    assert any(
        "missing" in item.lower()
        for item in result
    )

    assert any(
        "duplicate" in item.lower()
        for item in result
    )


def test_eda_insights():

    result = generate_eda_insights({

        "correlations": [

            {
                "column_1": "Sales",
                "column_2": "Profit",
                "correlation": 0.92
            },

            {
                "column_1": "Discount",
                "column_2": "Profit",
                "correlation": -0.45
            }
        ],

        "outliers": {

            "Sales": {
                "outlier_count": 10
            },

            "Profit": {
                "outlier_count": 5
            }
        }
    })

    assert result

    assert any(
        "correlation" in item.lower()
        for item in result
    )

    assert any(
        "outlier" in item.lower()
        for item in result
    )


def test_complete_business_insights():

    result = generate_business_insights(

        kpi_report={

            "financial_kpis": {

                "total_revenue": 5000000,

                "total_profit": 1000000,

                "profit_margin": 20,

                "average_transaction_value": 2500,

                "revenue_column": "Sales",

                "profit_column": "Profit"
            },

            "category_performance": {

                "Region": {

                    "top": {
                        "value": "West",
                        "revenue": 3000000
                    },

                    "bottom": {
                        "value": "South",
                        "revenue": 1000000
                    }
                }
            },

            "time_trends": {

                "overall_growth_percentage": 15
            }
        },

        quality_report={

            "quality_score": 90,

            "missing": {
                "missing_cells": 0
            },

            "duplicates": {
                "duplicate_rows": 0
            },

            "negative_values": {
                "total_negative_values": 0
            }
        },

        eda_report={

            "correlations": [

                {
                    "column_1": "Sales",
                    "column_2": "Profit",
                    "correlation": 0.91
                }
            ],

            "outliers": {

                "Sales": {
                    "outlier_count": 5
                }
            }
        }
    )

    assert result["total_insights"] > 0

    assert result["financial"]

    assert result["category"]

    assert result["trends"]

    assert result["quality"]

    assert result["eda"]

    assert result["all"]