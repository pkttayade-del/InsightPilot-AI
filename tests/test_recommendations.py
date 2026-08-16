import pandas as pd

from analytics.recommendations import (
    generate_recommendations
)


def test_recommendations_returns_dict():

    result = generate_recommendations()

    assert isinstance(result, dict)


def test_recommendation_structure():

    result = generate_recommendations()

    expected_keys = {
        "total_recommendations",
        "financial",
        "category",
        "trend",
        "quality",
        "eda",
        "all",
    }

    assert expected_keys.issubset(
        result.keys()
    )


def test_low_profit_margin_recommendation():

    kpi_report = {
        "financial_kpis": {
            "total_revenue": 100000,
            "total_profit": 4000,
            "profit_margin": 4.0,
        }
    }

    result = generate_recommendations(
        kpi_report=kpi_report
    )

    assert result["total_recommendations"] > 0
    assert any(
        "profit margin" in item.lower()
        for item in result["financial"]
    )


def test_negative_revenue_trend():

    kpi_report = {
        "time_trends": {
            "overall_growth_percentage": -15.0
        }
    }

    result = generate_recommendations(
        kpi_report=kpi_report
    )

    assert any(
        "declined" in item.lower()
        for item in result["trend"]
    )


def test_missing_data_recommendation():

    quality_report = {
        "quality_score": 60,
        "missing": {
            "missing_cells": 10
        }
    }

    result = generate_recommendations(
        quality_report=quality_report
    )

    assert any(
        "missing" in item.lower()
        for item in result["quality"]
    )


def test_duplicate_data_recommendation():

    quality_report = {
        "quality_score": 80,
        "duplicates": {
            "duplicate_rows": 5
        }
    }

    result = generate_recommendations(
        quality_report=quality_report
    )

    assert any(
        "duplicate" in item.lower()
        for item in result["quality"]
    )


def test_category_recommendation():

    kpi_report = {
        "category_performance": {
            "Product": {
                "top": {
                    "value": "Laptop",
                    "revenue": 150000
                },
                "bottom": {
                    "value": "Tablet",
                    "revenue": 30000
                }
            }
        }
    }

    result = generate_recommendations(
        kpi_report=kpi_report
    )

    assert any(
        "laptop" in item.lower()
        for item in result["category"]
    )


def test_outlier_recommendation():

    eda_report = {
        "outliers": {
            "Revenue": {
                "outlier_count": 4
            }
        }
    }

    result = generate_recommendations(
        eda_report=eda_report
    )

    assert any(
        "revenue" in item.lower()
        for item in result["eda"]
    )


def test_all_recommendations_count():

    kpi_report = {
        "financial_kpis": {
            "total_revenue": 100000,
            "total_profit": 4000,
            "profit_margin": 4.0,
        }
    }

    quality_report = {
        "quality_score": 40,
        "missing": {
            "missing_cells": 5
        }
    }

    result = generate_recommendations(
        kpi_report=kpi_report,
        quality_report=quality_report
    )

    assert (
        result["total_recommendations"]
        == len(result["all"])
    )