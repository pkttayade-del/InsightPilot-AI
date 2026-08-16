import pandas as pd
import pytest
from analytics.qa import answer_question


# ============================================================
# TEST DATA
# ============================================================

@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "Product": [
            "Laptop",
            "Laptop",
            "Phone",
            "Phone",
            "Tablet",
            "Tablet",
        ],
        "Category": [
            "Electronics",
            "Electronics",
            "Mobile",
            "Mobile",
            "Tablet",
            "Tablet",
        ],
        "Revenue": [
            100000,
            50000,
            40000,
            30000,
            20000,
            10000,
        ],
        "Profit": [
            20000,
            10000,
            8000,
            6000,
            4000,
            2000,
        ],
    })


@pytest.fixture
def kpi_report():
    return {
        "financial_kpis": {
            "total_revenue": 250000,
            "total_profit": 50000,
            "profit_margin": 20.0,
            "revenue_column": "Revenue",
            "profit_column": "Profit",
        }
    }


@pytest.fixture
def quality_report():
    return {
        "quality_score": 100,
        "missing": {
            "missing_cells": 0
        },
        "duplicates": {
            "duplicate_rows": 0
        },
        "negative_values": {
            "total_negative_values": 0
        },
        "invalid_numeric": {
            "total_invalid_values": 0
        },
    }


# ============================================================
# TESTS
# ============================================================

def test_total_revenue(
    sample_dataset,
    kpi_report
):
    result = answer_question(
        "What is the total revenue?",
        sample_dataset,
        kpi_report=kpi_report
    )

    assert result["intent"] == "total_revenue"
    assert "250000" in result["answer"]


def test_total_profit(
    sample_dataset,
    kpi_report
):
    result = answer_question(
        "What is the total profit?",
        sample_dataset,
        kpi_report=kpi_report
    )

    assert result["intent"] == "total_profit"
    assert "50000" in result["answer"]


def test_profit_margin(
    sample_dataset,
    kpi_report
):
    result = answer_question(
        "What is the profit margin?",
        sample_dataset,
        kpi_report=kpi_report
    )

    assert result["intent"] == "profit_margin"
    assert "20.00" in result["answer"]


def test_highest_revenue_product(
    sample_dataset,
    kpi_report
):
    result = answer_question(
        "Which product has the highest revenue?",
        sample_dataset,
        kpi_report=kpi_report
    )

    assert result["intent"] == "highest_revenue"
    assert "Laptop" in result["answer"]


def test_top_products(
    sample_dataset,
    kpi_report
):
    result = answer_question(
        "Show me the top 2 products by revenue.",
        sample_dataset,
        kpi_report=kpi_report
    )

    assert result["intent"] == "top_categories"
    assert len(result["data"]) == 2


def test_data_problems(
    sample_dataset,
    quality_report
):
    result = answer_question(
        "What problems exist in this dataset?",
        sample_dataset,
        quality_report=quality_report
    )

    assert result["intent"] == "data_problems"
    assert "No major data-quality problems" in result["answer"]


def test_general_summary(
    sample_dataset,
    kpi_report,
    quality_report
):
    result = answer_question(
        "Give me a summary of this dataset.",
        sample_dataset,
        kpi_report=kpi_report,
        quality_report=quality_report
    )

    assert result["intent"] == "general_summary"
    assert "6 rows" in result["answer"]
    assert "4 columns" in result["answer"]


def test_empty_question(sample_dataset):
    result = answer_question(
        "",
        sample_dataset
    )

    assert result["intent"] == "error"


def test_unknown_question(sample_dataset):
    result = answer_question(
        "What is the weather today?",
        sample_dataset
    )

    assert result["intent"] == "unknown"