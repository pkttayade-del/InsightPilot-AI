"""
Smart recommendations engine for the AI Business Analytics Copilot.

This module converts existing analytics results into deterministic,
actionable business recommendations.

No external LLM or API is required.
"""

import pandas as pd


# ============================================================
# HELPERS
# ============================================================

def _safe_dict(value):
    """Return value if it is a dictionary, otherwise an empty dict."""
    return value if isinstance(value, dict) else {}


def _safe_list(value):
    """Return value if it is a list, otherwise an empty list."""
    return value if isinstance(value, list) else []


def _safe_number(value, default=None):
    """Safely convert a value to float."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _format_currency(value):
    """Format a numeric value as INR currency."""
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


# ============================================================
# FINANCIAL RECOMMENDATIONS
# ============================================================

def _financial_recommendations(kpi_report):
    """Generate recommendations from financial KPIs."""

    recommendations = []

    financial = _safe_dict(
        _safe_dict(kpi_report).get("financial_kpis")
    )

    revenue = _safe_number(
        financial.get("total_revenue")
    )

    profit = _safe_number(
        financial.get("total_profit")
    )

    margin = _safe_number(
        financial.get("profit_margin")
    )

    # --------------------------------------------------------
    # Profit margin
    # --------------------------------------------------------

    if margin is not None:

        if margin < 5:

            recommendations.append(
                "⚠️ Profit margin is very low "
                f"at {margin:.2f}%. Review pricing, discounts, "
                "operating costs, and product-level profitability."
            )

        elif margin < 10:

            recommendations.append(
                "💡 Profit margin is below 10%. "
                "Consider reducing unnecessary costs and "
                "reviewing pricing strategies."
            )

        elif margin >= 30:

            recommendations.append(
                "🚀 Profit margin is strong at "
                f"{margin:.2f}%. Consider investing in "
                "high-performing products and growth opportunities."
            )

    # --------------------------------------------------------
    # Revenue / profit relationship
    # --------------------------------------------------------

    if revenue is not None and profit is not None:

        if revenue > 0 and profit <= 0:

            recommendations.append(
                "🚨 Revenue is being generated without positive profit. "
                "Investigate pricing, discounts, costs, and loss-making products."
            )

        elif revenue > 0 and profit > 0:

            recommendations.append(
                "💰 The business is generating positive profit. "
                "Focus growth efforts on products and categories "
                "with the strongest profitability."
            )

    return recommendations


# ============================================================
# CATEGORY RECOMMENDATIONS
# ============================================================

def _category_recommendations(kpi_report):
    """Generate recommendations from category performance."""

    recommendations = []

    category_performance = _safe_dict(
        _safe_dict(kpi_report).get(
            "category_performance"
        )
    )

    for column, performance in category_performance.items():

        performance = _safe_dict(performance)

        top = _safe_dict(
            performance.get("top")
        )

        bottom = _safe_dict(
            performance.get("bottom")
        )

        top_value = top.get("value")
        top_revenue = _safe_number(
            top.get("revenue")
        )

        bottom_value = bottom.get("value")
        bottom_revenue = _safe_number(
            bottom.get("revenue")
        )

        if top_value is not None:

            recommendations.append(
                f"🏆 Focus growth efforts on "
                f"**{top_value}** in {column}, "
                f"which generates {_format_currency(top_revenue)} "
                "in revenue."
            )

        if bottom_value is not None:

            recommendations.append(
                f"🔎 Review **{bottom_value}** in {column}, "
                f"which has the lowest revenue at "
                f"{_format_currency(bottom_revenue)}. "
                "Consider improving its pricing, promotion, "
                "availability, or discontinuing it if performance remains weak."
            )

    return recommendations


# ============================================================
# TREND RECOMMENDATIONS
# ============================================================

def _trend_recommendations(kpi_report):
    """Generate recommendations from revenue trends."""

    recommendations = []

    time_trends = _safe_dict(
        _safe_dict(kpi_report).get(
            "time_trends"
        )
    )

    growth = _safe_number(
        time_trends.get(
            "overall_growth_percentage"
        )
    )

    if growth is None:
        return recommendations

    if growth < -10:

        recommendations.append(
            f"📉 Revenue has declined by "
            f"{abs(growth):.2f}%. Investigate the causes "
            "of the decline and prioritize corrective action "
            "in underperforming periods or categories."
        )

    elif growth < 0:

        recommendations.append(
            f"⚠️ Revenue is declining by "
            f"{abs(growth):.2f}%. Monitor the trend closely "
            "and investigate underperforming products or categories."
        )

    elif growth > 20:

        recommendations.append(
            f"🚀 Revenue has grown by "
            f"{growth:.2f}%. Consider increasing inventory, "
            "marketing, or capacity for high-performing areas."
        )

    elif growth > 0:

        recommendations.append(
            f"📈 Revenue is growing by "
            f"{growth:.2f}%. Continue monitoring the strongest "
            "products and categories to sustain the momentum."
        )

    else:

        recommendations.append(
            "➡️ Revenue is currently stable. "
            "Look for new products, customer segments, "
            "or markets to create additional growth."
        )

    return recommendations


# ============================================================
# DATA QUALITY RECOMMENDATIONS
# ============================================================

def _quality_recommendations(quality_report):
    """Generate recommendations from data-quality analysis."""

    recommendations = []

    quality_report = _safe_dict(
        quality_report
    )

    quality_score = _safe_number(
        quality_report.get(
            "quality_score"
        )
    )

    missing = _safe_dict(
        quality_report.get(
            "missing"
        )
    )

    duplicates = _safe_dict(
        quality_report.get(
            "duplicates"
        )
    )

    negative = _safe_dict(
        quality_report.get(
            "negative_values"
        )
    )

    invalid = _safe_dict(
        quality_report.get(
            "invalid_numeric"
        )
    )

    missing_cells = missing.get(
        "missing_cells",
        0
    )

    duplicate_rows = duplicates.get(
        "duplicate_rows",
        0
    )

    negative_values = negative.get(
        "total_negative_values",
        0
    )

    invalid_values = invalid.get(
        "total_invalid_values",
        0
    )

    # --------------------------------------------------------
    # Overall quality
    # --------------------------------------------------------

    if quality_score is not None:

        if quality_score < 50:

            recommendations.append(
                "🚨 Data quality is poor. "
                "Clean and validate the dataset before making "
                "important business decisions."
            )

        elif quality_score < 75:

            recommendations.append(
                "🧹 Data quality needs improvement. "
                "Resolve the major data-quality issues before "
                "using the dataset for critical reporting."
            )

        elif quality_score < 90:

            recommendations.append(
                "🔧 Data quality is acceptable but can be improved. "
                "Address the remaining inconsistencies and missing values."
            )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    if missing_cells:

        recommendations.append(
            f"🧹 Resolve {missing_cells} missing cell(s). "
            "Determine whether to impute, replace, or remove "
            "missing values based on their business meaning."
        )

    # --------------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------------

    if duplicate_rows:

        recommendations.append(
            f"🗑️ Review {duplicate_rows} duplicate row(s). "
            "Remove accidental duplicates to prevent inflated "
            "revenue, profit, or transaction counts."
        )

    # --------------------------------------------------------
    # Negative values
    # --------------------------------------------------------

    if negative_values:

        recommendations.append(
            f"⚠️ Investigate {negative_values} negative value(s). "
            "Confirm whether they represent valid refunds, returns, "
            "losses, or data-entry errors."
        )

    # --------------------------------------------------------
    # Invalid numeric values
    # --------------------------------------------------------

    if invalid_values:

        recommendations.append(
            f"🔢 Clean {invalid_values} invalid numeric value(s) "
            "before performing financial calculations."
        )

    return recommendations


# ============================================================
# EDA RECOMMENDATIONS
# ============================================================

def _eda_recommendations(eda_report):
    """Generate recommendations from EDA results."""

    recommendations = []

    eda_report = _safe_dict(
        eda_report
    )

    correlations = _safe_list(
        eda_report.get(
            "correlations"
        )
    )

    outliers = _safe_dict(
        eda_report.get(
            "outliers"
        )
    )

    # --------------------------------------------------------
    # Correlations
    # --------------------------------------------------------

    if correlations:

        strongest = None
        strongest_value = 0

        for item in correlations:

            item = _safe_dict(item)

            correlation = _safe_number(
                item.get("correlation")
            )

            if (
                correlation is not None
                and abs(correlation) > strongest_value
            ):

                strongest = item
                strongest_value = abs(
                    correlation
                )

        if strongest:

            column_1 = strongest.get(
                "column_1",
                "Column 1"
            )

            column_2 = strongest.get(
                "column_2",
                "Column 2"
            )

            correlation = _safe_number(
                strongest.get(
                    "correlation"
                )
            )

            recommendations.append(
                f"🔗 Investigate the relationship between "
                f"**{column_1}** and **{column_2}** "
                f"(correlation: {correlation:.2f}). "
                "This relationship may provide useful business insight."
            )

    # --------------------------------------------------------
    # Outliers
    # --------------------------------------------------------

    significant_outliers = []

    for column, details in outliers.items():

        details = _safe_dict(details)

        count = _safe_number(
            details.get(
                "outlier_count",
                0
            ),
            0
        )

        if count > 0:

            significant_outliers.append(
                (column, int(count))
            )

    if significant_outliers:

        column, count = max(
            significant_outliers,
            key=lambda item: item[1]
        )

        recommendations.append(
            f"🚨 Investigate {count} unusual value(s) "
            f"in **{column}**. Determine whether they represent "
            "legitimate business events or data errors."
        )

    return recommendations


# ============================================================
# MAIN FUNCTION
# ============================================================

def generate_recommendations(
    kpi_report=None,
    quality_report=None,
    eda_report=None
):
    """
    Generate deterministic business recommendations.

    Returns
    -------
    dict
        {
            "total_recommendations": int,
            "financial": list,
            "category": list,
            "trend": list,
            "quality": list,
            "eda": list,
            "all": list
        }
    """

    financial = _financial_recommendations(
        kpi_report
    )

    category = _category_recommendations(
        kpi_report
    )

    trend = _trend_recommendations(
        kpi_report
    )

    quality = _quality_recommendations(
        quality_report
    )

    eda = _eda_recommendations(
        eda_report
    )

    all_recommendations = (
        financial
        + category
        + trend
        + quality
        + eda
    )

    return {
        "total_recommendations": len(
            all_recommendations
        ),
        "financial": financial,
        "category": category,
        "trend": trend,
        "quality": quality,
        "eda": eda,
        "all": all_recommendations,
    }