"""
Natural-language question answering for the Business Analytics Copilot.

This module provides deterministic, dataset-aware answers using the
existing analytics engines. It does not require an external LLM/API.
"""

import re

import pandas as pd


# ============================================================
# HELPERS
# ============================================================

def _safe_dict(value):
    """Return value if it is a dictionary, otherwise an empty dict."""

    return value if isinstance(value, dict) else {}


def _find_column(df, keywords):
    """Find the first column whose name contains one of the keywords."""

    if df is None or df.empty:
        return None

    columns = list(df.columns)

    # Exact/strong matches first
    for keyword in keywords:
        for column in columns:
            if str(column).strip().lower() == keyword.lower():
                return column

    # Partial matches
    for keyword in keywords:
        for column in columns:
            if keyword.lower() in str(column).strip().lower():
                return column

    return None


def _format_number(value):
    """Format a numeric value."""

    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _format_currency(value):
    """Format a value as INR currency."""

    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _get_revenue_column(df, kpi_report):
    """Determine the revenue column."""

    financial = _safe_dict(
        _safe_dict(kpi_report).get("financial_kpis")
    )

    revenue_column = financial.get("revenue_column")

    if revenue_column in df.columns:
        return revenue_column

    return _find_column(
        df,
        [
            "revenue",
            "sales",
            "sale",
            "amount",
            "total",
            "price",
        ],
    )


def _get_profit_column(df, kpi_report):
    """Determine the profit column."""

    financial = _safe_dict(
        _safe_dict(kpi_report).get("financial_kpis")
    )

    profit_column = financial.get("profit_column")

    if profit_column in df.columns:
        return profit_column

    return _find_column(
        df,
        [
            "profit",
            "net_profit",
            "gross_profit",
        ],
    )


def _find_category_column(df, question):
    """
    Find a categorical column mentioned in the question.

    Example:
        'Which product has highest revenue?'
        -> Product
    """

    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    question_lower = question.lower()

    # Prefer an explicitly mentioned column.
    for column in categorical_columns:
        column_text = str(column).lower()

        if column_text in question_lower:
            return column

    # Common business dimensions.
    aliases = {
        "product": ["product", "item"],
        "category": ["category", "categories"],
        "region": ["region", "area", "territory"],
        "customer": ["customer", "client"],
        "segment": ["segment"],
        "city": ["city"],
        "state": ["state"],
    }

    for column in categorical_columns:

        column_lower = str(column).lower()

        for canonical, words in aliases.items():

            if canonical in column_lower:

                if any(
                    word in question_lower
                    for word in words
                ):
                    return column

    # If no column is explicitly mentioned, use a sensible
    # business dimension.
    priority = [
        "product",
        "category",
        "region",
        "customer",
        "segment",
    ]

    for keyword in priority:

        for column in categorical_columns:

            if keyword in str(column).lower():
                return column

    return None


def _top_categories(df, category_column, revenue_column, top_n=5):
    """Calculate top categories by revenue."""

    if not category_column or not revenue_column:
        return pd.DataFrame()

    if category_column not in df.columns:
        return pd.DataFrame()

    if revenue_column not in df.columns:
        return pd.DataFrame()

    working = df[
        [category_column, revenue_column]
    ].copy()

    working[revenue_column] = pd.to_numeric(
        working[revenue_column],
        errors="coerce"
    )

    working = working.dropna(
        subset=[category_column, revenue_column]
    )

    if working.empty:
        return pd.DataFrame()

    result = (
        working
        .groupby(category_column)[revenue_column]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )

    result.columns = [
        category_column,
        "Revenue",
    ]

    return result


# ============================================================
# QUESTION HANDLERS
# ============================================================

def _answer_total_revenue(df, kpi_report):
    """Answer total revenue questions."""

    financial = _safe_dict(
        _safe_dict(kpi_report).get("financial_kpis")
    )

    revenue = financial.get("total_revenue")

    if revenue is None:

        revenue_column = _get_revenue_column(
            df,
            kpi_report
        )

        if revenue_column is None:
            return None

        revenue = pd.to_numeric(
            df[revenue_column],
            errors="coerce"
        ).sum()

    return {
        "intent": "total_revenue",
        "answer": (
            f"💰 The total revenue is "
            f"**{_format_currency(revenue)}** "
            f"({revenue})."
        ),
        "data": {
            "Total Revenue": revenue
        },
    }


def _answer_total_profit(df, kpi_report):
    """Answer total profit questions."""

    financial = _safe_dict(
        _safe_dict(kpi_report).get("financial_kpis")
    )

    profit = financial.get("total_profit")

    if profit is None:

        profit_column = _get_profit_column(
            df,
            kpi_report
        )

        if profit_column is None:
            return None

        profit = pd.to_numeric(
            df[profit_column],
            errors="coerce"
        ).sum()

    return {
        "intent": "total_profit",
        "answer": (
            f"💰 The total profit is "
            f"**{_format_currency(profit)}** "
            f"({profit})."
        ),
        "data": {
            "Total Profit": profit
        },
    }


def _answer_profit_margin(df, kpi_report):
    """Answer profit margin questions."""

    financial = _safe_dict(
        _safe_dict(kpi_report).get("financial_kpis")
    )

    margin = financial.get("profit_margin")

    if margin is None:

        revenue_column = _get_revenue_column(
            df,
            kpi_report
        )

        profit_column = _get_profit_column(
            df,
            kpi_report
        )

        if not revenue_column or not profit_column:
            return None

        revenue = pd.to_numeric(
            df[revenue_column],
            errors="coerce"
        ).sum()

        profit = pd.to_numeric(
            df[profit_column],
            errors="coerce"
        ).sum()

        if revenue == 0:
            return None

        margin = (profit / revenue) * 100

    return {
        "intent": "profit_margin",
        "answer": (
            f"📊 The profit margin is "
            f"**{_format_number(margin)}%**."
        ),
        "data": {
            "Profit Margin (%)": margin
        },
    }


def _answer_top_categories(df, kpi_report, question):
    """Answer top-performing category questions."""

    category_column = _find_category_column(
        df,
        question
    )

    revenue_column = _get_revenue_column(
        df,
        kpi_report
    )

    if not category_column or not revenue_column:
        return None

    match = re.search(
        r"top\s+(\d+)",
        question.lower()
    )

    top_n = int(match.group(1)) if match else 5

    top_n = max(
        1,
        min(top_n, 20)
    )

    result = _top_categories(
        df,
        category_column,
        revenue_column,
        top_n
    )

    if result.empty:
        return None

    rows = []

    for _, row in result.iterrows():

        rows.append({
            category_column: row[category_column],
            "Revenue": row["Revenue"],
        })

    first = result.iloc[0]

    answer = (
        f"🏆 The top-performing "
        f"**{category_column}** is "
        f"**{first[category_column]}** with revenue of "
        f"**{_format_currency(first['Revenue'])}**."
    )

    return {
        "intent": "top_categories",
        "answer": answer,
        "data": rows,
    }


def _answer_highest_revenue(df, kpi_report, question):
    """Answer highest-revenue product/category questions."""

    category_column = _find_category_column(
        df,
        question
    )

    revenue_column = _get_revenue_column(
        df,
        kpi_report
    )

    if not category_column or not revenue_column:
        return None

    result = _top_categories(
        df,
        category_column,
        revenue_column,
        1
    )

    if result.empty:
        return None

    row = result.iloc[0]

    return {
        "intent": "highest_revenue",
        "answer": (
            f"🏆 **{row[category_column]}** has the highest "
            f"revenue at **{_format_currency(row['Revenue'])}**."
        ),
        "data": {
            category_column: row[category_column],
            "Revenue": row["Revenue"],
        },
    }


def _answer_data_problems(df, quality_report):
    """Summarize detected data-quality problems."""

    quality_report = _safe_dict(
        quality_report
    )

    problems = []

    missing = _safe_dict(
        quality_report.get("missing")
    )

    duplicates = _safe_dict(
        quality_report.get("duplicates")
    )

    negative = _safe_dict(
        quality_report.get("negative_values")
    )

    invalid = _safe_dict(
        quality_report.get("invalid_numeric")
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

    if missing_cells:
        problems.append(
            f"{missing_cells} missing cell(s)"
        )

    if duplicate_rows:
        problems.append(
            f"{duplicate_rows} duplicate row(s)"
        )

    if negative_values:
        problems.append(
            f"{negative_values} negative value(s)"
        )

    if invalid_values:
        problems.append(
            f"{invalid_values} invalid numeric value(s)"
        )

    if not problems:

        return {
            "intent": "data_problems",
            "answer": (
                "✅ No major data-quality problems "
                "were detected."
            ),
            "data": {},
        }

    answer = (
        "⚠️ I found the following data-quality issues: "
        + "; ".join(problems)
        + "."
    )

    return {
        "intent": "data_problems",
        "answer": answer,
        "data": {
            "Issues": problems
        },
    }


def _answer_general_summary(
    df,
    kpi_report,
    quality_report,
    eda_report
):
    """Provide a general dataset summary."""

    financial = _safe_dict(
        _safe_dict(kpi_report).get("financial_kpis")
    )

    revenue = financial.get(
        "total_revenue"
    )

    profit = financial.get(
        "total_profit"
    )

    margin = financial.get(
        "profit_margin"
    )

    quality_score = _safe_dict(
        quality_report
    ).get(
        "quality_score"
    )

    return {
        "intent": "general_summary",
        "answer": (
            f"📊 Your dataset contains "
            f"**{len(df):,} rows** and "
            f"**{len(df.columns)} columns**. "
            f"Total revenue is "
            f"**{_format_currency(revenue)}**"
            if revenue is not None
            else
            f"📊 Your dataset contains "
            f"**{len(df):,} rows** and "
            f"**{len(df.columns)} columns**."
        )
        + (
            f" Total profit is "
            f"**{_format_currency(profit)}**."
            if profit is not None
            else ""
        )
        + (
            f" Profit margin is "
            f"**{_format_number(margin)}%**."
            if margin is not None
            else ""
        )
        + (
            f" Data quality score is "
            f"**{_format_number(quality_score)}/100**."
            if quality_score is not None
            else ""
        ),
        "data": {
            "Rows": len(df),
            "Columns": len(df.columns),
            "Revenue": revenue,
            "Profit": profit,
            "Profit Margin": margin,
            "Quality Score": quality_score,
        },
    }


# ============================================================
# MAIN QUESTION ANSWERING FUNCTION
# ============================================================

def answer_question(
    question,
    df,
    kpi_report=None,
    quality_report=None,
    eda_report=None
):
    """
    Answer a natural-language business analytics question.

    Parameters
    ----------
    question : str
        User's natural-language question.

    df : pandas.DataFrame
        Uploaded dataset.

    kpi_report : dict, optional
        Output from generate_kpi_report().

    quality_report : dict, optional
        Output from analyze_data_quality().

    eda_report : dict, optional
        Output from generate_eda_report().

    Returns
    -------
    dict
        {
            "intent": str,
            "answer": str,
            "data": dict/list
        }
    """

    if df is None or df.empty:

        return {
            "intent": "error",
            "answer": (
                "❌ Please upload a non-empty dataset first."
            ),
            "data": {},
        }

    if not isinstance(question, str):
        question = str(question)

    question = question.strip()

    if not question:

        return {
            "intent": "error",
            "answer": (
                "❓ Please enter a question about "
                "your dataset."
            ),
            "data": {},
        }

    normalized = question.lower().strip()

    # --------------------------------------------------------
    # TOTAL REVENUE
    # --------------------------------------------------------

    if (
        "total revenue" in normalized
        or "revenue total" in normalized
        or normalized == "revenue"
    ):

        result = _answer_total_revenue(
            df,
            kpi_report
        )

        if result:
            return result

    # --------------------------------------------------------
    # TOTAL PROFIT
    # --------------------------------------------------------

    if (
        "total profit" in normalized
        or "profit total" in normalized
    ):

        result = _answer_total_profit(
            df,
            kpi_report
        )

        if result:
            return result

    # --------------------------------------------------------
    # PROFIT MARGIN
    # --------------------------------------------------------

    if (
        "profit margin" in normalized
        or "margin" in normalized
    ):

        result = _answer_profit_margin(
            df,
            kpi_report
        )

        if result:
            return result

    # --------------------------------------------------------
    # DATA QUALITY / PROBLEMS
    # --------------------------------------------------------

    if any(
        phrase in normalized
        for phrase in [
            "data problems",
            "data problem",
            "data quality",
            "quality problems",
            "quality issues",
            "dataset problems",
            "dataset issues",
            "what problems",
            "what issues",
        ]
    ):

        return _answer_data_problems(
            df,
            quality_report
        )

    # --------------------------------------------------------
    # TOP N
    # --------------------------------------------------------

    if (
        "top " in normalized
        and any(
            word in normalized
            for word in [
                "category",
                "categories",
                "product",
                "products",
                "region",
                "customer",
                "segment",
            ]
        )
        and any(
            word in normalized
            for word in [
                "revenue",
                "sales",
                "selling",
                "perform",
                "performance",
            ]
        )
    ):

        result = _answer_top_categories(
            df,
            kpi_report,
            normalized
        )

        if result:
            return result

    # --------------------------------------------------------
    # HIGHEST REVENUE
    # --------------------------------------------------------

    if (
        (
            "highest revenue" in normalized
            or "highest sales" in normalized
            or "most revenue" in normalized
            or "most sales" in normalized
            or "best selling" in normalized
            or "best-selling" in normalized
        )
        and any(
            word in normalized
            for word in [
                "product",
                "category",
                "region",
                "customer",
                "segment",
            ]
        )
    ):

        result = _answer_highest_revenue(
            df,
            kpi_report,
            normalized
        )

        if result:
            return result

    # --------------------------------------------------------
    # GENERAL SUMMARY
    # --------------------------------------------------------

    if any(
        phrase in normalized
        for phrase in [
            "summarize",
            "summary",
            "overview",
            "about this dataset",
            "tell me about the dataset",
            "analyze this dataset",
        ]
    ):

        return _answer_general_summary(
            df,
            kpi_report,
            quality_report,
            eda_report
        )

    # --------------------------------------------------------
    # UNKNOWN QUESTION
    # --------------------------------------------------------

    return {
        "intent": "unknown",
        "answer": (
            "🤔 I couldn't identify that question yet. "
            "Try asking about revenue, profit, profit margin, "
            "top products/categories, or data-quality problems."
        ),
        "data": {},
    }