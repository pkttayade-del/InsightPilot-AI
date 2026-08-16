"""
AI Business Analytics Copilot
Phase 2B – Professional Dashboard UI + Robust Analytics Fallbacks

Built with:
- Streamlit
- Pandas
- Plotly

This version keeps the existing analytics engines and adds:
- Clean native Streamlit hero/header (no raw HTML shown)
- Robust business-column detection
- App-level KPI fallback when an engine cannot detect columns
- App-level business-insight fallback so uploaded business CSVs still produce useful insights
- Safer date/numeric conversion
- Better dashboard navigation and status
- Cleaner Executive Overview
- Export of KPI, quality, EDA and insight results
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from analytics.profiler import profile_dataset
from analytics.quality import analyze_data_quality
from analytics.kpi import generate_kpi_report
from analytics.eda import (
    generate_eda_report,
    rank_categories,
)
from analytics.insights import generate_business_insights
from analytics.qa import answer_question

from analytics.visualizations import (
    create_dataset_overview_chart,
    create_missing_values_chart,
    create_revenue_trend_chart,
    create_revenue_profit_chart,
    create_category_performance_chart,
    create_category_share_chart,
    create_distribution_chart,
    create_boxplot,
    create_correlation_heatmap,
    create_scatter_plot,
    create_outlier_chart,
    create_time_series_chart,
    create_numerical_summary_chart,
    create_duplicate_analysis_chart,
    create_data_type_chart,
    detect_date_columns,
    detect_numeric_business_columns,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Business Analytics Copilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_FILE_SIZE_MB = 100


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>
.main {
    padding-top: 1rem;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.app-title {
    font-size: 2.25rem;
    font-weight: 800;
    margin-bottom: 0.25rem;
}

.app-subtitle {
    color: #8b949e;
    font-size: 1rem;
    margin-bottom: 1.25rem;
}

.section-title {
    font-size: 1.7rem;
    font-weight: 750;
    margin-top: 0.5rem;
    margin-bottom: 0.8rem;
}

.metric-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 14px;
    padding: 1rem;
    min-height: 110px;
}

.status-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 12px;
    padding: 0.75rem 1rem;
}

.insight-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
}

.small-muted {
    color: #8b949e;
    font-size: 0.85rem;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128, 128, 128, 0.25);
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_get(dictionary: Any, key: str, default: Any = None) -> Any:
    if not isinstance(dictionary, dict):
        return default
    return dictionary.get(key, default)


def dataframe_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def format_currency(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
        if pd.isna(number):
            return "N/A"
        return f"₹{number:,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def format_number(value: Any) -> str:
    try:
        number = float(value)
        if pd.isna(number):
            return "N/A"
        return f"{number:,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def get_numeric_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()


def show_plotly_chart(fig: Any, key: Optional[str] = None) -> None:
    if fig is None:
        st.info("No visualization is available for this selection.")
        return
    st.plotly_chart(fig, use_container_width=True, key=key)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = (
        result.columns.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    return result


def load_csv(uploaded_file: Any) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    last_error = None

    for encoding in encodings:
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error

    raise ValueError(
        "Unable to decode the CSV file. "
        "Please save it as UTF-8. "
        f"Details: {last_error}"
    )


def load_excel(uploaded_file: Any) -> pd.DataFrame:
    try:
        uploaded_file.seek(0)
        return pd.read_excel(uploaded_file)
    except Exception as error:
        raise ValueError(f"Unable to read Excel file: {error}") from error


def load_dataset(uploaded_file: Any) -> pd.DataFrame:
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        return load_csv(uploaded_file)

    if name.endswith(".xlsx"):
        return load_excel(uploaded_file)

    raise ValueError("Unsupported file format. Upload a CSV or XLSX file.")


def find_column_by_keywords(
    df: pd.DataFrame,
    keywords: List[str],
    exclude: Optional[List[str]] = None,
) -> Optional[str]:
    exclude = exclude or []
    excluded = {x.lower() for x in exclude}

    scored: List[Tuple[int, str]] = []

    for column in df.columns:
        name = str(column)
        lowered = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()

        if name.lower() in excluded:
            continue

        score = 0

        for keyword in keywords:
            key = keyword.lower()
            if lowered == key:
                score += 100
            elif key in lowered:
                score += 50

        if score:
            scored.append((score, name))

    if not scored:
        return None

    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[0][1]


def infer_business_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Application-level fallback detector.

    It complements detect_numeric_business_columns() from the
    visualization layer. It is intentionally conservative.
    """
    numeric = get_numeric_columns(df)
    categorical = get_categorical_columns(df)

    revenue = find_column_by_keywords(
        df,
        [
            "revenue",
            "sales",
            "sale amount",
            "sales amount",
            "turnover",
            "net sales",
            "total sales",
            "amount",
            "income",
        ],
    )

    profit = find_column_by_keywords(
        df,
        [
            "profit",
            "gross profit",
            "net profit",
            "profit amount",
            "margin",
        ],
    )

    quantity = find_column_by_keywords(
        df,
        [
            "quantity",
            "qty",
            "units",
            "volume",
        ],
    )

    category = find_column_by_keywords(
        df,
        [
            "category",
            "product",
            "product name",
            "item",
            "segment",
            "department",
            "region",
            "city",
            "state",
            "customer",
        ],
    )

    date = find_column_by_keywords(
        df,
        [
            "date",
            "order date",
            "sales date",
            "transaction date",
            "invoice date",
            "month",
            "year",
        ],
    )

    if revenue not in numeric:
        revenue = None

    if profit not in numeric:
        profit = None

    if quantity not in numeric:
        quantity = None

    if category not in categorical:
        category = categorical[0] if categorical else None

    if date not in df.columns:
        date = None

    return {
        "revenue": revenue,
        "profit": profit,
        "quantity": quantity,
        "category": category,
        "date": date,
    }


def get_detected_business_columns(
    df: pd.DataFrame,
    kpi_report: Dict[str, Any],
) -> Dict[str, Optional[str]]:
    inferred = infer_business_columns(df)

    financial = safe_get(kpi_report, "financial_kpis", {}) or {}

    revenue_column = safe_get(financial, "revenue_column")
    profit_column = safe_get(financial, "profit_column")

    if revenue_column in df.columns:
        inferred["revenue"] = revenue_column

    if profit_column in df.columns:
        inferred["profit"] = profit_column

    try:
        detected = detect_numeric_business_columns(df) or {}
    except Exception:
        detected = {}

    for key in ["revenue", "profit"]:
        candidates = detected.get(key, [])
        if inferred[key] is None and candidates:
            if candidates[0] in df.columns:
                inferred[key] = candidates[0]

    try:
        dates = detect_date_columns(df) or []
    except Exception:
        dates = []

    if inferred["date"] is None and dates:
        inferred["date"] = dates[0]

    return inferred


def build_fallback_kpi_report(
    df: pd.DataFrame,
    existing_report: Dict[str, Any],
    business_columns: Dict[str, Optional[str]],
) -> Dict[str, Any]:
    """
    Fills only missing KPI information. Existing engine output is preserved.
    """
    report = existing_report.copy() if isinstance(existing_report, dict) else {}

    financial = (
        report.get("financial_kpis", {}).copy()
        if isinstance(report.get("financial_kpis"), dict)
        else {}
    )

    revenue_col = business_columns.get("revenue")
    profit_col = business_columns.get("profit")

    if revenue_col:
        series = pd.to_numeric(df[revenue_col], errors="coerce")
        total_revenue = float(series.sum())
        avg_revenue = float(series.mean()) if series.notna().any() else None

        if financial.get("total_revenue") is None:
            financial["total_revenue"] = total_revenue

        if financial.get("average_transaction_value") is None:
            financial["average_transaction_value"] = avg_revenue

        if financial.get("revenue_column") is None:
            financial["revenue_column"] = revenue_col

    if profit_col:
        profit_series = pd.to_numeric(df[profit_col], errors="coerce")
        total_profit = float(profit_series.sum())

        if financial.get("total_profit") is None:
            financial["total_profit"] = total_profit

        if financial.get("profit_column") is None:
            financial["profit_column"] = profit_col

    total_revenue = financial.get("total_revenue")
    total_profit = financial.get("total_profit")

    if financial.get("profit_margin") is None:
        try:
            if total_revenue not in (None, 0) and total_profit is not None:
                financial["profit_margin"] = (
                    float(total_profit) / float(total_revenue) * 100
                )
        except (TypeError, ValueError, ZeroDivisionError):
            pass

    report["financial_kpis"] = financial

    return report


def generate_fallback_business_insights(
    df: pd.DataFrame,
    business_columns: Dict[str, Optional[str]],
) -> Dict[str, List[str]]:
    """
    Produces useful deterministic insights when the existing insight
    engine returns only 'requires source dataset' placeholders.
    """
    revenue_insights: List[str] = []
    category_insights: List[str] = []
    trend_insights: List[str] = []
    correlation_insights: List[str] = []
    outlier_insights: List[str] = []

    revenue_col = business_columns.get("revenue")
    profit_col = business_columns.get("profit")
    category_col = business_columns.get("category")
    date_col = business_columns.get("date")

    numeric = get_numeric_columns(df)

    if revenue_col:
        revenue = pd.to_numeric(df[revenue_col], errors="coerce").dropna()

        if not revenue.empty:
            total = float(revenue.sum())
            average = float(revenue.mean())
            highest = float(revenue.max())
            lowest = float(revenue.min())

            revenue_insights.append(
                f"Total {revenue_col} is {format_currency(total)}, "
                f"with an average value of {format_currency(average)} per record."
            )

            revenue_insights.append(
                f"The highest {revenue_col} value is "
                f"{format_currency(highest)}, while the lowest is "
                f"{format_currency(lowest)}."
            )

    if revenue_col and profit_col:
        temp = df[[revenue_col, profit_col]].copy()
        temp[revenue_col] = pd.to_numeric(temp[revenue_col], errors="coerce")
        temp[profit_col] = pd.to_numeric(temp[profit_col], errors="coerce")
        temp = temp.dropna()

        if not temp.empty:
            total_revenue = float(temp[revenue_col].sum())
            total_profit = float(temp[profit_col].sum())

            if total_revenue != 0:
                margin = total_profit / total_revenue * 100
                revenue_insights.append(
                    f"Overall profit margin is approximately {margin:.2f}% "
                    f"based on {revenue_col} and {profit_col}."
                )

    if revenue_col and category_col:
        temp = df[[category_col, revenue_col]].copy()
        temp[revenue_col] = pd.to_numeric(temp[revenue_col], errors="coerce")
        temp = temp.dropna(subset=[category_col, revenue_col])

        if not temp.empty:
            grouped = (
                temp.groupby(category_col)[revenue_col]
                .sum()
                .sort_values(ascending=False)
            )

            if not grouped.empty:
                top_name = str(grouped.index[0])
                top_value = float(grouped.iloc[0])
                category_insights.append(
                    f"{top_name} is the top-performing {category_col}, "
                    f"generating {format_currency(top_value)} in {revenue_col}."
                )

                if len(grouped) > 1:
                    bottom_name = str(grouped.index[-1])
                    bottom_value = float(grouped.iloc[-1])
                    category_insights.append(
                        f"{bottom_name} has the lowest aggregated {revenue_col} "
                        f"at {format_currency(bottom_value)}."
                    )

    if date_col and revenue_col:
        temp = df[[date_col, revenue_col]].copy()
        temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
        temp[revenue_col] = pd.to_numeric(temp[revenue_col], errors="coerce")
        temp = temp.dropna()

        if not temp.empty and temp[date_col].nunique() >= 2:
            monthly = (
                temp.set_index(date_col)[revenue_col]
                .resample("ME")
                .sum()
                .dropna()
            )

            if len(monthly) >= 2:
                first = float(monthly.iloc[0])
                last = float(monthly.iloc[-1])

                if first != 0:
                    change = (last - first) / abs(first) * 100
                    direction = "increased" if change >= 0 else "decreased"
                    trend_insights.append(
                        f"Revenue {direction} by approximately "
                        f"{abs(change):.2f}% from the first to the latest "
                        f"available month."
                    )

    if len(numeric) >= 2:
        try:
            corr = df[numeric].corr(numeric_only=True)
            pairs: List[Tuple[float, str, str]] = []

            for i, col1 in enumerate(numeric):
                for col2 in numeric[i + 1:]:
                    value = corr.loc[col1, col2]
                    if pd.notna(value):
                        pairs.append((abs(float(value)), col1, col2))

            pairs.sort(reverse=True)

            if pairs:
                strength, col1, col2 = pairs[0]
                signed = float(corr.loc[col1, col2])
                relationship = "positive" if signed > 0 else "negative"

                correlation_insights.append(
                    f"The strongest numeric relationship is between "
                    f"{col1} and {col2}, with a {relationship} correlation "
                    f"of {signed:.2f}."
                )
        except Exception:
            pass

    for column in numeric:
        series = pd.to_numeric(df[column], errors="coerce").dropna()

        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())

        if count:
            percentage = count / len(series) * 100
            outlier_insights.append(
                f"{column} contains {count} IQR-based outlier(s), "
                f"representing approximately {percentage:.2f}% of valid values."
            )

    all_insights = (
        revenue_insights
        + category_insights
        + trend_insights
        + correlation_insights
        + outlier_insights
    )

    return {
        "revenue": revenue_insights,
        "category": category_insights,
        "trend": trend_insights,
        "correlation": correlation_insights,
        "outlier": outlier_insights,
        "all": all_insights,
    }


def clean_engine_insights(
    engine_insights: Dict[str, Any],
    fallback_insights: Dict[str, List[str]],
) -> Dict[str, Any]:
    """
    Keeps real engine insights, but replaces generic unavailable messages
    with deterministic insights when fallback data is available.
    """
    result = {
        "revenue": safe_get(engine_insights, "revenue", []) or [],
        "category": safe_get(engine_insights, "category", []) or [],
        "trend": safe_get(engine_insights, "trend", []) or [],
        "correlation": safe_get(engine_insights, "correlation", []) or [],
        "outlier": safe_get(engine_insights, "outlier", []) or [],
        "all": safe_get(engine_insights, "all", []) or [],
    }

    generic_markers = (
        "require a source dataset",
        "requires a source dataset",
        "no source dataset",
        "could not be generated",
        "not available",
    )

    def only_generic(items: List[Any]) -> bool:
        if not items:
            return True
        text = " ".join(str(x).lower() for x in items)
        return any(marker in text for marker in generic_markers)

    for key in ["revenue", "category", "trend", "correlation", "outlier"]:
        if only_generic(result[key]) and fallback_insights.get(key):
            result[key] = fallback_insights[key]

    combined: List[str] = []
    for key in ["revenue", "category", "trend", "correlation", "outlier"]:
        combined.extend(result[key])

    result["all"] = combined
    result["total_insights"] = len(combined)

    return result


def render_insight_list(
    title: str,
    items: List[str],
    message: str,
    kind: str = "info",
) -> None:
    st.subheader(title)

    if not items:
        st.info(message)
        return

    for item in items:
        if kind == "success":
            st.success(f"📊 {item}")
        elif kind == "warning":
            st.warning(f"⚠️ {item}")
        else:
            st.info(f"💡 {item}")



# ============================================================
# SMART RECOMMENDATION ENGINE - PHASE 2B
# ============================================================

def generate_smart_recommendations(
    df: pd.DataFrame,
    business_columns: Dict[str, Optional[str]],
    kpi_report: Dict[str, Any],
    quality_report: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Generate practical, deterministic business recommendations.

    The recommendation layer uses the uploaded dataset and existing
    analytics results. It does not invent external business facts.
    """
    recommendations: List[Dict[str, str]] = []

    def add(priority: str, area: str, title: str, finding: str, action: str, impact: str) -> None:
        recommendations.append({
            "Priority": priority,
            "Area": area,
            "Recommendation": title,
            "Finding": finding,
            "Action": action,
            "Expected Impact": impact,
        })

    revenue_col = business_columns.get("revenue")
    profit_col = business_columns.get("profit")
    category_col = business_columns.get("category")
    date_col = business_columns.get("date")

    quality_score = float(safe_get(quality_report, "quality_score", 0) or 0)
    missing = safe_get(quality_report, "missing", {}) or {}
    duplicates = safe_get(quality_report, "duplicates", {}) or {}
    negative = safe_get(quality_report, "negative_values", {}) or {}
    invalid = safe_get(quality_report, "invalid_numeric", {}) or {}

    missing_cells = int(safe_get(missing, "missing_cells", int(df.isna().sum().sum())) or 0)
    duplicate_count = int(safe_get(duplicates, "duplicate_rows", int(df.duplicated().sum())) or 0)
    negative_count = int(safe_get(negative, "total_negative_values", 0) or 0)
    invalid_count = int(safe_get(invalid, "total_invalid_values", 0) or 0)

    # 1. Data quality recommendation
    if quality_score < 75 or missing_cells > 0 or duplicate_count > 0 or invalid_count > 0:
        problems = []
        if missing_cells:
            problems.append(f"{missing_cells:,} missing cell(s)")
        if duplicate_count:
            problems.append(f"{duplicate_count:,} duplicate row(s)")
        if invalid_count:
            problems.append(f"{invalid_count:,} invalid numeric value(s)")
        if negative_count:
            problems.append(f"{negative_count:,} negative numeric value(s)")

        finding = ", ".join(problems) if problems else f"quality score is {quality_score:.0f}/100"
        add(
            "High" if quality_score < 60 else "Medium",
            "Data Quality",
            "Prioritize data cleaning before major decisions",
            f"The dataset has {finding}.",
            "Resolve missing, duplicate, invalid, and business-rule violations; then rerun the dashboard before using the numbers for operational decisions.",
            "Higher reporting reliability and lower risk of decisions based on incorrect records.",
        )

    # 2. Revenue/profit recommendation
    if revenue_col:
        revenue_series = pd.to_numeric(df[revenue_col], errors="coerce")
        total_revenue = float(revenue_series.sum()) if revenue_series.notna().any() else 0.0

        if profit_col:
            profit_series = pd.to_numeric(df[profit_col], errors="coerce")
            total_profit = float(profit_series.sum()) if profit_series.notna().any() else 0.0
            margin = (total_profit / total_revenue * 100) if total_revenue else None

            if margin is not None:
                if margin < 5:
                    add(
                        "High",
                        "Profitability",
                        "Review low-margin revenue drivers",
                        f"Overall profit margin is approximately {margin:.2f}%.",
                        "Break down profitability by product/category, review pricing and variable costs, and identify low-margin segments for corrective action.",
                        "Potential improvement in profit conversion without requiring proportional revenue growth.",
                    )
                elif margin < 10:
                    add(
                        "Medium",
                        "Profitability",
                        "Optimize margins in the weakest segments",
                        f"Overall profit margin is approximately {margin:.2f}%.",
                        "Compare margin and revenue across categories or products and focus improvement efforts on high-revenue, low-margin segments.",
                        "Improved profitability and better allocation of commercial effort.",
                    )
                else:
                    add(
                        "Low",
                        "Growth",
                        "Scale profitable revenue drivers",
                        f"The dataset shows an overall profit margin of approximately {margin:.2f}%.",
                        "Identify the products/categories contributing strongly to both revenue and profit and prioritize them in sales, inventory, or marketing decisions.",
                        "Potential revenue growth while protecting existing profitability.",
                    )
        else:
            add(
                "Medium",
                "Analytics",
                "Add profit or cost tracking",
                f"A revenue field ({revenue_col}) was detected, but a reliable profit field was not detected.",
                "Add profit, cost, or gross-margin data so the dashboard can distinguish revenue growth from profitable growth.",
                "Better profitability decisions and stronger management reporting.",
            )

    # 3. Category concentration recommendation
    if revenue_col and category_col:
        temp = df[[category_col, revenue_col]].copy()
        temp[revenue_col] = pd.to_numeric(temp[revenue_col], errors="coerce")
        temp = temp.dropna(subset=[category_col, revenue_col])
        grouped = temp.groupby(category_col)[revenue_col].sum().sort_values(ascending=False)

        if not grouped.empty and grouped.sum() != 0:
            top_name = str(grouped.index[0])
            top_share = float(grouped.iloc[0] / grouped.sum() * 100)

            if top_share >= 50:
                add(
                    "High",
                    "Concentration Risk",
                    "Reduce dependency on the leading category",
                    f"{top_name} contributes approximately {top_share:.1f}% of total {revenue_col}.",
                    "Protect the leading category while developing secondary categories and monitoring customer or product concentration.",
                    "Lower concentration risk and a more diversified revenue base.",
                )
            elif top_share >= 30:
                add(
                    "Medium",
                    "Category Strategy",
                    "Strengthen the next-best categories",
                    f"{top_name} is the leading category with approximately {top_share:.1f}% of total {revenue_col}.",
                    "Identify the second- and third-ranked categories and test targeted pricing, promotion, or distribution initiatives to diversify growth.",
                    "More balanced category contribution and additional growth opportunities.",
                )

    # 4. Trend recommendation
    if revenue_col and date_col:
        temp = df[[date_col, revenue_col]].copy()
        temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
        temp[revenue_col] = pd.to_numeric(temp[revenue_col], errors="coerce")
        temp = temp.dropna()

        if not temp.empty and temp[date_col].nunique() >= 2:
            monthly = temp.set_index(date_col)[revenue_col].resample("ME").sum().dropna()
            if len(monthly) >= 2:
                first = float(monthly.iloc[0])
                last = float(monthly.iloc[-1])
                if first != 0:
                    change = (last - first) / abs(first) * 100
                    if change <= -10:
                        add(
                            "High",
                            "Trend",
                            "Investigate the revenue decline",
                            f"Revenue changed by approximately {change:.1f}% from the first to the latest available month.",
                            "Review the periods with the largest declines and compare product, category, region, and transaction-level drivers before increasing spend.",
                            "Earlier detection of demand weakness and more targeted corrective action.",
                        )
                    elif change >= 20:
                        add(
                            "Medium",
                            "Growth",
                            "Investigate what is driving recent growth",
                            f"Revenue increased by approximately {change:.1f}% from the first to the latest available month.",
                            "Identify the products, categories, and periods responsible for the growth and assess whether the pattern is repeatable.",
                            "Better ability to sustain positive momentum and scale successful drivers.",
                        )

    # 5. Outlier recommendation
    numeric_columns = get_numeric_columns(df)
    high_outlier_columns: List[str] = []
    for column in numeric_columns:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(series) < 4:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        percentage = count / len(series) * 100
        if percentage >= 5:
            high_outlier_columns.append(f"{column} ({percentage:.1f}%)")

    if high_outlier_columns:
        add(
            "Medium",
            "Anomalies",
            "Review high-outlier fields",
            "Several numerical fields contain a relatively high share of IQR-based outliers: " + ", ".join(high_outlier_columns[:4]) + ".",
            "Validate whether these observations represent genuine high-value transactions, data-entry errors, unusual events, or a separate customer segment.",
            "Cleaner analysis and better understanding of exceptional business events.",
        )

    # 6. No actionable recommendations fallback
    if not recommendations:
        add(
            "Low",
            "Continuous Improvement",
            "Establish a recurring analytics review",
            "No major rule-based risks or opportunities were detected from the available fields.",
            "Refresh the dataset regularly and monitor revenue, profitability, quality, category mix, and trends for changes.",
            "Consistent visibility into emerging business opportunities and risks.",
        )

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    recommendations.sort(key=lambda item: priority_order.get(item["Priority"], 9))
    return recommendations


def recommendation_summary(recommendations: List[Dict[str, str]]) -> Dict[str, int]:
    return {
        "High": sum(1 for r in recommendations if r.get("Priority") == "High"),
        "Medium": sum(1 for r in recommendations if r.get("Priority") == "Medium"),
        "Low": sum(1 for r in recommendations if r.get("Priority") == "Low"),
    }


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="app-title">🤖 AI Business Analytics Copilot</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="app-subtitle">'
    "Transform raw business data into KPIs, interactive visualizations, "
    "data-quality checks, trends, anomalies, business insights, "
    "and AI-powered answers."
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("⚙️ Analytics Control Center")

    st.info(f"Maximum file size: {MAX_FILE_SIZE_MB} MB")

    st.markdown("---")
    st.subheader("🧭 Dashboard Navigation")

    dashboard_section = st.radio(
        "Go to section",
        [
            "📊 Executive Overview",
            "🧠 Dataset Profile",
            "🛡️ Data Quality",
            "💼 Business KPIs",
            "📈 Visual Analytics",
            "🔬 EDA",
            "🧠 Business Insights",
            "🎯 Smart Recommendations",
            "💬 Ask AI",
            "📥 Export",
        ],
        index=0,
    )

    st.markdown("---")
    st.subheader("📌 Project Status")

    status_items = [
        ("Dataset upload", True),
        ("Dataset profiling", True),
        ("Data quality", True),
        ("KPI engine", True),
        ("EDA engine", True),
        ("Plotly visualizations", True),
        ("Correlation analysis", True),
        ("Outlier detection", True),
        ("Business insights", True),
        ("Smart recommendations", True),
        ("SQL analytics", False),
        ("AI question answering", True),
    ]

    for label, completed in status_items:
        st.write(f"{'✅' if completed else '⏳'} {label}")


# ============================================================
# FILE UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">📂 Upload Your Dataset</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"],
    help="Supported formats: CSV and XLSX",
)


# ============================================================
# NO FILE STATE
# ============================================================

if uploaded_file is None:
    st.info("👆 Upload a CSV or Excel dataset above to start the analysis.")

    st.markdown("---")
    st.header("🚀 What This Copilot Can Do")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📊 Business Analytics")
        st.markdown(
            "- Revenue analysis\n"
            "- Profit analysis\n"
            "- KPI generation\n"
            "- Category performance\n"
            "- Revenue trends\n"
            "- Time-series analysis"
        )

    with col2:
        st.subheader("🛡️ Data Intelligence")
        st.markdown(
            "- Missing values\n"
            "- Duplicate detection\n"
            "- Negative values\n"
            "- Invalid numbers\n"
            "- Correlation analysis\n"
            "- Outlier detection"
        )

    with col3:
        st.subheader("🤖 AI Copilot")
        st.markdown(
            "- Ask business questions\n"
            "- Find highest revenue\n"
            "- Find top categories\n"
            "- Explain profit margin\n"
            "- Detect dataset problems\n"
            "- Get dataset summaries"
        )

    st.stop()


# ============================================================
# FILE VALIDATION
# ============================================================

file_size_mb = uploaded_file.size / (1024 * 1024)

if file_size_mb > MAX_FILE_SIZE_MB:
    st.error(
        f"❌ File is too large. Maximum allowed size is "
        f"{MAX_FILE_SIZE_MB} MB."
    )
    st.stop()


# ============================================================
# LOAD DATASET
# ============================================================

try:
    with st.spinner("Loading dataset..."):
        df = load_dataset(uploaded_file)

    if df.empty:
        st.error("❌ The uploaded dataset is empty.")
        st.stop()

    df = clean_column_names(df)

except Exception as error:
    st.error(f"❌ Dataset could not be loaded.\n\nError: {error}")
    st.stop()


st.success(f"✅ **{uploaded_file.name}** uploaded and loaded successfully.")


# ============================================================
# FILE INFORMATION
# ============================================================

file_col1, file_col2, file_col3, file_col4 = st.columns(4)

with file_col1:
    st.metric("📁 File", uploaded_file.name)

with file_col2:
    st.metric("💾 Size", f"{file_size_mb:.2f} MB")

with file_col3:
    st.metric(
        "📄 Format",
        uploaded_file.name.split(".")[-1].upper(),
    )

with file_col4:
    st.metric("🟢 Status", "Ready")


# ============================================================
# BASIC DATASET METRICS
# ============================================================

total_rows = int(df.shape[0])
total_columns = int(df.shape[1])
duplicate_rows = int(df.duplicated().sum())
missing_cells = int(df.isna().sum().sum())
numerical_columns = len(get_numeric_columns(df))
categorical_columns = len(get_categorical_columns(df))


# ============================================================
# PROFILE ENGINE
# ============================================================

with st.spinner("Analyzing dataset structure..."):
    try:
        profile_df = profile_dataset(df)
    except Exception as error:
        profile_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [str(df[col].dtype) for col in df.columns],
                "Missing Values": [int(df[col].isna().sum()) for col in df.columns],
                "Unique Values": [int(df[col].nunique(dropna=True)) for col in df.columns],
            }
        )
        st.warning(f"⚠️ Profile engine fallback used: {error}")


# ============================================================
# QUALITY ENGINE
# ============================================================

with st.spinner("Running data quality checks..."):
    try:
        quality_report = analyze_data_quality(df)
    except Exception as error:
        quality_report = {
            "quality_score": max(
                0,
                100
                - min(50, duplicate_rows / max(total_rows, 1) * 100)
                - min(50, missing_cells / max(total_rows * total_columns, 1) * 100),
            ),
            "missing": {
                "missing_cells": missing_cells,
                "column_details": {
                    col: int(df[col].isna().sum())
                    for col in df.columns
                    if df[col].isna().sum() > 0
                },
            },
            "duplicates": {
                "duplicate_rows": duplicate_rows,
            },
            "negative_values": {
                "total_negative_values": int(
                    sum(
                        (pd.to_numeric(df[col], errors="coerce") < 0).sum()
                        for col in get_numeric_columns(df)
                    )
                ),
                "column_details": {},
            },
            "invalid_numeric": {
                "total_invalid_values": 0,
                "column_details": {},
            },
        }
        st.warning(f"⚠️ Data-quality engine fallback used: {error}")


quality_score = float(safe_get(quality_report, "quality_score", 0) or 0)


# ============================================================
# KPI ENGINE + FALLBACK
# ============================================================

with st.spinner("Generating business analytics..."):
    try:
        kpi_report = generate_kpi_report(df, profile_df)
    except Exception as error:
        kpi_report = {}
        st.warning(f"⚠️ KPI engine fallback used: {error}")


business_columns = get_detected_business_columns(df, kpi_report)

kpi_report = build_fallback_kpi_report(
    df,
    kpi_report,
    business_columns,
)

financial_kpis = safe_get(kpi_report, "financial_kpis", {}) or {}

revenue = safe_get(financial_kpis, "total_revenue")
profit = safe_get(financial_kpis, "total_profit")
margin = safe_get(financial_kpis, "profit_margin")
average_value = safe_get(
    financial_kpis,
    "average_transaction_value",
)
revenue_column = safe_get(
    financial_kpis,
    "revenue_column",
) or business_columns.get("revenue")
profit_column = safe_get(
    financial_kpis,
    "profit_column",
) or business_columns.get("profit")


# ============================================================
# EDA ENGINE
# ============================================================

with st.spinner("Running automated EDA..."):
    try:
        eda_report = generate_eda_report(df, profile_df)
    except Exception as error:
        eda_report = {
            "numerical_analysis": {},
            "correlations": [],
            "outliers": {},
            "categorical_columns": get_categorical_columns(df),
        }
        st.warning(f"⚠️ EDA engine fallback used: {error}")


numerical_analysis = safe_get(eda_report, "numerical_analysis", {}) or {}
correlations = safe_get(eda_report, "correlations", []) or []
outliers = safe_get(eda_report, "outliers", {}) or {}
categorical_columns_eda = (
    safe_get(
        eda_report,
        "categorical_columns",
        get_categorical_columns(df),
    )
    or []
)

total_outliers = sum(
    int(safe_get(item, "outlier_count", 0) or 0)
    for item in outliers.values()
    if isinstance(item, dict)
)


# ============================================================
# BUSINESS INSIGHTS ENGINE + FALLBACK
# ============================================================

with st.spinner("Generating business insights..."):
    try:
        engine_business_insights = generate_business_insights(
            kpi_report,
            eda_report,
        )
    except Exception:
        engine_business_insights = {
            "revenue": [],
            "category": [],
            "trend": [],
            "correlation": [],
            "outlier": [],
            "all": [],
        }

fallback_business_insights = generate_fallback_business_insights(
    df,
    business_columns,
)

business_insights = clean_engine_insights(
    engine_business_insights,
    fallback_business_insights,
)

total_insights = int(
    safe_get(
        business_insights,
        "total_insights",
        len(safe_get(business_insights, "all", []) or []),
    )
    or 0
)

revenue_insights = safe_get(business_insights, "revenue", []) or []
category_insights = safe_get(business_insights, "category", []) or []
trend_insights = safe_get(business_insights, "trend", []) or []
correlation_insights = safe_get(business_insights, "correlation", []) or []
outlier_insights = safe_get(business_insights, "outlier", []) or []


# ============================================================
# SMART RECOMMENDATIONS
# ============================================================

with st.spinner("Generating smart business recommendations..."):
    smart_recommendations = generate_smart_recommendations(
        df,
        business_columns,
        kpi_report,
        quality_report,
    )

recommendation_counts = recommendation_summary(smart_recommendations)


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

if dashboard_section == "📊 Executive Overview":
    st.markdown("---")
    st.header("📊 Executive Overview")
    st.caption(
        "A high-level view of dataset size, quality, financial performance, "
        "and automatically detected business fields."
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.metric("Rows", f"{total_rows:,}")

    with c2:
        st.metric("Columns", f"{total_columns:,}")

    with c3:
        st.metric("Missing Cells", f"{missing_cells:,}")

    with c4:
        st.metric("Duplicates", f"{duplicate_rows:,}")

    with c5:
        st.metric("Quality Score", f"{quality_score:.0f}/100")

    st.markdown("---")

    left, right = st.columns([1.35, 1])

    with left:
        st.subheader("📋 Dataset Preview")

        preview_rows = min(10, total_rows)

        if total_rows >= 5:
            preview_rows = st.slider(
                "Rows to preview",
                min_value=5,
                max_value=min(50, total_rows),
                value=min(10, total_rows),
                step=5,
                key="overview_preview",
            )

        st.dataframe(
            df.head(preview_rows),
            use_container_width=True,
            height=400,
        )

    with right:
        st.subheader("🎯 Detected Business Fields")

        detection_rows = [
            {
                "Business Role": "Revenue",
                "Detected Column": business_columns.get("revenue") or "Not detected",
            },
            {
                "Business Role": "Profit",
                "Detected Column": business_columns.get("profit") or "Not detected",
            },
            {
                "Business Role": "Category",
                "Detected Column": business_columns.get("category") or "Not detected",
            },
            {
                "Business Role": "Date",
                "Detected Column": business_columns.get("date") or "Not detected",
            },
            {
                "Business Role": "Quantity",
                "Detected Column": business_columns.get("quantity") or "Not detected",
            },
        ]

        st.dataframe(
            pd.DataFrame(detection_rows),
            use_container_width=True,
            hide_index=True,
        )

        if quality_score >= 90:
            st.success("🟢 Excellent data quality")
        elif quality_score >= 75:
            st.info("🟡 Good data quality")
        elif quality_score >= 50:
            st.warning("🟠 Dataset needs cleaning")
        else:
            st.error("🔴 Significant data-quality issues detected")

    st.subheader("📊 Dataset Composition")
    show_plotly_chart(
        create_dataset_overview_chart(df),
        key="overview_composition",
    )

    st.subheader("💰 Financial Snapshot")

    f1, f2, f3, f4 = st.columns(4)

    with f1:
        st.metric("Total Revenue", format_currency(revenue))

    with f2:
        st.metric("Total Profit", format_currency(profit))

    with f3:
        st.metric(
            "Profit Margin",
            f"{float(margin):.2f}%"
            if margin is not None
            else "N/A",
        )

    with f4:
        st.metric("Avg. Transaction", format_currency(average_value))


    st.markdown("---")
    st.subheader("🎯 Top Business Recommendations")
    top_recommendations = smart_recommendations[:3]
    for recommendation in top_recommendations:
        priority = recommendation["Priority"]
        if priority == "High":
            st.error(f"🔴 **{recommendation['Recommendation']}** — {recommendation['Finding']}\n\n**Action:** {recommendation['Action']}")
        elif priority == "Medium":
            st.warning(f"🟠 **{recommendation['Recommendation']}** — {recommendation['Finding']}\n\n**Action:** {recommendation['Action']}")
        else:
            st.info(f"🔵 **{recommendation['Recommendation']}** — {recommendation['Finding']}\n\n**Action:** {recommendation['Action']}")


# ============================================================
# DATASET PROFILE
# ============================================================

if dashboard_section == "🧠 Dataset Profile":
    st.markdown("---")
    st.header("🧠 Intelligent Dataset Profiler")
    st.caption(
        "Automatically identifies column types, completeness, "
        "and potential business meaning."
    )

    st.dataframe(
        profile_df,
        use_container_width=True,
        height=520,
    )

    st.download_button(
        "📥 Download Dataset Profile",
        dataframe_to_csv(profile_df),
        "dataset_profile.csv",
        "text/csv",
        key="profile_download",
    )


# ============================================================
# DATA QUALITY
# ============================================================

if dashboard_section == "🛡️ Data Quality":
    st.markdown("---")
    st.header("🛡️ Data Quality Center")

    score_col1, score_col2 = st.columns([1, 2])

    with score_col1:
        st.metric(
            "Overall Quality Score",
            f"{quality_score:.0f}/100",
        )

    with score_col2:
        st.progress(
            max(0, min(100, int(quality_score))),
            text=f"Quality score: {quality_score:.0f}/100",
        )

    if quality_score >= 90:
        st.success("🟢 Excellent data quality.")
    elif quality_score >= 75:
        st.info("🟡 Good data quality with some issues.")
    elif quality_score >= 50:
        st.warning("🟠 Dataset needs cleaning.")
    else:
        st.error("🔴 Dataset has significant quality issues.")

    missing_report = safe_get(quality_report, "missing", {}) or {}
    duplicate_report = safe_get(quality_report, "duplicates", {}) or {}
    negative_report = safe_get(quality_report, "negative_values", {}) or {}
    invalid_report = safe_get(quality_report, "invalid_numeric", {}) or {}

    q1, q2, q3, q4 = st.columns(4)

    with q1:
        st.metric(
            "Missing Cells",
            safe_get(missing_report, "missing_cells", missing_cells),
        )

    with q2:
        st.metric(
            "Duplicate Rows",
            safe_get(duplicate_report, "duplicate_rows", duplicate_rows),
        )

    with q3:
        st.metric(
            "Negative Values",
            safe_get(negative_report, "total_negative_values", 0),
        )

    with q4:
        st.metric(
            "Invalid Numbers",
            safe_get(invalid_report, "total_invalid_values", 0),
        )

    st.markdown("---")

    quality_tab1, quality_tab2, quality_tab3 = st.tabs(
        ["📉 Missing Values", "🔁 Duplicates", "🔤 Data Types"]
    )

    with quality_tab1:
        show_plotly_chart(
            create_missing_values_chart(df),
            key="quality_missing",
        )

    with quality_tab2:
        show_plotly_chart(
            create_duplicate_analysis_chart(df),
            key="quality_duplicates",
        )

    with quality_tab3:
        show_plotly_chart(
            create_data_type_chart(df),
            key="quality_datatypes",
        )

    st.markdown("---")
    st.subheader("🚨 Detected Data Issues")

    missing_details = safe_get(missing_report, "column_details", {}) or {}
    negative_details = safe_get(negative_report, "column_details", {}) or {}
    invalid_details = safe_get(invalid_report, "column_details", {}) or {}

    constant_report = safe_get(quality_report, "constant_columns", {}) or {}
    constant_columns = safe_get(constant_report, "constant_columns", []) or []

    consistency_report = (
        safe_get(quality_report, "categorical_consistency", {}) or {}
    )
    consistency_columns = safe_get(consistency_report, "columns", {}) or {}

    issue_found = False

    if missing_details:
        issue_found = True
        st.error("🔴 Missing Values")
        for column, count in missing_details.items():
            st.write(f"- **{column}**: {count} missing value(s)")

    if negative_details:
        issue_found = True
        st.warning("🟠 Negative Values")
        for column, count in negative_details.items():
            st.write(f"- **{column}**: {count} negative value(s)")

    if constant_columns:
        issue_found = True
        st.warning("🟡 Constant Columns")
        for column in constant_columns:
            st.write(f"- **{column}** contains only one value")

    if invalid_details:
        issue_found = True
        st.error("🔴 Invalid Numeric Values")
        for column, count in invalid_details.items():
            st.write(f"- **{column}**: {count} invalid value(s)")

    if consistency_columns:
        issue_found = True
        st.warning("🟡 Possible Categorical Inconsistencies")
        for column, details in consistency_columns.items():
            possible_duplicates = safe_get(
                details,
                "possible_duplicates",
                0,
            )
            st.write(
                f"- **{column}**: {possible_duplicates} "
                "possible inconsistent value(s)"
            )

    if not issue_found:
        st.success("🎉 No major data-quality issues detected.")


# ============================================================
# KPI DASHBOARD
# ============================================================

if dashboard_section == "💼 Business KPIs":
    st.markdown("---")
    st.header("💼 Business Analytics Dashboard")

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric("Total Revenue", format_currency(revenue))

    with k2:
        st.metric("Total Profit", format_currency(profit))

    with k3:
        st.metric(
            "Profit Margin",
            f"{float(margin):.2f}%"
            if margin is not None
            else "N/A",
        )

    with k4:
        st.metric("Avg. Transaction", format_currency(average_value))

    st.markdown("---")

    st.subheader("🎯 Detected Business Columns")
    st.dataframe(
        pd.DataFrame(
            [
                ["Revenue", revenue_column or "Not detected"],
                ["Profit", profit_column or "Not detected"],
                ["Category", business_columns.get("category") or "Not detected"],
                ["Date", business_columns.get("date") or "Not detected"],
                ["Quantity", business_columns.get("quantity") or "Not detected"],
            ],
            columns=["Role", "Column"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("🏆 Category Performance")

    category_performance = (
        safe_get(kpi_report, "category_performance", {}) or {}
    )

    if category_performance:
        for column, performance in category_performance.items():
            st.markdown(f"### {column}")

            top = safe_get(performance, "top", {}) or {}
            bottom = safe_get(performance, "bottom", {}) or {}

            c1, c2 = st.columns(2)

            with c1:
                st.success(
                    f"🏆 Top: **{safe_get(top, 'value', 'N/A')}** — "
                    f"{format_currency(safe_get(top, 'revenue'))}"
                )

            with c2:
                st.warning(
                    f"Lowest: **{safe_get(bottom, 'value', 'N/A')}** — "
                    f"{format_currency(safe_get(bottom, 'revenue'))}"
                )
    elif business_columns.get("category") and revenue_column:
        category = business_columns["category"]

        temp = df[[category, revenue_column]].copy()
        temp[revenue_column] = pd.to_numeric(
            temp[revenue_column],
            errors="coerce",
        )
        temp = temp.dropna()

        grouped = (
            temp.groupby(category)[revenue_column]
            .sum()
            .sort_values(ascending=False)
        )

        if not grouped.empty:
            st.dataframe(
                grouped.rename("Revenue").reset_index(),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No category performance data is available.")
    else:
        st.info(
            "No suitable category and revenue columns were detected."
        )


# ============================================================
# VISUAL ANALYTICS
# ============================================================

if dashboard_section == "📈 Visual Analytics":
    st.markdown("---")
    st.header("📈 Interactive Visual Analytics")
    st.caption(
        "Explore business performance, quality, statistics, "
        "relationships, distributions, and time series."
    )

    numeric_columns = get_numeric_columns(df)
    categorical_columns_list = get_categorical_columns(df)

    detected_dates = detect_date_columns(df) or []
    detected_date = business_columns.get("date")

    if detected_date is None and detected_dates:
        detected_date = detected_dates[0]

    detected_revenue = revenue_column or business_columns.get("revenue")
    detected_profit = profit_column or business_columns.get("profit")
    detected_category = business_columns.get("category")

    v1, v2, v3, v4 = st.columns(4)

    with v1:
        st.metric("Numerical Fields", len(numeric_columns))

    with v2:
        st.metric("Categorical Fields", len(categorical_columns_list))

    with v3:
        st.metric("Date Fields", len(detected_dates))

    with v4:
        st.metric(
            "Revenue Field",
            detected_revenue or "Not detected",
        )

    st.markdown("---")

    st.subheader("📊 Executive Charts")

    executive_tab1, executive_tab2 = st.tabs(
        ["📈 Revenue Trend", "💰 Revenue vs Profit"]
    )

    with executive_tab1:
        if detected_revenue and detected_date:
            frequency = st.selectbox(
                "Revenue trend frequency",
                ["M", "Q", "Y"],
                format_func=lambda value: {
                    "M": "Monthly",
                    "Q": "Quarterly",
                    "Y": "Yearly",
                }[value],
                key="revenue_frequency",
            )

            try:
                show_plotly_chart(
                    create_revenue_trend_chart(
                        df,
                        detected_date,
                        detected_revenue,
                        frequency,
                    ),
                    key="revenue_trend_plot",
                )
            except Exception as error:
                st.error(f"Unable to create revenue trend: {error}")
        else:
            st.info(
                "A suitable revenue and date column could not be detected."
            )

    with executive_tab2:
        if detected_revenue and detected_profit:
            try:
                show_plotly_chart(
                    create_revenue_profit_chart(
                        df,
                        detected_revenue,
                        detected_profit,
                        detected_date,
                    ),
                    key="revenue_profit_plot",
                )
            except Exception as error:
                st.error(f"Unable to create revenue-profit chart: {error}")
        else:
            st.info(
                "Suitable revenue and profit columns could not be detected."
            )

    st.markdown("---")
    st.subheader("🏆 Category Analytics")

    if detected_category and detected_revenue:
        category_tab1, category_tab2 = st.tabs(
            ["🏆 Performance", "🥧 Share"]
        )

        with category_tab1:
            selected_category = st.selectbox(
                "Category column",
                categorical_columns_list,
                index=categorical_columns_list.index(detected_category)
                if detected_category in categorical_columns_list
                else 0,
                key="visual_category_performance",
            )

            category_top_n = st.slider(
                "Number of categories",
                min_value=3,
                max_value=20,
                value=min(10, max(3, len(df[selected_category].dropna().unique()))),
                key="category_top_n",
            )

            try:
                show_plotly_chart(
                    create_category_performance_chart(
                        df,
                        selected_category,
                        detected_revenue,
                        top_n=category_top_n,
                    ),
                    key="category_performance_plot",
                )
            except Exception as error:
                st.error(f"Unable to create category chart: {error}")

        with category_tab2:
            selected_share_category = st.selectbox(
                "Category column",
                categorical_columns_list,
                index=categorical_columns_list.index(detected_category)
                if detected_category in categorical_columns_list
                else 0,
                key="visual_category_share",
            )

            try:
                show_plotly_chart(
                    create_category_share_chart(
                        df,
                        selected_share_category,
                        detected_revenue,
                    ),
                    key="category_share_plot",
                )
            except Exception as error:
                st.error(f"Unable to create category share chart: {error}")
    else:
        st.info(
            "Suitable categorical and revenue columns could not be detected."
        )

    st.markdown("---")
    st.subheader("🛡️ Data Quality Visualizations")

    quality_tab1, quality_tab2, quality_tab3 = st.tabs(
        ["Missing Values", "Duplicates", "Data Types"]
    )

    with quality_tab1:
        show_plotly_chart(
            create_missing_values_chart(df),
            key="visual_missing",
        )

    with quality_tab2:
        show_plotly_chart(
            create_duplicate_analysis_chart(df),
            key="visual_duplicates",
        )

    with quality_tab3:
        show_plotly_chart(
            create_data_type_chart(df),
            key="visual_datatypes",
        )

    st.markdown("---")
    st.subheader("🔬 Statistical Visualizations")

    statistical_tab1, statistical_tab2 = st.tabs(
        ["🔗 Correlations", "📊 Numerical Summary"]
    )

    with statistical_tab1:
        if len(numeric_columns) >= 2:
            correlation_method = st.selectbox(
                "Correlation method",
                ["pearson", "spearman", "kendall"],
                key="correlation_method",
            )

            show_plotly_chart(
                create_correlation_heatmap(
                    df,
                    method=correlation_method,
                ),
                key="correlation_heatmap",
            )
        else:
            st.info("At least two numerical columns are required.")

    with statistical_tab2:
        show_plotly_chart(
            create_numerical_summary_chart(df),
            key="numerical_summary",
        )

    st.markdown("---")
    st.subheader("📐 Distribution Analysis")

    if numeric_columns:
        distribution_col1, distribution_col2 = st.columns(2)

        with distribution_col1:
            selected_distribution_column = st.selectbox(
                "Select numerical column",
                numeric_columns,
                key="distribution_column",
            )

            distribution_bins = st.slider(
                "Histogram bins",
                min_value=5,
                max_value=100,
                value=30,
                key="distribution_bins",
            )

            show_plotly_chart(
                create_distribution_chart(
                    df,
                    selected_distribution_column,
                    bins=distribution_bins,
                ),
                key="distribution_plot",
            )

        with distribution_col2:
            boxplot_category = None

            if categorical_columns_list:
                option = st.selectbox(
                    "Group boxplot by",
                    ["None"] + categorical_columns_list,
                    key="boxplot_category",
                )

                if option != "None":
                    boxplot_category = option

            show_plotly_chart(
                create_boxplot(
                    df,
                    selected_distribution_column,
                    boxplot_category,
                ),
                key="boxplot_plot",
            )
    else:
        st.info("No numerical columns are available.")

    st.markdown("---")
    st.subheader("🚨 Outlier Analysis")

    if numeric_columns:
        outlier_column = st.selectbox(
            "Select column",
            numeric_columns,
            key="outlier_column",
        )

        show_plotly_chart(
            create_outlier_chart(
                df,
                outlier_column,
            ),
            key="outlier_plot",
        )
    else:
        st.info("No numerical columns are available.")

    st.markdown("---")
    st.subheader("📅 Time-Series Analysis")

    if detected_dates and numeric_columns:
        ts_col1, ts_col2, ts_col3 = st.columns(3)

        with ts_col1:
            ts_date_column = st.selectbox(
                "Date column",
                detected_dates,
                key="visual_ts_date",
            )

        with ts_col2:
            ts_value_column = st.selectbox(
                "Value column",
                numeric_columns,
                key="visual_ts_value",
            )

        with ts_col3:
            ts_frequency = st.selectbox(
                "Frequency",
                ["D", "W", "M", "Q", "Y"],
                format_func=lambda value: {
                    "D": "Daily",
                    "W": "Weekly",
                    "M": "Monthly",
                    "Q": "Quarterly",
                    "Y": "Yearly",
                }[value],
                key="visual_ts_frequency",
            )

        ts_aggregation = st.selectbox(
            "Aggregation",
            ["sum", "mean", "median", "min", "max", "count"],
            key="visual_ts_aggregation",
        )

        show_plotly_chart(
            create_time_series_chart(
                df,
                ts_date_column,
                ts_value_column,
                aggregation=ts_aggregation,
                frequency=ts_frequency,
            ),
            key="time_series_plot",
        )
    else:
        st.info(
            "Suitable date and numerical columns were not detected."
        )

    st.markdown("---")
    st.subheader("🔵 Relationship Explorer")

    if len(numeric_columns) >= 2:
        scatter_col1, scatter_col2 = st.columns(2)

        with scatter_col1:
            scatter_x = st.selectbox(
                "X-axis",
                numeric_columns,
                key="scatter_x",
            )

        with scatter_col2:
            scatter_y_options = [
                column for column in numeric_columns if column != scatter_x
            ]

            scatter_y = st.selectbox(
                "Y-axis",
                scatter_y_options or numeric_columns,
                key="scatter_y",
            )

        scatter_category = None

        if categorical_columns_list:
            scatter_category_option = st.selectbox(
                "Color by category",
                ["None"] + categorical_columns_list,
                key="scatter_category",
            )

            if scatter_category_option != "None":
                scatter_category = scatter_category_option

        scatter_trendline = st.checkbox(
            "Show trendline",
            value=False,
            key="scatter_trendline",
        )

        try:
            show_plotly_chart(
                create_scatter_plot(
                    df,
                    scatter_x,
                    scatter_y,
                    category_column=scatter_category,
                    trendline=scatter_trendline,
                ),
                key="scatter_plot",
            )
        except Exception as error:
            st.error(f"Unable to create scatter plot: {error}")
    else:
        st.info(
            "At least two numerical columns are required."
        )

    st.markdown("---")
    st.subheader("🛠️ Custom Visualization Builder")

    builder_col1, builder_col2 = st.columns(2)

    with builder_col1:
        custom_x = st.selectbox(
            "Custom X-axis",
            df.columns.tolist(),
            key="custom_x",
        )

    with builder_col2:
        custom_y_options = [
            column for column in df.columns if column != custom_x
        ]

        custom_y = st.selectbox(
            "Custom Y-axis",
            custom_y_options or df.columns.tolist(),
            key="custom_y",
        )

    custom_chart_type = st.selectbox(
        "Chart type",
        ["Scatter", "Bar", "Line", "Histogram"],
        key="custom_chart_type",
    )

    if st.button(
        "📊 Generate Custom Chart",
        type="primary",
        key="generate_custom_chart",
    ):
        try:
            if custom_chart_type == "Scatter":
                fig = create_scatter_plot(
                    df,
                    custom_x,
                    custom_y,
                )

            elif custom_chart_type == "Bar":
                import plotly.express as px

                custom_temp = df[[custom_x, custom_y]].copy()
                custom_temp[custom_y] = pd.to_numeric(
                    custom_temp[custom_y],
                    errors="coerce",
                )
                custom_temp = custom_temp.dropna()

                grouped = (
                    custom_temp.groupby(custom_x)[custom_y]
                    .sum()
                    .sort_values(ascending=False)
                    .head(20)
                    .reset_index()
                )

                fig = px.bar(
                    grouped,
                    x=custom_x,
                    y=custom_y,
                    title=f"{custom_y} by {custom_x}",
                )

            elif custom_chart_type == "Line":
                import plotly.express as px

                custom_temp = df[[custom_x, custom_y]].copy()
                custom_temp[custom_y] = pd.to_numeric(
                    custom_temp[custom_y],
                    errors="coerce",
                )
                custom_temp = custom_temp.dropna()

                fig = px.line(
                    custom_temp,
                    x=custom_x,
                    y=custom_y,
                    title=f"{custom_y} vs {custom_x}",
                )

            else:
                numeric_custom_y = pd.to_numeric(
                    df[custom_y],
                    errors="coerce",
                )

                if numeric_custom_y.notna().sum() == 0:
                    raise ValueError(
                        f"'{custom_y}' is not numerical and cannot be "
                        "used for a histogram."
                    )

                fig = create_distribution_chart(
                    df,
                    custom_y,
                )

            show_plotly_chart(
                fig,
                key="custom_chart_output",
            )

        except Exception as error:
            st.error(f"Unable to create custom chart: {error}")


# ============================================================
# EDA
# ============================================================

if dashboard_section == "🔬 EDA":
    st.markdown("---")
    st.header("🔬 Automated Exploratory Data Analysis")

    eda1, eda2, eda3, eda4 = st.columns(4)

    with eda1:
        st.metric("Numerical Fields", len(numerical_analysis))

    with eda2:
        st.metric("Strong Correlations", len(correlations))

    with eda3:
        st.metric("Detected Outliers", total_outliers)

    with eda4:
        st.metric("Categorical Fields", len(categorical_columns_eda))

    st.markdown("---")
    st.subheader("🔗 Correlation Analysis")

    if correlations:
        correlation_rows = []

        for item in correlations:
            correlation_rows.append(
                {
                    "Column 1": safe_get(item, "column_1"),
                    "Column 2": safe_get(item, "column_2"),
                    "Correlation": safe_get(item, "correlation"),
                    "Relationship": safe_get(item, "strength"),
                }
            )

        st.dataframe(
            pd.DataFrame(correlation_rows),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No strong correlations detected.")

    st.subheader("🚨 Outlier Detection")

    if outliers:
        outlier_rows = []

        for column, details in outliers.items():
            outlier_rows.append(
                {
                    "Column": column,
                    "Outliers": safe_get(details, "outlier_count", 0),
                    "Outlier %": safe_get(details, "outlier_percentage"),
                    "Lower Bound": safe_get(details, "lower_bound"),
                    "Upper Bound": safe_get(details, "upper_bound"),
                }
            )

        st.dataframe(
            pd.DataFrame(outlier_rows),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No numerical columns suitable for outlier analysis.")

    st.subheader("📐 Numerical Analysis")

    if numerical_analysis:
        numerical_rows = []

        for column, values in numerical_analysis.items():
            numerical_rows.append(
                {
                    "Column": column,
                    "Mean": safe_get(values, "mean"),
                    "Median": safe_get(values, "median"),
                    "Minimum": safe_get(values, "minimum"),
                    "Maximum": safe_get(values, "maximum"),
                    "Std Dev": safe_get(values, "standard_deviation"),
                    "Count": safe_get(values, "count"),
                }
            )

        st.dataframe(
            pd.DataFrame(numerical_rows).round(2),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No numerical columns detected.")

    st.markdown("---")
    st.subheader("🏆 Category Ranking")

    category_for_eda = business_columns.get("category")
    revenue_for_eda = revenue_column or business_columns.get("revenue")

    if category_for_eda and revenue_for_eda:
        selected_eda_category = st.selectbox(
            "Select category",
            categorical_columns_eda,
            index=(
                categorical_columns_eda.index(category_for_eda)
                if category_for_eda in categorical_columns_eda
                else 0
            ),
            key="eda_category",
        )

        try:
            category_result = rank_categories(
                df,
                selected_eda_category,
                revenue_for_eda,
                top_n=10,
            )
        except Exception:
            temp = df[[selected_eda_category, revenue_for_eda]].copy()
            temp[revenue_for_eda] = pd.to_numeric(
                temp[revenue_for_eda],
                errors="coerce",
            )
            temp = temp.dropna()

            grouped = (
                temp.groupby(selected_eda_category)[revenue_for_eda]
                .sum()
                .sort_values(ascending=False)
            )

            category_result = {
                "top": grouped.head(10).to_dict(),
                "bottom": grouped.tail(10).sort_values().to_dict(),
            }

        if category_result:
            top_col, bottom_col = st.columns(2)

            with top_col:
                st.markdown("### 🥇 Top Performers")
                top_df = pd.DataFrame(
                    list(category_result.get("top", {}).items()),
                    columns=[selected_eda_category, "Revenue"],
                )
                st.dataframe(
                    top_df,
                    use_container_width=True,
                    hide_index=True,
                )

            with bottom_col:
                st.markdown("### ⚠️ Lowest Performers")
                bottom_df = pd.DataFrame(
                    list(category_result.get("bottom", {}).items()),
                    columns=[selected_eda_category, "Revenue"],
                )
                st.dataframe(
                    bottom_df,
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.info("Unable to generate category ranking.")
    else:
        st.info(
            "No suitable categorical and revenue columns were detected."
        )


# ============================================================
# BUSINESS INSIGHTS
# ============================================================

if dashboard_section == "🧠 Business Insights":
    st.markdown("---")
    st.header("🧠 Automated Business Insights")
    st.caption(
        "The dashboard combines your existing insight engine with "
        "a deterministic fallback so useful insights are still shown "
        "when a business column is not recognized by the engine."
    )

    i1, i2, i3, i4, i5 = st.columns(5)

    with i1:
        st.metric("Total Insights", total_insights)

    with i2:
        st.metric("💰 Financial", len(revenue_insights))

    with i3:
        st.metric("🏆 Category", len(category_insights))

    with i4:
        st.metric("📈 Trend", len(trend_insights))

    with i5:
        st.metric("🚨 Risk", len(outlier_insights))

    st.markdown("---")

    render_insight_list(
        "💰 Financial Insights",
        revenue_insights,
        "No financial insights could be generated.",
        "info",
    )

    render_insight_list(
        "🏆 Category Insights",
        category_insights,
        "No category insights could be generated.",
        "success",
    )

    render_insight_list(
        "📈 Trend Insights",
        trend_insights,
        "No time-based trend insights could be generated.",
        "success",
    )

    render_insight_list(
        "🔗 Relationship Insights",
        correlation_insights,
        "No strong numerical relationships were detected.",
        "info",
    )

    render_insight_list(
        "🚨 Risk & Anomaly Insights",
        outlier_insights,
        "No significant outlier-related risks were detected.",
        "warning",
    )

    st.markdown("---")

    st.subheader("🎯 Detected Business Fields")

    st.dataframe(
        pd.DataFrame(
            [
                ["Revenue", business_columns.get("revenue") or "Not detected"],
                ["Profit", business_columns.get("profit") or "Not detected"],
                ["Category", business_columns.get("category") or "Not detected"],
                ["Date", business_columns.get("date") or "Not detected"],
                ["Quantity", business_columns.get("quantity") or "Not detected"],
            ],
            columns=["Business Role", "Detected Column"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("🔍 View Complete Insight Report"):
        all_insights = safe_get(business_insights, "all", []) or []

        if all_insights:
            for index, insight in enumerate(all_insights, start=1):
                st.write(f"**{index}.** {insight}")
        else:
            st.info("No insights are available for this dataset.")


# ============================================================
# SMART RECOMMENDATIONS SECTION
# ============================================================

if dashboard_section == "🎯 Smart Recommendations":
    st.markdown("---")
    st.header("🎯 Smart Business Recommendations")
    st.caption(
        "Recommendations are generated from the uploaded dataset, KPIs, "
        "data quality, category concentration, trends, and anomalies."
    )

    r1, r2, r3 = st.columns(3)
    with r1:
        st.metric("🔴 High Priority", recommendation_counts["High"])
    with r2:
        st.metric("🟠 Medium Priority", recommendation_counts["Medium"])
    with r3:
        st.metric("🔵 Low Priority", recommendation_counts["Low"])

    st.markdown("---")

    for index, recommendation in enumerate(smart_recommendations, start=1):
        priority = recommendation["Priority"]
        title = recommendation["Recommendation"]
        area = recommendation["Area"]
        finding = recommendation["Finding"]
        action = recommendation["Action"]
        impact = recommendation["Expected Impact"]

        if priority == "High":
            st.error(f"🔴 **#{index} {title}** · {area} · High Priority")
        elif priority == "Medium":
            st.warning(f"🟠 **#{index} {title}** · {area} · Medium Priority")
        else:
            st.info(f"🔵 **#{index} {title}** · {area} · Low Priority")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Finding**")
            st.write(finding)
        with c2:
            st.markdown("**Recommended Action**")
            st.write(action)
        with c3:
            st.markdown("**Expected Impact**")
            st.write(impact)

        if index < len(smart_recommendations):
            st.markdown("---")

    recommendations_df = pd.DataFrame(smart_recommendations)

    st.markdown("---")
    st.subheader("📋 Recommendation Action Plan")
    st.dataframe(
        recommendations_df,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "📥 Download Recommendation Action Plan",
        dataframe_to_csv(recommendations_df),
        "smart_business_recommendations.csv",
        "text/csv",
        key="download_recommendations",
    )


# ============================================================
# ASK AI
# ============================================================

if dashboard_section == "💬 Ask AI":
    st.markdown("---")
    st.header("💬 Ask AI")
    st.caption(
        "Ask natural-language questions about the uploaded dataset."
    )

    st.info(
        "Try questions such as: "
        "'What is the total revenue?', "
        "'Which product has the highest revenue?', "
        "'What problems exist in this dataset?', "
        "or 'Give me a summary of this dataset.'"
    )

    suggested_questions = [
        "What is the total revenue?",
        "What is the total profit?",
        "What is the profit margin?",
        "Which product has the highest revenue?",
        "Show me the top 5 categories by revenue.",
        "What problems exist in this dataset?",
        "Give me a summary of this dataset.",
    ]

    st.subheader("💡 Suggested Questions")

    suggestion_columns = st.columns(4)

    for index, suggestion in enumerate(suggested_questions):
        with suggestion_columns[index % 4]:
            if st.button(
                suggestion,
                key=f"question_{index}",
                use_container_width=True,
            ):
                st.session_state["ask_ai_question"] = suggestion

    default_question = st.session_state.get(
        "ask_ai_question",
        "",
    )

    question = st.text_input(
        "Ask a question about your data",
        value=default_question,
        placeholder="Example: Which product has the highest revenue?",
        key="ai_question_input",
    )

    ask_button = st.button(
        "🤖 Ask AI",
        type="primary",
        use_container_width=True,
        key="ask_ai_button",
    )

    if ask_button and question.strip():
        with st.spinner("Analyzing your question..."):
            try:
                qa_result = answer_question(
                    question,
                    df,
                    kpi_report=kpi_report,
                    quality_report=quality_report,
                    eda_report=eda_report,
                )
            except Exception as error:
                qa_result = {
                    "intent": "error",
                    "answer": (
                        "❌ I couldn't process that question. "
                        f"Error: {error}"
                    ),
                    "data": {},
                }

        st.markdown("---")
        st.subheader("🤖 AI Answer")

        intent = safe_get(qa_result, "intent", "unknown")
        answer = safe_get(
            qa_result,
            "answer",
            "No answer generated.",
        )
        answer_data = safe_get(
            qa_result,
            "data",
            {},
        )

        if intent == "error":
            st.error(answer)
        elif intent == "unknown":
            st.warning(answer)
        else:
            st.success(answer)

        st.caption(f"Detected intent: `{intent}`")

        if answer_data:
            st.subheader("📊 Supporting Data")

            if isinstance(answer_data, list):
                answer_df = pd.DataFrame(answer_data)
            elif isinstance(answer_data, dict):
                answer_df = pd.DataFrame([answer_data])
            else:
                answer_df = None

            if answer_df is not None and not answer_df.empty:
                st.dataframe(
                    answer_df,
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    "📥 Download Answer Data",
                    dataframe_to_csv(answer_df),
                    "ai_answer_data.csv",
                    "text/csv",
                    key="download_ai_answer",
                )


# ============================================================
# EXPORT
# ============================================================

if dashboard_section == "📥 Export":
    st.markdown("---")
    st.header("📥 Export Analytics")

    st.subheader("📋 Dataset Profile")

    st.download_button(
        "📥 Download Profile CSV",
        dataframe_to_csv(profile_df),
        "dataset_profile.csv",
        "text/csv",
        key="export_profile",
    )

    st.markdown("---")
    st.subheader("💼 KPI Report")

    kpi_export = pd.DataFrame(
        [
            {
                "Total Revenue": revenue,
                "Total Profit": profit,
                "Profit Margin %": margin,
                "Average Transaction Value": average_value,
                "Revenue Column": revenue_column,
                "Profit Column": profit_column,
            }
        ]
    )

    st.dataframe(
        kpi_export,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "📥 Download KPI CSV",
        dataframe_to_csv(kpi_export),
        "business_kpis.csv",
        "text/csv",
        key="export_kpis",
    )

    st.markdown("---")
    st.subheader("🧠 Business Insights")

    all_insights = safe_get(business_insights, "all", []) or []

    insights_text = "\n".join(
        f"{index}. {insight}"
        for index, insight in enumerate(all_insights, start=1)
    )

    if not insights_text:
        insights_text = "No business insights available."

    st.text_area(
        "Insight report",
        insights_text,
        height=250,
    )

    st.download_button(
        "📥 Download Business Insights",
        insights_text,
        "business_insights.txt",
        "text/plain",
        key="export_insights",
    )

    st.markdown("---")
    st.subheader("🛡️ Data Quality Report")

    quality_export = pd.DataFrame(
        [
            {
                "Quality Score": quality_score,
                "Rows": total_rows,
                "Columns": total_columns,
                "Missing Cells": missing_cells,
                "Duplicate Rows": duplicate_rows,
            }
        ]
    )

    st.dataframe(
        quality_export,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "📥 Download Quality CSV",
        dataframe_to_csv(quality_export),
        "data_quality_summary.csv",
        "text/csv",
        key="export_quality",
    )

    st.markdown("---")
    st.subheader("📦 Raw Dataset")

    st.download_button(
        "📥 Download Uploaded Dataset",
        dataframe_to_csv(df),
        "uploaded_dataset.csv",
        "text/csv",
        key="export_dataset",
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.success("✅ AI Business Analytics Copilot is ready.")

st.caption(
    "AI Business Analytics Copilot • "
    "Python • Pandas • Plotly • Streamlit • "
    "Phase 2B Professional Analytics Dashboard"
)
