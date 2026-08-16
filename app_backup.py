import streamlit as st
import pandas as pd
import io

from analytics.profiler import profile_dataset
from analytics.quality import analyze_data_quality
from analytics.kpi import generate_kpi_report

from analytics.eda import (
    generate_eda_report,
    rank_categories,
    analyze_time_series
)

from analytics.insights import generate_business_insights


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Business Analytics Copilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CONSTANTS
# ============================================================

MAX_FILE_SIZE_MB = 100


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #666;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 28px;
        font-weight: 650;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    .insight-box {
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 10px;
        border: 1px solid #ddd;
    }

    .metric-label {
        font-size: 14px;
        color: #666;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_csv(uploaded_file):
    """Load CSV using multiple encoding fallbacks."""

    encodings = [
        "utf-8",
        "utf-8-sig",
        "latin-1",
        "cp1252"
    ]

    last_error = None

    for encoding in encodings:

        try:

            uploaded_file.seek(0)

            return pd.read_csv(
                uploaded_file,
                encoding=encoding
            )

        except UnicodeDecodeError as error:

            last_error = error

    raise ValueError(
        "Unable to decode CSV file. "
        "Please save the file as UTF-8 CSV. "
        f"Details: {last_error}"
    )


def load_excel(uploaded_file):
    """Load Excel file."""

    try:

        uploaded_file.seek(0)

        return pd.read_excel(
            uploaded_file
        )

    except Exception as error:

        raise ValueError(
            f"Unable to read Excel file: {error}"
        )


def load_dataset(uploaded_file):
    """Detect file type and load dataset."""

    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):

        return load_csv(uploaded_file)

    if file_name.endswith(".xlsx"):

        return load_excel(uploaded_file)

    raise ValueError(
        "Unsupported file format. "
        "Please upload a CSV or XLSX file."
    )


def clean_column_names(df):
    """Standardize column names."""

    df = df.copy()

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    return df


def safe_get(dictionary, key, default=None):
    """Safely retrieve dictionary values."""

    if not isinstance(dictionary, dict):

        return default

    return dictionary.get(
        key,
        default
    )


def format_currency(value):
    """Format numerical values as INR."""

    if value is None:

        return "N/A"

    try:

        return f"₹{float(value):,.2f}"

    except (
        TypeError,
        ValueError
    ):

        return "N/A"


def dataframe_to_csv(df):
    """Convert dataframe to downloadable CSV."""

    return df.to_csv(
        index=False
    ).encode("utf-8")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤖 AI Business Analytics Copilot</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Transform raw business data into KPIs, trends,
    data-quality insights, EDA, and actionable business intelligence.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Analytics Control Center")

    st.info(
        f"Maximum file size: {MAX_FILE_SIZE_MB} MB"
    )

    st.markdown("---")

    st.subheader("📌 Project Status")

    st.write("✅ Dataset upload")
    st.write("✅ Dataset profiling")
    st.write("✅ Data quality")
    st.write("✅ KPI engine")
    st.write("✅ EDA engine")
    st.write("✅ Correlation analysis")
    st.write("✅ Outlier detection")
    st.write("✅ Business insights")
    st.write("⏳ SQL analytics")
    st.write("⏳ AI question answering")
    st.write("⏳ Smart recommendations")

    st.markdown("---")

    st.subheader("🧭 Dashboard Sections")

    st.write("📊 Overview")
    st.write("🧠 Dataset Profile")
    st.write("🛡️ Data Quality")
    st.write("💼 Business KPIs")
    st.write("🔬 EDA")
    st.write("🧠 Business Insights")


# ============================================================
# FILE UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">📂 Upload Your Dataset</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=[
        "csv",
        "xlsx"
    ],
    help="Supported formats: CSV and XLSX"
)


# ============================================================
# NO FILE
# ============================================================

if uploaded_file is None:

    st.info(
        "👆 Upload a CSV or Excel dataset above "
        "to start the analysis."
    )

    st.markdown("---")

    st.header("🚀 What This Copilot Can Do")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("📊 Business Analytics")

        st.markdown(
            """
            - Revenue analysis
            - Profit analysis
            - KPI generation
            - Category performance
            - Revenue trends
            - Time-series analysis
            """
        )

    with col2:

        st.subheader("🛡️ Data Intelligence")

        st.markdown(
            """
            - Missing values
            - Duplicate detection
            - Negative values
            - Invalid numbers
            - Consistency checks
            - Data-quality scoring
            """
        )

    with col3:

        st.subheader("🤖 AI Roadmap")

        st.markdown(
            """
            - Business insights
            - Natural-language questions
            - SQL analytics
            - AI-powered analytics
            - Smart recommendations
            """
        )

    st.stop()


# ============================================================
# FILE VALIDATION
# ============================================================

file_size_mb = (
    uploaded_file.size /
    (1024 * 1024)
)


if file_size_mb > MAX_FILE_SIZE_MB:

    st.error(
        f"❌ File is too large. "
        f"Maximum allowed size is "
        f"{MAX_FILE_SIZE_MB} MB."
    )

    st.stop()


st.success(
    f"✅ **{uploaded_file.name}** uploaded successfully."
)


# ============================================================
# FILE INFORMATION
# ============================================================

file_col1, file_col2, file_col3 = st.columns(3)

with file_col1:

    st.metric(
        "📁 File",
        uploaded_file.name
    )

with file_col2:

    st.metric(
        "💾 Size",
        f"{file_size_mb:.2f} MB"
    )

with file_col3:

    st.metric(
        "📄 Format",
        uploaded_file.name.split(".")[-1].upper()
    )


# ============================================================
# LOAD DATASET
# ============================================================

try:

    with st.spinner(
        "Loading dataset..."
    ):

        df = load_dataset(
            uploaded_file
        )

    if df.empty:

        st.error(
            "❌ The uploaded dataset is empty."
        )

        st.stop()

    df = clean_column_names(
        df
    )

except Exception as error:

    st.error(
        f"❌ Dataset could not be loaded.\n\n"
        f"Error: {error}"
    )

    st.stop()


st.success(
    "✅ Dataset loaded and validated successfully."
)


# ============================================================
# DATASET OVERVIEW
# ============================================================

st.markdown("---")

st.header("📊 Dataset Overview")

total_rows = df.shape[0]

total_columns = df.shape[1]

duplicate_rows = int(
    df.duplicated().sum()
)

missing_cells = int(
    df.isna().sum().sum()
)

numerical_columns = len(
    df.select_dtypes(
        include="number"
    ).columns
)

categorical_columns = len(
    df.select_dtypes(
        include=[
            "object",
            "string",
            "category"
        ]
    ).columns
)


overview_col1, overview_col2, overview_col3, overview_col4 = (
    st.columns(4)
)


with overview_col1:

    st.metric(
        "Rows",
        f"{total_rows:,}"
    )


with overview_col2:

    st.metric(
        "Columns",
        total_columns
    )


with overview_col3:

    st.metric(
        "Duplicate Rows",
        f"{duplicate_rows:,}"
    )


with overview_col4:

    st.metric(
        "Missing Cells",
        f"{missing_cells:,}"
    )


# ============================================================
# DATASET PREVIEW
# ============================================================

with st.expander(
    "👀 Preview Dataset",
    expanded=True
):

    max_preview = min(
        50,
        total_rows
    )

    default_preview = min(
        10,
        total_rows
    )

    if max_preview >= 5:

        preview_rows = st.slider(
            "Rows to preview",
            min_value=5,
            max_value=max_preview,
            value=default_preview,
            step=5
        )

    else:

        preview_rows = total_rows

    st.dataframe(
        df.head(preview_rows),
        use_container_width=True,
        height=400
    )


# ============================================================
# PROFILE DATASET
# ============================================================

st.markdown("---")

st.header(
    "🧠 Intelligent Dataset Profiler"
)

st.caption(
    "Automatically identifies column types and business meaning."
)

with st.spinner(
    "Analyzing dataset structure..."
):

    profile_df = profile_dataset(
        df
    )

st.dataframe(
    profile_df,
    use_container_width=True,
    height=450
)


# ============================================================
# PROFILE DOWNLOAD
# ============================================================

st.download_button(
    "📥 Download Dataset Profile",
    dataframe_to_csv(profile_df),
    "dataset_profile.csv",
    "text/csv"
)


# ============================================================
# DATA QUALITY
# ============================================================

st.markdown("---")

st.header(
    "🛡️ Data Quality Center"
)

with st.spinner(
    "Running data quality checks..."
):

    quality_report = analyze_data_quality(
        df
    )


quality_score = safe_get(
    quality_report,
    "quality_score",
    0
)


score_col1, score_col2 = st.columns(
    [1, 2]
)


with score_col1:

    st.metric(
        "Overall Quality Score",
        f"{quality_score:.0f}/100"
    )


with score_col2:

    st.progress(
        max(
            0,
            min(
                100,
                int(quality_score)
            )
        )
    )


if quality_score >= 90:

    st.success(
        "🟢 Excellent data quality."
    )

elif quality_score >= 75:

    st.info(
        "🟡 Good data quality with some issues."
    )

elif quality_score >= 50:

    st.warning(
        "🟠 Dataset needs cleaning."
    )

else:

    st.error(
        "🔴 Dataset has significant quality issues."
    )


# ============================================================
# QUALITY REPORTS
# ============================================================

missing_report = safe_get(
    quality_report,
    "missing",
    {}
)

duplicate_report = safe_get(
    quality_report,
    "duplicates",
    {}
)

negative_report = safe_get(
    quality_report,
    "negative_values",
    {}
)

invalid_report = safe_get(
    quality_report,
    "invalid_numeric",
    {}
)


q1, q2, q3, q4 = st.columns(4)


with q1:

    st.metric(
        "Missing Cells",
        safe_get(
            missing_report,
            "missing_cells",
            0
        )
    )


with q2:

    st.metric(
        "Duplicate Rows",
        safe_get(
            duplicate_report,
            "duplicate_rows",
            0
        )
    )


with q3:

    st.metric(
        "Negative Values",
        safe_get(
            negative_report,
            "total_negative_values",
            0
        )
    )


with q4:

    st.metric(
        "Invalid Numbers",
        safe_get(
            invalid_report,
            "total_invalid_values",
            0
        )
    )


# ============================================================
# QUALITY ISSUES
# ============================================================

with st.expander(
    "🚨 View Detected Data Issues"
):

    missing_details = safe_get(
        missing_report,
        "column_details",
        {}
    )

    negative_details = safe_get(
        negative_report,
        "column_details",
        {}
    )

    constant_report = safe_get(
        quality_report,
        "constant_columns",
        {}
    )

    constant_columns = safe_get(
        constant_report,
        "constant_columns",
        []
    )

    invalid_details = safe_get(
        invalid_report,
        "column_details",
        {}
    )

    consistency_report = safe_get(
        quality_report,
        "categorical_consistency",
        {}
    )

    consistency_columns = safe_get(
        consistency_report,
        "columns",
        {}
    )


    if missing_details:

        st.write("### 🔴 Missing Values")

        for column, count in missing_details.items():

            st.write(
                f"- **{column}**: "
                f"{count} missing value(s)"
            )


    if negative_details:

        st.write("### 🟠 Negative Values")

        for column, count in negative_details.items():

            st.write(
                f"- **{column}**: "
                f"{count} negative value(s)"
            )


    if constant_columns:

        st.write("### 🟡 Constant Columns")

        for column in constant_columns:

            st.write(
                f"- **{column}** contains only one value"
            )


    if invalid_details:

        st.write(
            "### 🔴 Invalid Numeric Values"
        )

        for column, count in invalid_details.items():

            st.write(
                f"- **{column}**: "
                f"{count} invalid value(s)"
            )


    if consistency_columns:

        st.write(
            "### 🟡 Possible Categorical Inconsistencies"
        )

        for column, details in consistency_columns.items():

            possible_duplicates = safe_get(
                details,
                "possible_duplicates",
                0
            )

            st.write(
                f"- **{column}**: "
                f"{possible_duplicates} possible inconsistent value(s)"
            )


    if not (
        missing_details
        or negative_details
        or constant_columns
        or invalid_details
        or consistency_columns
    ):

        st.success(
            "🎉 No major data-quality issues detected."
        )


# ============================================================
# BUSINESS KPI ENGINE
# ============================================================

st.markdown("---")

st.header(
    "💼 Business Analytics Dashboard"
)

with st.spinner(
    "Generating business analytics..."
):

    kpi_report = generate_kpi_report(
        df,
        profile_df
    )


financial_kpis = safe_get(
    kpi_report,
    "financial_kpis",
    {}
)


# ============================================================
# KPI CARDS
# ============================================================

st.subheader(
    "💰 Key Performance Indicators"
)


revenue = safe_get(
    financial_kpis,
    "total_revenue"
)

profit = safe_get(
    financial_kpis,
    "total_profit"
)

margin = safe_get(
    financial_kpis,
    "profit_margin"
)

average_value = safe_get(
    financial_kpis,
    "average_transaction_value"
)


kpi1, kpi2, kpi3, kpi4 = st.columns(4)


with kpi1:

    st.metric(
        "Total Revenue",
        format_currency(revenue)
    )


with kpi2:

    st.metric(
        "Total Profit",
        format_currency(profit)
    )


with kpi3:

    st.metric(
        "Profit Margin",
        (
            f"{margin:.2f}%"
            if margin is not None
            else "N/A"
        )
    )


with kpi4:

    st.metric(
        "Avg. Transaction",
        format_currency(average_value)
    )


# ============================================================
# CATEGORY PERFORMANCE
# ============================================================

st.subheader(
    "🏆 Category Performance"
)


category_performance = safe_get(
    kpi_report,
    "category_performance",
    {}
)


if category_performance:

    for column, performance in category_performance.items():

        st.write(
            f"### {column}"
        )

        top = safe_get(
            performance,
            "top",
            {}
        )

        bottom = safe_get(
            performance,
            "bottom",
            {}
        )

        col1, col2 = st.columns(2)

        with col1:

            st.success(
                f"🏆 Top: **{safe_get(top, 'value', 'N/A')}** "
                f"— {format_currency(safe_get(top, 'revenue'))}"
            )

        with col2:

            st.warning(
                f"Lowest: **{safe_get(bottom, 'value', 'N/A')}** "
                f"— {format_currency(safe_get(bottom, 'revenue'))}"
            )

else:

    st.info(
        "No suitable categorical columns were detected."
    )


# ============================================================
# REVENUE TREND
# ============================================================

st.subheader(
    "📈 Revenue Trend"
)


time_trends = safe_get(
    kpi_report,
    "time_trends",
    {}
)


monthly_revenue = safe_get(
    time_trends,
    "monthly_revenue",
    {}
)


if monthly_revenue:

    trend_data = pd.DataFrame(
        monthly_revenue.items(),
        columns=[
            "Month",
            "Revenue"
        ]
    )

    trend_data["Month"] = pd.to_datetime(
        trend_data["Month"],
        errors="coerce"
    )

    trend_data = (
        trend_data
        .dropna(subset=["Month"])
        .sort_values("Month")
    )


    if not trend_data.empty:

        st.line_chart(
            trend_data.set_index(
                "Month"
            )["Revenue"]
        )


    growth = safe_get(
        time_trends,
        "overall_growth_percentage"
    )


    if growth is not None:

        if growth > 0:

            st.success(
                f"📈 Revenue increased by "
                f"**{growth:.2f}%**."
            )

        elif growth < 0:

            st.error(
                f"📉 Revenue decreased by "
                f"**{abs(growth):.2f}%**."
            )

        else:

            st.info(
                "Revenue remained stable."
            )

else:

    st.info(
        "No suitable date and revenue columns "
        "were detected."
    )


# ============================================================
# AUTOMATED EDA
# ============================================================

st.markdown("---")

st.header(
    "🔬 Automated Exploratory Data Analysis"
)

with st.spinner(
    "Running automated EDA..."
):

    eda_report = generate_eda_report(
        df,
        profile_df
    )


numerical_analysis = safe_get(
    eda_report,
    "numerical_analysis",
    {}
)

correlations = safe_get(
    eda_report,
    "correlations",
    []
)

outliers = safe_get(
    eda_report,
    "outliers",
    {}
)

categorical_columns_eda = safe_get(
    eda_report,
    "categorical_columns",
    []
)


total_outliers = sum(
    safe_get(
        item,
        "outlier_count",
        0
    )
    for item in outliers.values()
)


eda1, eda2, eda3, eda4 = st.columns(4)


with eda1:

    st.metric(
        "Numerical Fields",
        len(numerical_analysis)
    )


with eda2:

    st.metric(
        "Strong Correlations",
        len(correlations)
    )


with eda3:

    st.metric(
        "Detected Outliers",
        total_outliers
    )


with eda4:

    st.metric(
        "Categorical Fields",
        len(categorical_columns_eda)
    )


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

with st.expander(
    "🔗 Correlation Analysis",
    expanded=True
):

    if correlations:

        correlation_rows = []

        for item in correlations:

            correlation_rows.append({

                "Column 1":
                    safe_get(
                        item,
                        "column_1"
                    ),

                "Column 2":
                    safe_get(
                        item,
                        "column_2"
                    ),

                "Correlation":
                    safe_get(
                        item,
                        "correlation"
                    ),

                "Relationship":
                    safe_get(
                        item,
                        "strength"
                    )

            })


        correlation_df = pd.DataFrame(
            correlation_rows
        )


        st.dataframe(
            correlation_df,
            use_container_width=True
        )

    else:

        st.info(
            "No strong correlations detected."
        )


# ============================================================
# OUTLIER ANALYSIS
# ============================================================

with st.expander(
    "🚨 Outlier Detection"
):

    if outliers:

        outlier_rows = []

        for column, details in outliers.items():

            outlier_rows.append({

                "Column":
                    column,

                "Outliers":
                    safe_get(
                        details,
                        "outlier_count",
                        0
                    ),

                "Outlier %":
                    safe_get(
                        details,
                        "outlier_percentage"
                    ),

                "Lower Bound":
                    safe_get(
                        details,
                        "lower_bound"
                    ),

                "Upper Bound":
                    safe_get(
                        details,
                        "upper_bound"
                    )

            })


        outlier_df = pd.DataFrame(
            outlier_rows
        )


        st.dataframe(
            outlier_df,
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns suitable "
            "for outlier analysis were detected."
        )


# ============================================================
# NUMERICAL ANALYSIS
# ============================================================

with st.expander(
    "📐 Numerical Analysis"
):

    if numerical_analysis:

        numerical_rows = []

        for column, values in numerical_analysis.items():

            numerical_rows.append({

                "Column":
                    column,

                "Mean":
                    safe_get(
                        values,
                        "mean"
                    ),

                "Median":
                    safe_get(
                        values,
                        "median"
                    ),

                "Minimum":
                    safe_get(
                        values,
                        "minimum"
                    ),

                "Maximum":
                    safe_get(
                        values,
                        "maximum"
                    ),

                "Std Dev":
                    safe_get(
                        values,
                        "standard_deviation"
                    ),

                "Count":
                    safe_get(
                        values,
                        "count"
                    )

            })


        numerical_analysis_df = pd.DataFrame(
            numerical_rows
        )


        st.dataframe(
            numerical_analysis_df.round(2),
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns detected."
        )


# ============================================================
# CATEGORY RANKING
# ============================================================

st.subheader(
    "🏆 Category Ranking"
)


revenue_column = safe_get(
    financial_kpis,
    "revenue_column"
)


if (
    categorical_columns_eda
    and revenue_column
):

    selected_eda_category = st.selectbox(
        "Select category",
        categorical_columns_eda,
        key="eda_category"
    )


    category_result = rank_categories(
        df,
        selected_eda_category,
        revenue_column,
        top_n=10
    )


    if category_result:

        top_col, bottom_col = st.columns(2)


        with top_col:

            st.markdown(
                "### 🥇 Top Performers"
            )


            top_df = pd.DataFrame(
                list(
                    category_result[
                        "top"
                    ].items()
                ),
                columns=[
                    selected_eda_category,
                    "Revenue"
                ]
            )


            st.dataframe(
                top_df,
                use_container_width=True
            )


        with bottom_col:

            st.markdown(
                "### ⚠️ Lowest Performers"
            )


            bottom_df = pd.DataFrame(
                list(
                    category_result[
                        "bottom"
                    ].items()
                ),
                columns=[
                    selected_eda_category,
                    "Revenue"
                ]
            )


            st.dataframe(
                bottom_df,
                use_container_width=True
            )

    else:

        st.info(
            "Unable to generate category ranking."
        )

else:

    st.info(
        "No suitable categorical and revenue "
        "columns were detected."
    )


# ============================================================
# TIME SERIES
# ============================================================

st.subheader(
    "📅 Time-Series Exploration"
)


profile_date_columns = []


if (
    profile_df is not None
    and "Semantic Type" in profile_df.columns
    and "Column" in profile_df.columns
):

    profile_date_columns = (
        profile_df.loc[
            profile_df["Semantic Type"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "date",
            "Column"
        ]
        .tolist()
    )


if (
    profile_date_columns
    and revenue_column
):

    selected_date_column = st.selectbox(
        "Select date column",
        profile_date_columns,
        key="eda_date_column"
    )


    time_series_report = analyze_time_series(
        df,
        selected_date_column,
        revenue_column
    )


    if time_series_report:

        trend = safe_get(
            time_series_report,
            "trend",
            {}
        )


        if trend:

            trend_data = pd.DataFrame(
                trend.items(),
                columns=[
                    "Date",
                    "Value"
                ]
            )


            trend_data["Date"] = pd.to_datetime(
                trend_data["Date"],
                errors="coerce"
            )


            trend_data = (
                trend_data
                .dropna(subset=["Date"])
                .set_index("Date")
                .sort_index()
            )


            if not trend_data.empty:

                st.line_chart(
                    trend_data["Value"]
                )


        growth = safe_get(
            time_series_report,
            "growth_percentage"
        )


        if growth is not None:

            if growth > 0:

                st.success(
                    f"📈 Metric grew by "
                    f"**{growth:.2f}%**."
                )

            elif growth < 0:

                st.warning(
                    f"📉 Metric declined by "
                    f"**{abs(growth):.2f}%**."
                )

            else:

                st.info(
                    "Metric remained stable."
                )

    else:

        st.info(
            "Unable to generate time-series analysis."
        )

else:

    st.info(
        "No suitable date and revenue columns "
        "were detected."
    )


# ============================================================
# BUSINESS INSIGHTS
# ============================================================

st.markdown("---")

st.header(
    "🧠 Automated Business Insights"
)

st.caption(
    "The analytics engine interprets KPIs, trends, "
    "categories, correlations, and anomalies."
)


with st.spinner(
    "Generating business insights..."
):

    try:

        business_insights = generate_business_insights(
            kpi_report,
            eda_report
        )

    except Exception as error:

        business_insights = {
            "total_insights": 0,
            "revenue": [],
            "category": [],
            "trend": [],
            "correlation": [],
            "outlier": [],
            "all": []
        }

        st.warning(
            f"⚠️ Insight engine could not complete: "
            f"{error}"
        )


# ============================================================
# INSIGHT DATA
# ============================================================

total_insights = safe_get(
    business_insights,
    "total_insights",
    0
)

revenue_insights = safe_get(
    business_insights,
    "revenue",
    []
)

category_insights = safe_get(
    business_insights,
    "category",
    []
)

trend_insights = safe_get(
    business_insights,
    "trend",
    []
)

correlation_insights = safe_get(
    business_insights,
    "correlation",
    []
)

outlier_insights = safe_get(
    business_insights,
    "outlier",
    []
)


# ============================================================
# INSIGHT SUMMARY
# ============================================================

st.subheader(
    "📌 Insight Summary"
)


i1, i2, i3, i4, i5 = st.columns(5)


with i1:

    st.metric(
        "Total Insights",
        total_insights
    )


with i2:

    st.metric(
        "💰 Financial",
        len(revenue_insights)
    )


with i3:

    st.metric(
        "🏆 Category",
        len(category_insights)
    )


with i4:

    st.metric(
        "📈 Trend",
        len(trend_insights)
    )


with i5:

    st.metric(
        "🚨 Risk",
        len(outlier_insights)
    )


# ============================================================
# INSIGHT DISPLAY
# ============================================================

st.subheader(
    "💰 Financial Insights"
)

if revenue_insights:

    for insight in revenue_insights:

        st.info(
            f"💡 {insight}"
        )

else:

    st.info(
        "No financial insights generated."
    )


st.subheader(
    "🏆 Category Insights"
)

if category_insights:

    for insight in category_insights:

        st.success(
            f"📊 {insight}"
        )

else:

    st.info(
        "No category insights generated."
    )


st.subheader(
    "📈 Trend Insights"
)

if trend_insights:

    for insight in trend_insights:

        st.success(
            f"📈 {insight}"
        )

else:

    st.info(
        "No trend insights generated."
    )


st.subheader(
    "🔗 Relationship Insights"
)

if correlation_insights:

    for insight in correlation_insights:

        st.info(
            f"🔗 {insight}"
        )

else:

    st.info(
        "No strong relationships detected."
    )


st.subheader(
    "🚨 Risk & Anomaly Insights"
)

if outlier_insights:

    for insight in outlier_insights:

        st.warning(
            f"⚠️ {insight}"
        )

else:

    st.success(
        "No significant outlier-related risks detected."
    )


# ============================================================
# COMPLETE INSIGHT REPORT
# ============================================================

with st.expander(
    "🔍 View Complete Insight Report"
):

    all_insights = safe_get(
        business_insights,
        "all",
        []
    )

    if all_insights:

        for index, insight in enumerate(
            all_insights,
            start=1
        ):

            st.write(
                f"**{index}.** {insight}"
            )

    else:

        st.info(
            "No insights available."
        )


# ============================================================
# DOWNLOAD REPORTS
# ============================================================

st.markdown("---")

st.header(
    "📥 Export Analytics"
)


download_col1, download_col2 = st.columns(2)


with download_col1:

    st.download_button(
        "📥 Download Profile CSV",
        dataframe_to_csv(
            profile_df
        ),
        "dataset_profile.csv",
        "text/csv"
    )


with download_col2:

    insights_text = "\n".join(
        f"{index}. {insight}"
        for index, insight in enumerate(
            safe_get(
                business_insights,
                "all",
                []
            ),
            start=1
        )
    )


    st.download_button(
        "📥 Download Business Insights",
        insights_text,
        "business_insights.txt",
        "text/plain"
    )


# ============================================================
# COMPLETION
# ============================================================

st.markdown("---")

st.success(
    "✅ Complete automated business analysis "
    "and insight generation completed successfully."
)


st.caption(
    "AI Business Analytics Copilot • "
    "Built with Python, Pandas and Streamlit"
)