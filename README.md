# 🤖 AI Business Analytics Copilot

> **AI-powered business intelligence and analytics platform built with Python, Pandas, Plotly, and Streamlit.**

AI Business Analytics Copilot transforms raw business datasets into actionable insights through automated profiling, data-quality analysis, KPI generation, exploratory data analysis, interactive visualizations, business insights, smart recommendations, SQL analytics, and natural-language AI-powered question answering.

---

## 📊 Project Overview

The **AI Business Analytics Copilot** is designed to help users analyze business datasets without manually performing every stage of the analytics workflow.

Upload a **CSV or Excel dataset**, and the application automatically analyzes the data and provides:

* 📊 Executive business overview
* 🧠 Intelligent dataset profiling
* 🛡️ Data-quality assessment
* 💼 Business KPI generation
* 📈 Interactive Plotly visualizations
* 🔬 Automated exploratory data analysis
* 🧠 Business insights
* 🎯 Smart business recommendations
* 🗄️ SQL analytics
* 💬 Natural-language AI question answering
* 📥 Analytics and dataset exports

---

## ✨ Key Features

### 📊 Executive Overview

Provides a high-level summary of the uploaded dataset, including:

* Total rows
* Total columns
* Duplicate records
* Missing cells
* Dataset composition
* Dataset preview
* Business-field detection

---

### 🧠 Intelligent Dataset Profiler

Automatically analyzes dataset structure and identifies:

* Column names
* Data types
* Numerical fields
* Categorical fields
* Potential business meaning
* Dataset characteristics

---

### 🛡️ Data Quality Center

Evaluates the quality of the uploaded dataset and identifies potential issues such as:

* Missing values
* Duplicate rows
* Negative values
* Invalid numerical values
* Constant columns
* Categorical inconsistencies

The system also generates an overall **Data Quality Score**.

---

### 💼 Business KPI Engine

Automatically detects suitable business fields and generates important metrics such as:

* Total Revenue
* Total Profit
* Profit Margin
* Average Transaction Value
* Category performance
* Top-performing categories
* Lowest-performing categories

Currency values are presented using **INR (₹)** formatting.

---

### 📈 Interactive Visual Analytics

Built using **Plotly**, the application provides interactive visualizations including:

* Revenue trends
* Revenue vs. profit
* Category performance
* Category share
* Missing-value analysis
* Duplicate analysis
* Data-type distribution
* Correlation heatmaps
* Numerical summaries
* Histograms
* Boxplots
* Outlier analysis
* Time-series analysis
* Scatter plots
* Custom chart builder

Users can dynamically select columns, chart settings, aggregation methods, and visualization parameters.

---

### 🔬 Automated EDA

The EDA engine automatically analyzes:

* Numerical statistics
* Mean
* Median
* Minimum
* Maximum
* Standard deviation
* Strong correlations
* Outliers
* Categorical fields
* Category rankings

---

### 🧠 Business Insights

The application converts analytical results into business-oriented insights covering:

* 💰 Financial performance
* 🏆 Category performance
* 📈 Trends
* 🔗 Correlations
* 🚨 Outliers and risks

---

### 🎯 Smart Recommendations

The recommendation engine converts detected business patterns into actionable recommendations.

Examples include recommendations related to:

* Revenue performance
* Profitability
* Category performance
* Data quality
* Outliers
* Business risks
* Potential improvement areas

---

### 🗄️ SQL Analytics

The project includes a SQL analytics layer for querying and analyzing business data.

This allows the project to combine:

**Python Analytics + SQL Analytics + AI Question Answering**

within a single platform.

---

### 💬 Ask AI

Users can ask questions about their uploaded dataset using natural language.

Example questions:

```text
What is the total revenue?

What is the total profit?

What is the profit margin?

Which product has the highest revenue?

Show me the top 5 categories by revenue.

What problems exist in this dataset?

Give me a summary of this dataset.
```

The system detects the question intent and returns an answer along with supporting data when available.

---

## 🏗️ Project Architecture

```text
AI-Business-Analytics-Copilot/
│
├── ai/
│   └── AI-related analytics components
│
├── analytics/
│   ├── profiler.py
│   ├── quality.py
│   ├── kpi.py
│   ├── eda.py
│   ├── insights.py
│   ├── qa.py
│   └── ...
│
├── query_engine/
│   └── SQL analytics components
│
├── tests/
│   └── Project test modules
│
├── ui/
│   └── UI components
│
├── visualization/
│   └── Visualization components
│
├── app.py
├── app_backup.py
├── app_phase2a_backup.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🔄 Analytics Workflow

```text
                ┌──────────────────┐
                │   Upload Dataset │
                │    CSV / XLSX    │
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │ Dataset Loading  │
                │ & Validation     │
                └────────┬─────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │ Dataset Profiling    │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │ Data Quality Engine  │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │ KPI & EDA Engines    │
              └──────────┬───────────┘
                         │
             ┌───────────┼───────────┐
             ▼           ▼           ▼
       Visualizations  Insights   SQL Analytics
             │           │           │
             └───────────┼───────────┘
                         ▼
              ┌──────────────────────┐
              │ Smart Recommendations│
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │      Ask AI          │
              │ Natural Language Q&A │
              └──────────────────────┘
```

---

## 🛠️ Technology Stack

| Technology    | Purpose                      |
| ------------- | ---------------------------- |
| **Python**    | Core programming language    |
| **Streamlit** | Interactive web application  |
| **Pandas**    | Data processing and analysis |
| **Plotly**    | Interactive visualizations   |
| **SQL**       | Data querying and analytics  |
| **Git**       | Version control              |
| **GitHub**    | Source-code hosting          |

---

## 📋 Supported Data

The application currently supports:

* `.csv`
* `.xlsx`

Maximum uploaded file size:

**100 MB**

CSV loading includes multiple encoding fallbacks for improved compatibility.

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-business-analytics-copilot.git
```

### 2. Navigate into the project

```bash
cd ai-business-analytics-copilot
```

### 3. Create a virtual environment

Windows:

```powershell
py -3.13 -m venv venv
```

### 4. Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```powershell
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Start the Streamlit application with:

```powershell
streamlit run app.py
```

The application will open in your browser.

---

## 📁 Dataset Workflow

1. Launch the application.
2. Upload a CSV or XLSX file.
3. Wait for automatic dataset validation.
4. Explore the Executive Overview.
5. Review the Data Quality Score.
6. Explore Business KPIs.
7. Analyze interactive visualizations.
8. Review automated EDA.
9. Read generated business insights.
10. Explore Smart Recommendations.
11. Use SQL Analytics.
12. Ask questions using Ask AI.
13. Export analytical results.

---

## 📥 Export Capabilities

The application supports exporting:

* Dataset profile
* Business insights
* AI answer data
* Uploaded dataset

Exports are available directly from the Streamlit interface.

---

## 🧪 Testing

Project tests are located inside:

```text
tests/
```

Run the available tests using Python modules, for example:

```powershell
python -m tests.test_loader
```

Additional tests can be executed according to the modules available in the project.

---

## 🔐 Security

Sensitive configuration should **not** be committed to GitHub.

The project `.gitignore` excludes:

```text
venv/
.venv/
__pycache__/
*.pyc
.env
.streamlit/secrets.toml
database/
```

Never commit API keys, passwords, tokens, or other credentials.

---

## 📈 Project Roadmap

### Phase 1 — Analytics Foundation ✅

* Dataset loading
* Dataset profiling
* Data-quality analysis
* KPI engine
* EDA
* Business insights
* Natural-language Q&A

### Phase 2A — Visualization Layer ✅

* Plotly integration
* Business charts
* Statistical visualizations
* Correlation analysis
* Outlier analysis
* Time-series analysis
* Custom chart builder

### Phase 2B — Professional Analytics Dashboard ✅

* Executive dashboard
* Interactive analytics navigation
* Smart recommendations
* SQL analytics
* Improved AI Q&A
* Professional analytics workflow

### Future Development 🚀

Potential future improvements include:

* Advanced AI-generated reports
* Automated dashboard generation
* Forecasting
* Predictive analytics
* Customer segmentation
* Advanced anomaly detection
* Automated PDF reports
* Database connectors
* Cloud deployment
* Role-based access
* Advanced AI agents

---

## 🎯 Project Goals

The main goal of this project is to create an end-to-end analytics copilot that reduces the amount of manual work required to transform raw business data into meaningful decisions.

The platform combines:

```text
Data Engineering
        +
Data Analytics
        +
Business Intelligence
        +
Data Visualization
        +
AI
        +
Natural Language
```

---

## 💡 Example Use Cases

The AI Business Analytics Copilot can be used for:

* Sales analysis
* Revenue analysis
* Profitability analysis
* Product performance
* Category performance
* Data-quality auditing
* Exploratory data analysis
* Business reporting
* Trend analysis
* Anomaly detection
* Management dashboards
* Decision support

---

## 👨‍💻 Author

**Pratik Tayade**

Aspiring **Data Analyst | Python Developer | AI & Analytics Enthusiast**

---

## ⭐ Project Status

**Current Version:** Phase 2B

**Status:** Active Development 🚀

The project is continuously being improved with new analytics, AI, visualization, and business-intelligence capabilities.

---

## 📜 License

This project is intended for educational, portfolio, and development purposes.

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ on GitHub.
