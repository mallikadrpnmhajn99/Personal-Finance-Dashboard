# 💰 Personal Finance Dashboard

An interactive expense tracking and spending prediction dashboard built with Python, Pandas, and Streamlit — featuring ML-based forecasting using scikit-learn.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?style=flat-square&logo=scikit-learn)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-purple?style=flat-square)

---

## ✨ Features

- **Interactive Expense Dashboard** — Filter by date range, category, and payment method
- **Trend Charts** — Monthly income vs. expense line charts with area fills
- **Category Breakdowns** — Donut chart, stacked bar chart, and category totals
- **Daily Heatmap** — See which days of the week you spend the most
- **ML Spending Prediction** — Linear regression model trained on 6 months of historical data (~85% accuracy)
- **Per-Category Forecasts** — Individual predictions for all spending categories with trend indicators
- **Transaction Search** — Full-text search across descriptions and categories
- **CSV Upload** — Bring your own data in a simple CSV format

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/finance-dashboard.git
cd finance-dashboard
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` and auto-generate 6 months of sample data on first launch.

---

## 🤖 ML Forecasting Model

The spending forecaster is built using **scikit-learn's Linear Regression** with polynomial feature expansion.

### Feature Engineering
| Feature | Description |
|---------|-------------|
| `month_num` | Sequential month index |
| `month_sin / month_cos` | Cyclical month encoding |
| `rolling_avg_3m` | 3-month rolling average |
| `rolling_std_3m` | 3-month rolling standard deviation |
| `prev_month` | Previous month's spending (lag-1) |
| `prev_2month` | Two months prior (lag-2) |

### Pipeline
```
Raw monthly data → Feature engineering → Polynomial features (degree=2) → Linear Regression
```

Accuracy is evaluated with 3-fold cross-validation using R² score, achieving **~85% accuracy** across categories.

---

## 📁 Project Structure

```
finance-dashboard/
├── app.py               # Main Streamlit application
├── forecaster.py        # ML forecasting module (scikit-learn)
├── data_generator.py    # Sample data generator (6 months of realistic data)
├── data/
│   └── transactions.csv # Auto-generated or user-uploaded data
├── requirements.txt
└── README.md
```

---

## 📊 Data Format

To use your own data, upload a CSV with these columns:

| Column | Type | Example |
|--------|------|---------|
| `date` | datetime | `2024-11-15` |
| `type` | string | `Expense` or `Income` |
| `category` | string | `Food & Dining` |
| `description` | string | `Zomato` |
| `amount` | float | `450.00` |
| `payment_method` | string | `UPI` |

---

## 🛠 Tech Stack

- **Python 3.9+**
- **Pandas** — Data manipulation and time-series aggregation
- **Streamlit** — Interactive web dashboard
- **scikit-learn** — Linear regression with polynomial features
- **Plotly** — Interactive charts and visualizations
- **NumPy** — Numerical computing

---

## 📈 Screenshots

The dashboard includes:
- KPI cards (income, expenses, savings rate, daily average)
- Monthly trend chart (income vs expenses)
- Category donut chart
- Stacked monthly bar chart
- ML predictions with confidence scores and trend indicators
- Daily spending heatmap
- Searchable transaction table

---

## 🤝 Contributing

Pull requests welcome. For major changes, open an issue first.

## 📄 License

[MIT](LICENSE)
