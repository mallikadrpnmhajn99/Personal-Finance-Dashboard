import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings("ignore")

from data_generator import generate_sample_data
from forecaster import SpendingForecaster

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Finance Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

* { font-family: 'DM Sans', sans-serif; }

.stApp { background: #0f0f13; }

section[data-testid="stSidebar"] {
    background: #16161d !important;
    border-right: 1px solid #2a2a38;
}

.metric-card {
    background: linear-gradient(135deg, #1a1a24 0%, #1e1e2e 100%);
    border: 1px solid #2a2a3e;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    border-color: #4f46e5;
}
.metric-label {
    color: #6b7280;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
    margin-bottom: 8px;
}
.metric-value {
    color: #f9fafb;
    font-size: 1.8rem;
    font-weight: 700;
    font-family: 'Space Mono', monospace;
}
.metric-delta-pos { color: #34d399; font-size: 0.8rem; margin-top: 4px; }
.metric-delta-neg { color: #f87171; font-size: 0.8rem; margin-top: 4px; }

.section-header {
    color: #e5e7eb;
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 1px solid #2a2a3e;
}

.prediction-card {
    background: linear-gradient(135deg, #1e1b4b 0%, #1a1a2e 100%);
    border: 1px solid #4f46e5;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
}
.prediction-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 99px;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.badge-increasing { background: #3f1f1f; color: #f87171; }
.badge-decreasing { background: #1f3f2f; color: #34d399; }
.badge-stable { background: #1f2f3f; color: #60a5fa; }

.stSelectbox > div > div { 
    background: #1a1a24 !important; 
    border-color: #2a2a3e !important;
    color: #e5e7eb !important;
}
</style>
""", unsafe_allow_html=True)

PALETTE = {
    "income": "#34d399",
    "expense": "#f87171",
    "primary": "#4f46e5",
    "secondary": "#7c3aed",
    "bg": "#0f0f13",
    "card": "#1a1a24",
    "border": "#2a2a3e",
    "text": "#e5e7eb",
    "muted": "#6b7280",
}

CATEGORY_COLORS = [
    "#4f46e5", "#7c3aed", "#ec4899", "#f59e0b", "#10b981",
    "#06b6d4", "#f87171", "#34d399", "#60a5fa", "#a78bfa",
]

# ─── Data Loading ────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    path = "data/transactions.csv"
    if not os.path.exists(path):
        generate_sample_data()
    df = pd.read_csv(path, parse_dates=["date"])
    return df


@st.cache_resource(show_spinner=False)
def load_forecaster(df):
    fc = SpendingForecaster()
    fc.train(df)
    return fc


def fmt_inr(amount: float) -> str:
    """Format number as Indian Rupees."""
    if amount >= 100_000:
        return f"₹{amount/100_000:.1f}L"
    elif amount >= 1000:
        return f"₹{amount/1000:.1f}K"
    return f"₹{amount:,.0f}"


# ─── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💰 FinanceIQ")
    st.markdown("---")

    st.markdown("### Filters")
    
    df_raw = load_data()
    
    min_date = df_raw["date"].min().date()
    max_date = df_raw["date"].max().date()
    
    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    all_cats = sorted(df_raw[df_raw["type"] == "Expense"]["category"].unique().tolist())
    selected_cats = st.multiselect("Categories", all_cats, default=all_cats)
    
    payment_methods = sorted(df_raw["payment_method"].unique().tolist())
    selected_payments = st.multiselect("Payment Method", payment_methods, default=payment_methods)

    st.markdown("---")
    st.markdown("### Upload Data")
    uploaded = st.file_uploader("Upload CSV", type="csv",
                                help="CSV with columns: date, type, category, description, amount, payment_method")
    if uploaded:
        df_raw = pd.read_csv(uploaded, parse_dates=["date"])
        st.success(f"Loaded {len(df_raw)} transactions")

    st.markdown("---")
    st.caption("Built with Python · Pandas · Streamlit · scikit-learn")


# ─── Filter Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def filter_data(df, start, end, cats, payments):
    mask = (
        (df["date"].dt.date >= start) &
        (df["date"].dt.date <= end)
    )
    df = df[mask]
    if cats:
        df = df[df["category"].isin(cats) | (df["type"] == "Income")]
    if payments:
        df = df[df["payment_method"].isin(payments)]
    return df


if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

df = filter_data(df_raw, start_date, end_date, selected_cats, selected_payments)

expenses = df[df["type"] == "Expense"]
income = df[df["type"] == "Income"]

total_expense = expenses["amount"].sum()
total_income = income["amount"].sum()
net_savings = total_income - total_expense
savings_rate = (net_savings / total_income * 100) if total_income > 0 else 0

# ─── Header ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding: 8px 0 24px'>
    <h1 style='color: #f9fafb; font-size: 2rem; font-weight: 700; margin: 0'>
        Personal Finance Dashboard
    </h1>
    <p style='color: #6b7280; margin: 4px 0 0'>
        Track · Analyze · Predict your spending
    </p>
</div>
""", unsafe_allow_html=True)

# ─── KPI Cards ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Income</div>
        <div class="metric-value" style="color:#34d399">{fmt_inr(total_income)}</div>
        <div class="metric-delta-pos">↑ This period</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Expenses</div>
        <div class="metric-value" style="color:#f87171">{fmt_inr(total_expense)}</div>
        <div class="metric-delta-neg">↓ Spending</div>
    </div>""", unsafe_allow_html=True)

with k3:
    savings_color = "#34d399" if net_savings >= 0 else "#f87171"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Net Savings</div>
        <div class="metric-value" style="color:{savings_color}">{fmt_inr(net_savings)}</div>
        <div class="{'metric-delta-pos' if net_savings >= 0 else 'metric-delta-neg'}">
            {savings_rate:.1f}% savings rate
        </div>
    </div>""", unsafe_allow_html=True)

with k4:
    avg_daily = total_expense / max(1, (end_date - start_date).days)
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Avg Daily Spend</div>
        <div class="metric-value">{fmt_inr(avg_daily)}</div>
        <div class="metric-delta-neg">Per day</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Trend Chart + Category Breakdown ────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="section-header">📈 Monthly Spending Trends</div>', unsafe_allow_html=True)
    
    monthly = df.groupby([df["date"].dt.to_period("M"), "type"])["amount"].sum().reset_index()
    monthly["date"] = monthly["date"].dt.to_timestamp()
    
    monthly_exp = monthly[monthly["type"] == "Expense"]
    monthly_inc = monthly[monthly["type"] == "Income"]
    
    fig_trend = go.Figure()
    
    fig_trend.add_trace(go.Scatter(
        x=monthly_inc["date"], y=monthly_inc["amount"],
        name="Income", mode="lines+markers",
        line=dict(color=PALETTE["income"], width=2.5),
        marker=dict(size=7, color=PALETTE["income"]),
        fill="tozeroy",
        fillcolor="rgba(52,211,153,0.08)",
    ))
    
    fig_trend.add_trace(go.Scatter(
        x=monthly_exp["date"], y=monthly_exp["amount"],
        name="Expenses", mode="lines+markers",
        line=dict(color=PALETTE["expense"], width=2.5),
        marker=dict(size=7, color=PALETTE["expense"]),
        fill="tozeroy",
        fillcolor="rgba(248,113,113,0.08)",
    ))
    
    fig_trend.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALETTE["text"], family="DM Sans"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=PALETTE["border"]),
        xaxis=dict(showgrid=False, zeroline=False, color=PALETTE["muted"]),
        yaxis=dict(showgrid=True, gridcolor="#2a2a3e", zeroline=False, color=PALETTE["muted"],
                   tickformat="₹,.0f"),
        margin=dict(l=0, r=0, t=10, b=0),
        height=300,
        hovermode="x unified",
    )
    
    st.plotly_chart(fig_trend, use_container_width=True)

with col2:
    st.markdown('<div class="section-header">🍩 Category Breakdown</div>', unsafe_allow_html=True)
    
    cat_totals = expenses.groupby("category")["amount"].sum().sort_values(ascending=False)
    
    fig_pie = go.Figure(go.Pie(
        labels=cat_totals.index,
        values=cat_totals.values,
        hole=0.6,
        marker=dict(colors=CATEGORY_COLORS, line=dict(color="#0f0f13", width=2)),
        textfont=dict(color="#ffffff", size=11),
        hovertemplate="<b>%{label}</b><br>₹%{value:,.0f}<br>%{percent}<extra></extra>",
    ))
    
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALETTE["text"], family="DM Sans"),
        showlegend=False,
        margin=dict(l=0, r=0, t=0, b=0),
        height=300,
        annotations=[dict(
            text=fmt_inr(total_expense),
            x=0.5, y=0.5,
            font=dict(size=18, color="#f9fafb", family="Space Mono"),
            showarrow=False,
        )],
    )
    
    st.plotly_chart(fig_pie, use_container_width=True)

# ─── Category Bar Chart ───────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📊 Spending by Category</div>', unsafe_allow_html=True)

cat_monthly = expenses.groupby([expenses["date"].dt.to_period("M"), "category"])["amount"].sum().reset_index()
cat_monthly["date"] = cat_monthly["date"].dt.to_timestamp()

top_cats = cat_totals.head(6).index.tolist()
cat_monthly_top = cat_monthly[cat_monthly["category"].isin(top_cats)]

fig_bar = px.bar(
    cat_monthly_top,
    x="date", y="amount", color="category",
    color_discrete_sequence=CATEGORY_COLORS,
    barmode="stack",
)
fig_bar.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=PALETTE["text"], family="DM Sans"),
    xaxis=dict(showgrid=False, zeroline=False, color=PALETTE["muted"]),
    yaxis=dict(showgrid=True, gridcolor="#2a2a3e", zeroline=False,
               color=PALETTE["muted"], tickformat="₹,.0f"),
    legend=dict(bgcolor="rgba(0,0,0,0)", title=None),
    margin=dict(l=0, r=0, t=10, b=0),
    height=280,
)
st.plotly_chart(fig_bar, use_container_width=True)

# ─── ML Predictions ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🤖 ML Spending Forecast — Next Month</div>', unsafe_allow_html=True)

with st.spinner("Training linear regression model on historical data..."):
    forecaster = load_forecaster(df_raw)

overall_acc = forecaster.get_overall_accuracy()

acc_col, _, _ = st.columns([1, 2, 2])
with acc_col:
    st.markdown(f"""
    <div class="prediction-card" style="text-align:center">
        <div class="metric-label">Model Accuracy</div>
        <div class="metric-value" style="color:#a78bfa; font-size:2.2rem">{overall_acc}%</div>
        <div style="color:#6b7280; font-size:0.75rem; margin-top:4px">Linear Regression · scikit-learn</div>
    </div>""", unsafe_allow_html=True)

predictions_df = forecaster.predict_all_categories()

p1, p2 = st.columns(2)

for i, (_, row) in enumerate(predictions_df.iterrows()):
    col = p1 if i % 2 == 0 else p2
    
    trend = row["trend"]
    badge_class = f"badge-{trend}"
    trend_icon = "↑" if trend == "increasing" else ("↓" if trend == "decreasing" else "→")
    
    with col:
        st.markdown(f"""
        <div class="prediction-card">
            <div style="display:flex; justify-content:space-between; align-items:center">
                <div>
                    <div class="metric-label">{row['category']}</div>
                    <div style="color:#e5e7eb; font-size:1.4rem; font-weight:700; font-family:'Space Mono',monospace">
                        {fmt_inr(row['predicted_amount'])}
                    </div>
                </div>
                <div style="text-align:right">
                    <span class="prediction-badge {badge_class}">{trend_icon} {trend}</span>
                    <div style="color:#6b7280; font-size:0.75rem; margin-top:6px">{row['change_pct']:+.1f}%</div>
                    <div style="color:#4f46e5; font-size:0.7rem">{row['confidence']}% conf.</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

# Total prediction
total_pred = forecaster.predict_next_month("Total")
st.markdown(f"""
<div style="background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%); 
            border: 1px solid #6366f1; border-radius: 16px; padding: 24px; 
            display: flex; justify-content: space-between; align-items: center; margin-top: 8px">
    <div>
        <div class="metric-label">🎯 Predicted Total Next Month</div>
        <div style="color:#e5e7eb; font-size:2.5rem; font-weight:700; font-family:'Space Mono',monospace">
            {fmt_inr(total_pred['prediction'])}
        </div>
        <div style="color:#a5b4fc; font-size:0.85rem; margin-top:4px">
            Trend: {total_pred['trend']} ({total_pred['change_pct']:+.1f}%)
        </div>
    </div>
    <div style="text-align:right">
        <div style="color:#a5b4fc; font-size:0.8rem">Model Confidence</div>
        <div style="color:#818cf8; font-size:2rem; font-weight:700; font-family:'Space Mono',monospace">
            {total_pred['confidence']}%
        </div>
    </div>
</div>""", unsafe_allow_html=True)

# ─── Recent Transactions ──────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-header">🧾 Recent Transactions</div>', unsafe_allow_html=True)

search = st.text_input("🔍 Search transactions", placeholder="Search by description or category...")

recent = df.sort_values("date", ascending=False).head(100)
if search:
    mask = (
        recent["description"].str.contains(search, case=False, na=False) |
        recent["category"].str.contains(search, case=False, na=False)
    )
    recent = recent[mask]

display_df = recent[["date", "category", "description", "payment_method", "type", "amount"]].copy()
display_df["date"] = display_df["date"].dt.strftime("%d %b %Y")
display_df["amount"] = display_df.apply(
    lambda r: f"+₹{r['amount']:,.2f}" if r["type"] == "Income" else f"-₹{r['amount']:,.2f}", axis=1
)

st.dataframe(
    display_df.rename(columns={
        "date": "Date", "category": "Category", "description": "Description",
        "payment_method": "Payment", "type": "Type", "amount": "Amount"
    }),
    use_container_width=True,
    height=350,
    hide_index=True,
)

# ─── Heatmap Calendar ────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📅 Daily Spending Heatmap</div>', unsafe_allow_html=True)

daily = expenses.groupby(expenses["date"].dt.date)["amount"].sum().reset_index()
daily.columns = ["date", "amount"]
daily["date"] = pd.to_datetime(daily["date"])
daily["weekday"] = daily["date"].dt.day_name()
daily["week"] = daily["date"].dt.isocalendar().week.astype(str)
daily["month"] = daily["date"].dt.strftime("%b")

fig_heat = px.density_heatmap(
    daily, x="week", y="weekday",
    z="amount", color_continuous_scale="Purples",
    category_orders={"weekday": ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]},
)
fig_heat.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=PALETTE["text"], family="DM Sans"),
    coloraxis_colorbar=dict(tickformat="₹,.0f", title="Spent"),
    margin=dict(l=0, r=0, t=10, b=0),
    height=250,
    xaxis=dict(title="Week", showgrid=False, color=PALETTE["muted"]),
    yaxis=dict(title=None, showgrid=False, color=PALETTE["muted"]),
)
st.plotly_chart(fig_heat, use_container_width=True)

# ─── Footer ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#374151; padding: 32px 0 16px; 
            border-top: 1px solid #1f2937; margin-top: 24px; font-size: 0.8rem">
    Personal Finance Dashboard · Python · Pandas · Streamlit · scikit-learn · Plotly
</div>
""", unsafe_allow_html=True)
