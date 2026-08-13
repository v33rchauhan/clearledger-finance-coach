"""Streamlit dashboard for ClearLedger Personal Finance Coach.

This app surfaces customer-level financial insights by combining:
- analytics metrics,
- next-month spending prediction,
- personalized recommendations.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from analytics import (
    calculate_monthly_discretionary_limit,
    calculate_monthly_income,
    calculate_monthly_spending,
    calculate_spending_by_merchant_category,
)
from predictor import predict_customer_next_month_spending, train_spending_predictor
from preprocess import get_cleaned_dataframe
from recommendations import generate_personalized_recommendations
from coach import FinanceCoach


# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ClearLedger Personal Finance Coach",
    page_icon="💰",
    layout="wide",
)


# -----------------------------------------------------------------------------
# Cached data/model loaders
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=True)
def load_cleaned_data(transaction_limit: Optional[int] = None) -> pd.DataFrame:
    """Load cleaned merged dataset once and cache for fast reruns."""
    return get_cleaned_dataframe(transaction_limit=transaction_limit)


@st.cache_resource(show_spinner=True)
def load_predictor_artifacts(cleaned_df: pd.DataFrame):
    """Train and cache prediction artifacts so model training is not repeated."""
    return train_spending_predictor(cleaned_df)


@st.cache_resource(show_spinner=True)
def load_finance_coach(transaction_limit: Optional[int] = None) -> FinanceCoach:
    """Create and cache the Finance Coach for conversational Q&A."""
    return FinanceCoach(transaction_limit=transaction_limit)


# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------
def format_currency(value: float) -> str:
    """Format numeric value as USD currency."""
    return f"${value:,.2f}"


def latest_value(dataframe: pd.DataFrame, value_column: str) -> float:
    """Return latest value from month-sorted DataFrame."""
    if dataframe.empty:
        return 0.0
    return float(dataframe.sort_values("month").iloc[-1][value_column])


def get_customer_df(cleaned_df: pd.DataFrame, customer_id: int) -> pd.DataFrame:
    """Filter cleaned dataset for a specific customer."""
    return cleaned_df[cleaned_df["client_id"] == customer_id].copy()


# -----------------------------------------------------------------------------
# App title and description
# -----------------------------------------------------------------------------
st.title("💰 ClearLedger Personal Finance Coach")
st.caption(
    "Track spending, compare with income and budget limits, view forecasts, "
    "and get personalized recommendations."
)


# -----------------------------------------------------------------------------
# Data loading section
# Purpose: Prepare the full cleaned dataset and trained model for interactive use.
# -----------------------------------------------------------------------------
with st.spinner("Loading financial data..."):
    cleaned_df = load_cleaned_data(transaction_limit=None)

with st.spinner("Preparing prediction model..."):
    predictor_artifacts = load_predictor_artifacts(cleaned_df)

with st.spinner("Initializing AI Finance Coach..."):
    finance_coach = load_finance_coach(transaction_limit=None)


# -----------------------------------------------------------------------------
# Sidebar controls section
# Purpose: Let user pick the customer context used across all dashboard panels.
# -----------------------------------------------------------------------------
st.sidebar.header("Dashboard Filters")
customer_ids = sorted(cleaned_df["client_id"].dropna().astype(int).unique().tolist())
selected_customer_id = st.sidebar.selectbox("Select customer", customer_ids, index=0)

customer_df = get_customer_df(cleaned_df, selected_customer_id)
if customer_df.empty:
    st.error("No records found for selected customer.")
    st.stop()


# -----------------------------------------------------------------------------
# Customer profile section
# Purpose: Show user identity/context so analytics are interpreted correctly.
# -----------------------------------------------------------------------------
st.subheader("Customer Information")
profile_row = customer_df.iloc[0]
profile_col_1, profile_col_2, profile_col_3, profile_col_4 = st.columns(4)

with profile_col_1:
    st.metric("Customer ID", int(profile_row["client_id"]))
with profile_col_2:
    st.metric("Age", int(profile_row.get("user_current_age", 0) or 0))
with profile_col_3:
    st.metric("Credit Score", int(profile_row.get("user_credit_score", 0) or 0))
with profile_col_4:
    st.metric("Total Debt", format_currency(float(profile_row.get("user_total_debt", 0.0) or 0.0)))


# -----------------------------------------------------------------------------
# Core monthly metrics section
# Purpose: Present key month-level financial indicators used for health tracking.
# -----------------------------------------------------------------------------
monthly_spending_df = calculate_monthly_spending(customer_df)
monthly_income_df = calculate_monthly_income(customer_df)
monthly_discretionary_df = calculate_monthly_discretionary_limit(customer_df)

latest_spending = latest_value(monthly_spending_df, "monthly_spending")
latest_income = latest_value(monthly_income_df, "monthly_income")
latest_discretionary = latest_value(monthly_discretionary_df, "monthly_discretionary_limit")

predicted_spending = float(
    predict_customer_next_month_spending(
        cleaned_df=cleaned_df,
        customer_id=selected_customer_id,
        artifacts=predictor_artifacts,
    )
)

st.subheader("Financial Snapshot")
kpi_col_1, kpi_col_2, kpi_col_3, kpi_col_4 = st.columns(4)

with kpi_col_1:
    st.metric("Latest Monthly Spending", format_currency(latest_spending))
with kpi_col_2:
    st.metric("Latest Monthly Income", format_currency(latest_income))
with kpi_col_3:
    st.metric("Discretionary Limit", format_currency(latest_discretionary))
with kpi_col_4:
    st.metric(
        "Predicted Next-Month Spending",
        format_currency(predicted_spending),
        delta=format_currency(predicted_spending - latest_spending),
    )


# -----------------------------------------------------------------------------
# Spending trend visualization section
# Purpose: Show how spending, income, and budget capacity evolve month over month.
# -----------------------------------------------------------------------------
st.subheader("Spending Trends")
trend_df = monthly_spending_df.merge(monthly_income_df, on="month", how="outer")
trend_df = trend_df.merge(monthly_discretionary_df, on="month", how="outer")
trend_df = trend_df.sort_values("month").reset_index(drop=True)

trend_chart_df = trend_df.set_index("month")
st.line_chart(
    data=trend_chart_df[["monthly_spending", "monthly_income", "monthly_discretionary_limit"]]
)
st.caption(
    "Useful because it reveals whether spending is tracking below income and "
    "discretionary limits over time."
)

with st.expander("View trend data table"):
    st.dataframe(trend_df, use_container_width=True)


# -----------------------------------------------------------------------------
# Budget utilization visualization section
# Purpose: Quantify how much of discretionary budget is being consumed.
# -----------------------------------------------------------------------------
st.subheader("Budget Utilization")
budget_util_df = trend_df[["month", "monthly_spending", "monthly_discretionary_limit"]].copy()
budget_util_df["budget_utilization_pct"] = np.where(
    budget_util_df["monthly_discretionary_limit"] > 0,
    (budget_util_df["monthly_spending"] / budget_util_df["monthly_discretionary_limit"]) * 100.0,
    np.nan,
)

latest_utilization = float(budget_util_df["budget_utilization_pct"].dropna().iloc[-1]) if budget_util_df["budget_utilization_pct"].notna().any() else 0.0
progress_value = int(max(0, min(100, latest_utilization)))

util_col_1, util_col_2 = st.columns([2, 3])
with util_col_1:
    st.metric("Latest Utilization", f"{latest_utilization:.1f}%")
    st.progress(progress_value)
    if latest_utilization > 100:
        st.warning("Current month spending is above discretionary limit.")
    elif latest_utilization > 85:
        st.info("Spending is approaching the discretionary limit.")
    else:
        st.success("Spending is within a safer budget zone.")

with util_col_2:
    st.area_chart(
        data=budget_util_df.set_index("month")[["budget_utilization_pct"]]
    )

st.caption(
    "Useful because it translates raw spending into budget pressure, helping users "
    "see risk before overspending." 
)


# -----------------------------------------------------------------------------
# Predicted spending visualization section
# Purpose: Compare forecast against current spending and budget threshold.
# -----------------------------------------------------------------------------
st.subheader("Predicted Spending vs Budget")
prediction_compare_df = pd.DataFrame(
    {
        "metric": ["Latest Spending", "Predicted Spending", "Discretionary Limit"],
        "amount": [latest_spending, predicted_spending, latest_discretionary],
    }
).set_index("metric")

pred_col_1, pred_col_2 = st.columns([2, 3])
with pred_col_1:
    projected_gap = predicted_spending - latest_discretionary
    st.metric("Forecast Budget Gap", format_currency(projected_gap))
    if projected_gap > 0:
        st.error("Forecast suggests potential budget overrun next month.")
    else:
        st.success("Forecast suggests spending may remain within discretionary budget.")

with pred_col_2:
    st.bar_chart(prediction_compare_df)

st.caption(
    "Useful because it makes the forecast actionable by showing whether next-month "
    "spending is likely to exceed budget." 
)


# -----------------------------------------------------------------------------
# Merchant category analysis section
# Purpose: Show where money is being spent to support targeted budgeting actions.
# -----------------------------------------------------------------------------
st.subheader("Spending by Merchant Category")
category_spending_df = calculate_spending_by_merchant_category(customer_df)

if category_spending_df.empty:
    st.info("No merchant category records available for this customer.")
else:
    category_total = float(category_spending_df["total_spending"].sum())
    category_spending_df["spending_share_pct"] = np.where(
        category_total > 0,
        (category_spending_df["total_spending"] / category_total) * 100.0,
        0.0,
    )

    top_categories = category_spending_df.head(10).copy()

    cat_col_1, cat_col_2 = st.columns(2)
    with cat_col_1:
        st.bar_chart(data=top_categories.set_index("merchant_category")[["total_spending"]])
    with cat_col_2:
        st.bar_chart(data=top_categories.set_index("merchant_category")[["spending_share_pct"]])

    st.caption(
        "Useful because it highlights which categories dominate spending and where "
        "small reductions can have the biggest impact."
    )

    with st.expander("View merchant category table"):
        st.dataframe(top_categories, use_container_width=True)


# -----------------------------------------------------------------------------
# Personalized recommendations section
# Purpose: Translate analytics + prediction into prioritized action items.
# -----------------------------------------------------------------------------
st.subheader("Personalized Recommendations")
recommendations = generate_personalized_recommendations(
    cleaned_df=cleaned_df,
    customer_id=selected_customer_id,
    predictor_artifacts=predictor_artifacts,
    max_recommendations=5,
)

if not recommendations:
    st.success("No urgent recommendations. Current financial pattern appears stable.")
else:
    for index, recommendation in enumerate(recommendations, start=1):
        with st.container(border=True):
            st.markdown(
                f"**{index}. {recommendation['title']}**  "
                f"`{recommendation['priority'].upper()}`"
            )
            st.write(recommendation["message"])
            st.caption(f"Why: {recommendation['rationale']}")
            st.write(f"Expected Impact: {format_currency(float(recommendation['expected_impact_usd']))}")


# -----------------------------------------------------------------------------
# Model quality context section
# Purpose: Provide prediction error context so users interpret forecasts safely.
# -----------------------------------------------------------------------------
st.subheader("Prediction Model Context")
quality_col_1, quality_col_2 = st.columns(2)
with quality_col_1:
    st.metric("Model MAE", format_currency(float(predictor_artifacts.mae)))
with quality_col_2:
    st.metric("Model RMSE", format_currency(float(predictor_artifacts.rmse)))

st.caption(
    "MAE and RMSE are global validation metrics from historical data. "
    "Use them as an uncertainty guide when interpreting customer-level forecasts."
)


# -----------------------------------------------------------------------------
# AI Finance Coach section
# Purpose: Let users ask natural-language finance questions from the dashboard.
# The coach uses analytics, prediction, and recommendation modules internally.
# -----------------------------------------------------------------------------
st.subheader("AI Finance Coach")
st.caption(
    "Ask questions like: 'Will I overspend next month?', 'Where is my money going?', "
    "or 'What should I do to improve my finances?'"
)

if "coach_chat_history" not in st.session_state:
    st.session_state.coach_chat_history = []

for message in st.session_state.coach_chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_question = st.chat_input("Ask a financial question...")
if user_question:
    st.session_state.coach_chat_history.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    try:
        coach_response = finance_coach.answer_question(
            customer_id=selected_customer_id,
            question=user_question,
        )
        assistant_text = coach_response.answer
    except Exception as error:
        assistant_text = f"I could not process that question right now: {error}"

    st.session_state.coach_chat_history.append({"role": "assistant", "content": assistant_text})
    with st.chat_message("assistant"):
        st.write(assistant_text)
