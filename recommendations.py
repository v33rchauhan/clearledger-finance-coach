"""Recommendation engine for ClearLedger Personal Finance Coach.

This module generates personalized financial advice by combining:
- customer spending patterns,
- monthly discretionary limits,
- merchant-category spending analysis,
- next-month spending predictions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from predictor import (
    PredictorArtifacts,
    build_monthly_customer_features,
    predict_customer_next_month_spending,
    train_spending_predictor,
)
from preprocess import get_cleaned_dataframe


@dataclass
class Recommendation:
    """Structured recommendation object returned by the engine."""

    recommendation_type: str
    priority: str
    title: str
    message: str
    rationale: str
    expected_impact_usd: float


def _validate_customer_exists(cleaned_df: pd.DataFrame, customer_id: int) -> None:
    """Ensure the requested customer exists in the cleaned dataset."""
    if customer_id not in cleaned_df["client_id"].dropna().astype(int).unique():
        raise ValueError(f"Customer {customer_id} was not found in cleaned data.")


def _customer_monthly_snapshot(cleaned_df: pd.DataFrame, customer_id: int) -> pd.DataFrame:
    """Build customer-level monthly feature history sorted by month."""
    monthly = build_monthly_customer_features(cleaned_df)
    snapshot = (
        monthly[monthly["client_id"] == customer_id]
        .sort_values("month")
        .reset_index(drop=True)
    )
    return snapshot


def _customer_category_spending(cleaned_df: pd.DataFrame, customer_id: int, recent_months: int = 3) -> pd.DataFrame:
    """Compute recent merchant-category spending distribution for one customer."""
    df = cleaned_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "amount"]).copy()
    df["month"] = df["date"].dt.to_period("M")

    customer_df = df[df["client_id"] == customer_id].copy()
    if customer_df.empty:
        return pd.DataFrame(columns=["merchant_category", "category_spending", "spending_share"])

    recent_periods = sorted(customer_df["month"].dropna().unique())[-recent_months:]
    recent_df = customer_df[customer_df["month"].isin(recent_periods)].copy()

    recent_df["merchant_category"] = recent_df["mcc_description"].fillna("Unknown")

    category_spend = (
        recent_df.groupby("merchant_category", as_index=False)["amount"]
        .sum(min_count=1)
        .rename(columns={"amount": "category_spending"})
        .sort_values("category_spending", ascending=False)
        .reset_index(drop=True)
    )

    total_spending = float(category_spend["category_spending"].sum())
    if total_spending > 0:
        category_spend["spending_share"] = category_spend["category_spending"] / total_spending
    else:
        category_spend["spending_share"] = 0.0

    return category_spend


def _calculate_pattern_metrics(monthly_snapshot: pd.DataFrame) -> Dict[str, float]:
    """Derive trend and stability metrics from monthly customer history."""
    if monthly_snapshot.empty:
        return {
            "recent_avg_spending": 0.0,
            "latest_spending": 0.0,
            "spending_trend_pct": 0.0,
            "monthly_discretionary_limit": 0.0,
            "monthly_income": 0.0,
        }

    recent = monthly_snapshot.tail(3)

    latest_spending = float(monthly_snapshot.iloc[-1]["monthly_spending"])
    recent_avg_spending = float(recent["monthly_spending"].mean())

    # Trend compares the last month vs average of previous two months.
    if len(recent) >= 3:
        baseline = float(recent.iloc[:-1]["monthly_spending"].mean())
    else:
        baseline = float(recent_avg_spending)

    if baseline > 0:
        spending_trend_pct = ((latest_spending - baseline) / baseline) * 100.0
    else:
        spending_trend_pct = 0.0

    monthly_discretionary_limit = float(monthly_snapshot.iloc[-1]["monthly_discretionary_limit"])
    monthly_income = float(monthly_snapshot.iloc[-1]["monthly_income"])

    return {
        "recent_avg_spending": recent_avg_spending,
        "latest_spending": latest_spending,
        "spending_trend_pct": spending_trend_pct,
        "monthly_discretionary_limit": monthly_discretionary_limit,
        "monthly_income": monthly_income,
    }


def _make_forecast_vs_limit_recommendation(predicted_spending: float, discretionary_limit: float) -> Optional[Recommendation]:
    """Recommend expense control if forecast exceeds discretionary budget."""
    if discretionary_limit <= 0:
        return None

    gap = predicted_spending - discretionary_limit
    if gap <= 0:
        return Recommendation(
            recommendation_type="budget_health",
            priority="low",
            title="Discretionary spending is within limit",
            message="Your projected next-month discretionary spending is currently within your monthly limit.",
            rationale="Forecasted spending is below your discretionary budget threshold.",
            expected_impact_usd=0.0,
        )

    return Recommendation(
        recommendation_type="budget_control",
        priority="high",
        title="Reduce discretionary spending next month",
        message=(
            f"Your projected spending is about ${predicted_spending:,.2f}, which is "
            f"${gap:,.2f} above your discretionary limit."
        ),
        rationale="Prediction indicates likely budget overrun if current behavior continues.",
        expected_impact_usd=round(gap, 2),
    )


def _make_trend_recommendation(trend_pct: float, recent_avg_spending: float) -> Optional[Recommendation]:
    """Recommend corrective action for sustained upward spending trend."""
    if trend_pct < 10.0:
        return None

    suggested_reduction = recent_avg_spending * 0.1
    return Recommendation(
        recommendation_type="trend_alert",
        priority="medium",
        title="Spending trend is rising",
        message=(
            f"Your latest monthly spending is {trend_pct:.1f}% higher than your recent baseline. "
            "A small cut can prevent this from compounding."
        ),
        rationale="Rising month-over-month spend often leads to future budget pressure.",
        expected_impact_usd=round(suggested_reduction, 2),
    )


def _make_category_recommendation(category_spending_df: pd.DataFrame) -> Optional[Recommendation]:
    """Recommend optimization in the top merchant category when concentration is high."""
    if category_spending_df.empty:
        return None

    top = category_spending_df.iloc[0]
    category_name = str(top["merchant_category"])
    category_spending = float(top["category_spending"])
    spending_share = float(top["spending_share"])

    # Trigger recommendation when top category is materially concentrated.
    if spending_share < 0.30:
        return None

    suggested_cut = category_spending * 0.15

    return Recommendation(
        recommendation_type="category_optimization",
        priority="medium",
        title=f"Optimize spending in {category_name}",
        message=(
            f"{category_name} accounts for {spending_share * 100:.1f}% of your recent spending. "
            "Reducing this category slightly can improve cash flow quickly."
        ),
        rationale="High category concentration is a practical leverage point for savings.",
        expected_impact_usd=round(suggested_cut, 2),
    )


def _make_income_ratio_recommendation(predicted_spending: float, monthly_income: float) -> Optional[Recommendation]:
    """Recommend precaution when projected spending is too high relative to income."""
    if monthly_income <= 0:
        return None

    spend_ratio = predicted_spending / monthly_income
    if spend_ratio < 0.80:
        return None

    reduction_target = max(0.0, predicted_spending - (monthly_income * 0.75))

    return Recommendation(
        recommendation_type="cashflow_safety",
        priority="high" if spend_ratio >= 0.90 else "medium",
        title="Protect monthly cash-flow buffer",
        message=(
            f"Your projected spending is {spend_ratio * 100:.1f}% of monthly income. "
            "Keeping it closer to 75% can improve savings and resilience."
        ),
        rationale="Lower spend-to-income ratio increases flexibility for goals and emergencies.",
        expected_impact_usd=round(reduction_target, 2),
    )


def _make_goal_recommendation(discretionary_limit: float, latest_spending: float) -> Optional[Recommendation]:
    """Suggest redirecting budget headroom to savings goals when available."""
    if discretionary_limit <= 0:
        return None

    headroom = discretionary_limit - latest_spending
    if headroom <= 0:
        return None

    transfer_amount = headroom * 0.5
    return Recommendation(
        recommendation_type="savings_goal",
        priority="low",
        title="Convert budget headroom into savings",
        message=(
            f"You are currently below your discretionary limit by about ${headroom:,.2f}. "
            "Automatically redirecting part of this amount can accelerate goals."
        ),
        rationale="Converting spare budget into savings improves long-term outcomes.",
        expected_impact_usd=round(transfer_amount, 2),
    )


def generate_personalized_recommendations(
    cleaned_df: pd.DataFrame,
    customer_id: int,
    predictor_artifacts: Optional[PredictorArtifacts] = None,
    max_recommendations: int = 5,
) -> List[Dict[str, object]]:
    """Generate personalized recommendations for one customer.

    Steps:
    1) Build customer monthly pattern metrics.
    2) Analyze recent merchant-category spending concentration.
    3) Predict next-month spending.
    4) Apply recommendation rules and prioritize top results.
    """
    _validate_customer_exists(cleaned_df, customer_id)

    monthly_snapshot = _customer_monthly_snapshot(cleaned_df, customer_id)
    if monthly_snapshot.empty:
        raise ValueError(f"No monthly history available for customer {customer_id}.")

    metrics = _calculate_pattern_metrics(monthly_snapshot)
    category_spending = _customer_category_spending(cleaned_df, customer_id)

    if predictor_artifacts is None:
        predictor_artifacts = train_spending_predictor(cleaned_df)

    predicted_spending = predict_customer_next_month_spending(
        cleaned_df=cleaned_df,
        customer_id=customer_id,
        artifacts=predictor_artifacts,
    )

    candidate_recommendations: List[Recommendation] = []

    forecast_reco = _make_forecast_vs_limit_recommendation(
        predicted_spending=predicted_spending,
        discretionary_limit=metrics["monthly_discretionary_limit"],
    )
    if forecast_reco is not None:
        candidate_recommendations.append(forecast_reco)

    trend_reco = _make_trend_recommendation(
        trend_pct=metrics["spending_trend_pct"],
        recent_avg_spending=metrics["recent_avg_spending"],
    )
    if trend_reco is not None:
        candidate_recommendations.append(trend_reco)

    category_reco = _make_category_recommendation(category_spending)
    if category_reco is not None:
        candidate_recommendations.append(category_reco)

    ratio_reco = _make_income_ratio_recommendation(
        predicted_spending=predicted_spending,
        monthly_income=metrics["monthly_income"],
    )
    if ratio_reco is not None:
        candidate_recommendations.append(ratio_reco)

    goal_reco = _make_goal_recommendation(
        discretionary_limit=metrics["monthly_discretionary_limit"],
        latest_spending=metrics["latest_spending"],
    )
    if goal_reco is not None:
        candidate_recommendations.append(goal_reco)

    priority_order = {"high": 0, "medium": 1, "low": 2}
    sorted_recommendations = sorted(
        candidate_recommendations,
        key=lambda recommendation: (
            priority_order.get(recommendation.priority, 9),
            -recommendation.expected_impact_usd,
        ),
    )

    # Add context fields and convert dataclasses to serializable dictionaries.
    output: List[Dict[str, object]] = []
    for recommendation in sorted_recommendations[:max_recommendations]:
        record = asdict(recommendation)
        record["customer_id"] = customer_id
        record["predicted_next_month_spending"] = round(predicted_spending, 2)
        record["latest_monthly_spending"] = round(metrics["latest_spending"], 2)
        output.append(record)

    return output


def run_recommendation_pipeline(
    customer_id: int,
    transaction_limit: Optional[int] = None,
    max_recommendations: int = 5,
) -> Dict[str, object]:
    """End-to-end helper to produce recommendations from raw project datasets."""
    cleaned_df = get_cleaned_dataframe(transaction_limit=transaction_limit)
    artifacts = train_spending_predictor(cleaned_df)

    recommendations = generate_personalized_recommendations(
        cleaned_df=cleaned_df,
        customer_id=customer_id,
        predictor_artifacts=artifacts,
        max_recommendations=max_recommendations,
    )

    return {
        "customer_id": customer_id,
        "recommendation_count": len(recommendations),
        "recommendations": recommendations,
        "model_mae": artifacts.mae,
        "model_rmse": artifacts.rmse,
    }


if __name__ == "__main__":
    # Demo run for local verification.
    demo_customer_id = 140
    result = run_recommendation_pipeline(
        customer_id=demo_customer_id,
        transaction_limit=50000,
        max_recommendations=5,
    )

    print("=== RECOMMENDATION OUTPUT ===")
    print(f"Customer: {result['customer_id']}")
    print(f"Recommendations: {result['recommendation_count']}")
    for index, recommendation in enumerate(result["recommendations"], start=1):
        print(f"\n{index}. {recommendation['title']} ({recommendation['priority']})")
        print(f"   {recommendation['message']}")
        print(f"   Expected impact: ${recommendation['expected_impact_usd']:,.2f}")
