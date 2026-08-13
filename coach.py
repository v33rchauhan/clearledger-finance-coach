"""AI Finance Coach module for ClearLedger.

This module provides a lightweight chatbot-style interface that answers
common personal-finance questions using:
- analytics outputs (what happened),
- prediction outputs (what is likely to happen),
- recommendation outputs (what to do next).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from analytics import (
    calculate_customer_transaction_summaries,
    calculate_monthly_discretionary_limit,
    calculate_monthly_income,
    calculate_monthly_spending,
    calculate_spending_by_merchant_category,
)
from predictor import (
    PredictorArtifacts,
    predict_customer_next_month_spending,
    train_spending_predictor,
)
from preprocess import get_cleaned_dataframe
from recommendations import generate_personalized_recommendations


@dataclass
class CoachResponse:
    """Structured response container for coach answers."""

    intent: str
    customer_id: int
    answer: str


class FinanceCoach:
    """Simple intent-driven finance coach.

    The coach loads cleaned data once, then answers user questions by
    combining metrics, forecasts, and recommendation rules.
    """

    def __init__(self, transaction_limit: Optional[int] = None) -> None:
        self.cleaned_df = get_cleaned_dataframe(transaction_limit=transaction_limit)
        self._predictor_artifacts: Optional[PredictorArtifacts] = None

    def _ensure_customer_exists(self, customer_id: int) -> None:
        """Raise clear error if customer is not present in current dataset."""
        available_ids = self.cleaned_df["client_id"].dropna().astype(int).unique()
        if customer_id not in available_ids:
            raise ValueError(f"Customer {customer_id} not found in the loaded dataset.")

    def _customer_transactions(self, customer_id: int) -> pd.DataFrame:
        """Return transaction rows for one customer."""
        return self.cleaned_df[self.cleaned_df["client_id"] == customer_id].copy()

    def _latest_month_value(self, dataframe: pd.DataFrame, value_column: str) -> float:
        """Extract the latest monthly metric value from a month-sorted DataFrame."""
        if dataframe.empty:
            return 0.0
        latest_row = dataframe.sort_values("month").iloc[-1]
        return float(latest_row[value_column])

    def _get_prediction(self, customer_id: int) -> float:
        """Predict next-month spending using cached model artifacts."""
        if self._predictor_artifacts is None:
            self._predictor_artifacts = train_spending_predictor(self.cleaned_df)

        return float(
            predict_customer_next_month_spending(
                cleaned_df=self.cleaned_df,
                customer_id=customer_id,
                artifacts=self._predictor_artifacts,
            )
        )

    def _get_top_categories(self, customer_df: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
        """Return top spending categories for a customer."""
        category_spending = calculate_spending_by_merchant_category(customer_df)
        if category_spending.empty:
            return category_spending
        return category_spending.head(top_n).reset_index(drop=True)

    def _get_customer_summary_metrics(self, customer_id: int) -> Dict[str, float]:
        """Compute core metrics used in multiple response templates."""
        customer_df = self._customer_transactions(customer_id)

        monthly_spending_df = calculate_monthly_spending(customer_df)
        monthly_income_df = calculate_monthly_income(customer_df)
        monthly_discretionary_df = calculate_monthly_discretionary_limit(customer_df)

        latest_spending = self._latest_month_value(monthly_spending_df, "monthly_spending")
        latest_income = self._latest_month_value(monthly_income_df, "monthly_income")
        latest_discretionary = self._latest_month_value(
            monthly_discretionary_df,
            "monthly_discretionary_limit",
        )

        return {
            "latest_spending": latest_spending,
            "latest_income": latest_income,
            "latest_discretionary": latest_discretionary,
        }

    def _detect_intent(self, question: str) -> str:
        """Map a user question to a supported finance intent."""
        text = question.lower().strip()

        if any(token in text for token in ["predict", "forecast", "next month", "future"]):
            return "prediction"
        if any(token in text for token in ["recommend", "advice", "suggest", "improve", "what should"]):
            return "recommendations"
        if any(token in text for token in ["category", "merchant", "where", "spending pattern", "spend on"]):
            return "categories"
        if any(token in text for token in ["budget", "limit", "overspend", "afford"]):
            return "budget"
        if any(token in text for token in ["summary", "overview", "status", "health"]):
            return "summary"
        if any(token in text for token in ["income", "cash flow", "savings rate"]):
            return "cashflow"

        return "summary"

    def _build_summary_answer(self, customer_id: int) -> str:
        """Generate overall financial snapshot response."""
        metrics = self._get_customer_summary_metrics(customer_id)
        predicted_spending = self._get_prediction(customer_id)
        over_under = predicted_spending - metrics["latest_discretionary"]

        if over_under > 0:
            budget_signal = (
                f"Projected next-month spending is about ${predicted_spending:,.2f}, "
                f"which is ${over_under:,.2f} above your discretionary limit."
            )
        else:
            budget_signal = (
                f"Projected next-month spending is about ${predicted_spending:,.2f}, "
                f"which is ${abs(over_under):,.2f} below your discretionary limit."
            )

        return (
            f"Financial summary for customer {customer_id}:\n"
            f"- Latest monthly spending: ${metrics['latest_spending']:,.2f}\n"
            f"- Latest monthly income (estimated): ${metrics['latest_income']:,.2f}\n"
            f"- Monthly discretionary limit: ${metrics['latest_discretionary']:,.2f}\n"
            f"- {budget_signal}"
        )

    def _build_budget_answer(self, customer_id: int) -> str:
        """Generate budget-focused response using actuals and forecast."""
        metrics = self._get_customer_summary_metrics(customer_id)
        predicted_spending = self._get_prediction(customer_id)

        current_gap = metrics["latest_spending"] - metrics["latest_discretionary"]
        projected_gap = predicted_spending - metrics["latest_discretionary"]

        return (
            f"Budget check for customer {customer_id}:\n"
            f"- Latest spending vs discretionary limit: ${metrics['latest_spending']:,.2f} vs ${metrics['latest_discretionary']:,.2f} "
            f"(gap: ${current_gap:,.2f})\n"
            f"- Forecast next-month spending: ${predicted_spending:,.2f} "
            f"(projected gap: ${projected_gap:,.2f})\n"
            f"- If projected gap stays positive, focus cuts on your top discretionary category first."
        )

    def _build_category_answer(self, customer_id: int) -> str:
        """Generate category-spending explanation with top categories."""
        customer_df = self._customer_transactions(customer_id)
        top_categories = self._get_top_categories(customer_df)

        if top_categories.empty:
            return f"No merchant-category spending data available for customer {customer_id}."

        lines = [f"Top spending categories for customer {customer_id}:"]
        for _, row in top_categories.iterrows():
            lines.append(
                f"- {row['merchant_category']}: ${float(row['total_spending']):,.2f}"
            )

        lines.append("Focus optimization efforts on the highest category for quickest impact.")
        return "\n".join(lines)

    def _build_prediction_answer(self, customer_id: int) -> str:
        """Generate forecast-focused response with context."""
        predicted_spending = self._get_prediction(customer_id)
        metrics = self._get_customer_summary_metrics(customer_id)

        return (
            f"Spending forecast for customer {customer_id}:\n"
            f"- Predicted next-month spending: ${predicted_spending:,.2f}\n"
            f"- Latest actual monthly spending: ${metrics['latest_spending']:,.2f}\n"
            f"- Monthly discretionary limit: ${metrics['latest_discretionary']:,.2f}\n"
            f"Use this forecast as an early warning to adjust category-level spend now."
        )

    def _build_cashflow_answer(self, customer_id: int) -> str:
        """Generate income/spending cash-flow response."""
        metrics = self._get_customer_summary_metrics(customer_id)

        net_cashflow = metrics["latest_income"] - metrics["latest_spending"]
        if metrics["latest_income"] > 0:
            savings_rate = net_cashflow / metrics["latest_income"]
        else:
            savings_rate = 0.0

        return (
            f"Cash-flow snapshot for customer {customer_id}:\n"
            f"- Monthly income (estimated): ${metrics['latest_income']:,.2f}\n"
            f"- Monthly spending: ${metrics['latest_spending']:,.2f}\n"
            f"- Net cash flow: ${net_cashflow:,.2f}\n"
            f"- Savings rate (approx): {savings_rate * 100:.1f}%"
        )

    def _build_recommendations_answer(self, customer_id: int) -> str:
        """Generate top personalized recommendations with expected impact."""
        if self._predictor_artifacts is None:
            self._predictor_artifacts = train_spending_predictor(self.cleaned_df)

        recommendations = generate_personalized_recommendations(
            cleaned_df=self.cleaned_df,
            customer_id=customer_id,
            predictor_artifacts=self._predictor_artifacts,
            max_recommendations=3,
        )

        if not recommendations:
            return (
                f"No high-priority recommendations were triggered for customer {customer_id}. "
                "Your current spending pattern appears stable."
            )

        lines = [f"Top personalized recommendations for customer {customer_id}:"]
        for index, recommendation in enumerate(recommendations, start=1):
            lines.append(
                f"{index}. {recommendation['title']} ({recommendation['priority']}) - "
                f"Expected impact: ${float(recommendation['expected_impact_usd']):,.2f}"
            )
            lines.append(f"   {recommendation['message']}")

        return "\n".join(lines)

    def answer_question(self, customer_id: int, question: str) -> CoachResponse:
        """Answer a user's finance question using relevant module outputs."""
        self._ensure_customer_exists(customer_id)
        intent = self._detect_intent(question)

        intent_handlers = {
            "summary": self._build_summary_answer,
            "budget": self._build_budget_answer,
            "categories": self._build_category_answer,
            "prediction": self._build_prediction_answer,
            "cashflow": self._build_cashflow_answer,
            "recommendations": self._build_recommendations_answer,
        }

        answer_builder = intent_handlers.get(intent, self._build_summary_answer)
        answer_text = answer_builder(customer_id)

        return CoachResponse(
            intent=intent,
            customer_id=customer_id,
            answer=answer_text,
        )


def answer_common_financial_question(
    customer_id: int,
    question: str,
    transaction_limit: Optional[int] = None,
) -> Dict[str, object]:
    """Convenience wrapper for one-off chatbot-style usage.

    Returns a serializable dictionary suitable for API/UI layers.
    """
    coach = FinanceCoach(transaction_limit=transaction_limit)
    response = coach.answer_question(customer_id=customer_id, question=question)

    return {
        "intent": response.intent,
        "customer_id": response.customer_id,
        "question": question,
        "answer": response.answer,
    }


if __name__ == "__main__":
    # Demo prompts for local verification.
    demo_customer_id = 140
    demo_questions: List[str] = [
        "Give me a financial summary",
        "Will I overspend next month?",
        "Where is my money going?",
        "What should I do to improve my finances?",
    ]

    coach = FinanceCoach(transaction_limit=None)
    for prompt in demo_questions:
        result = coach.answer_question(demo_customer_id, prompt)
        print("\n=== QUESTION ===")
        print(prompt)
        print("=== ANSWER ===")
        print(result.answer)
