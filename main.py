"""Comprehensive workflow demo for ClearLedger Personal Finance Coach.

This script demonstrates the full backend pipeline end-to-end:
1) Data loading
2) Preprocessing
3) Analytics
4) Prediction
5) Recommendations
6) Chatbot interaction

Run examples:
- python main.py
- python main.py --transaction-limit 50000
- python main.py --customer-id 140 --interactive-chat
"""

from __future__ import annotations

import argparse
from typing import Dict, Optional

import pandas as pd

from analytics import (
    calculate_customer_transaction_summaries,
    calculate_monthly_discretionary_limit,
    calculate_monthly_income,
    calculate_monthly_spending,
    calculate_spending_by_merchant_category,
)
from coach import FinanceCoach
from load_data import load_all_dataframes
from predictor import (
    build_monthly_customer_features,
    predict_customer_next_month_spending,
    train_spending_predictor,
)
from preprocess import get_cleaned_dataframe
from recommendations import generate_personalized_recommendations


def print_section(title: str) -> None:
    """Print a readable section header for workflow steps."""
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def format_currency(value: float) -> str:
    """Format a numeric value as USD currency."""
    return f"${value:,.2f}"


def choose_sample_customer(cleaned_df: pd.DataFrame) -> int:
    """Select a customer with enough monthly history for lag-based prediction."""
    monthly = build_monthly_customer_features(cleaned_df)
    history_counts = (
        monthly.groupby("client_id")["month"]
        .nunique()
        .reset_index(name="month_count")
        .sort_values(["month_count", "client_id"], ascending=[False, True])
    )

    eligible = history_counts[history_counts["month_count"] >= 4]
    if eligible.empty:
        raise ValueError(
            "No customer has enough monthly history for prediction/recommendation demo."
        )

    return int(eligible.iloc[0]["client_id"])


def run_data_loading_step(transaction_limit: Optional[int]) -> Dict[str, pd.DataFrame]:
    """Load raw source datasets and show quick validation output."""
    print_section("1) DATA LOADING")
    raw = load_all_dataframes(transaction_limit=transaction_limit)

    for name, df in raw.items():
        print(f"{name:12s} -> shape={df.shape}")
        print(df.head(2))
        print("-" * 40)

    return raw


def run_preprocessing_step(transaction_limit: Optional[int]) -> pd.DataFrame:
    """Preprocess and merge datasets into one analytics-ready DataFrame."""
    print_section("2) PREPROCESSING")
    cleaned_df = get_cleaned_dataframe(transaction_limit=transaction_limit)

    print(f"Cleaned dataset shape: {cleaned_df.shape}")
    print(f"Columns ({len(cleaned_df.columns)}):")
    print(cleaned_df.columns.tolist())
    print("\nSample rows:")
    print(cleaned_df.head(5))

    return cleaned_df


def run_analytics_step(cleaned_df: pd.DataFrame, customer_id: int) -> Dict[str, pd.DataFrame]:
    """Run analytics metrics for the selected customer."""
    print_section("3) ANALYTICS")
    customer_df = cleaned_df[cleaned_df["client_id"] == customer_id].copy()

    monthly_spending = calculate_monthly_spending(customer_df)
    monthly_income = calculate_monthly_income(customer_df)
    monthly_discretionary = calculate_monthly_discretionary_limit(customer_df)
    category_spending = calculate_spending_by_merchant_category(customer_df)
    customer_summary = calculate_customer_transaction_summaries(customer_df)

    outputs = {
        "monthly_spending": monthly_spending,
        "monthly_income": monthly_income,
        "monthly_discretionary_limit": monthly_discretionary,
        "spending_by_merchant_category": category_spending,
        "customer_transaction_summary": customer_summary,
    }

    for name, df in outputs.items():
        print(f"\n{name}: shape={df.shape}")
        print(df.head(5))

    return outputs


def run_prediction_step(cleaned_df: pd.DataFrame, customer_id: int) -> Dict[str, object]:
    """Train spending predictor and forecast next-month spending."""
    print_section("4) PREDICTION")

    artifacts = train_spending_predictor(cleaned_df)
    predicted = predict_customer_next_month_spending(
        cleaned_df=cleaned_df,
        customer_id=customer_id,
        artifacts=artifacts,
    )

    print(f"Customer ID: {customer_id}")
    print(f"Predicted next-month spending: {format_currency(predicted)}")
    print(f"Model MAE: {format_currency(artifacts.mae)}")
    print(f"Model RMSE: {format_currency(artifacts.rmse)}")
    print(f"Train months: {artifacts.train_months[:3]} ... {artifacts.train_months[-3:]}")
    print(f"Test months:  {artifacts.test_months}")

    return {"artifacts": artifacts, "predicted_spending": predicted}


def run_recommendation_step(
    cleaned_df: pd.DataFrame,
    customer_id: int,
    predictor_artifacts,
) -> list[dict]:
    """Generate personalized recommendations using patterns + forecast."""
    print_section("5) RECOMMENDATIONS")

    recommendations = generate_personalized_recommendations(
        cleaned_df=cleaned_df,
        customer_id=customer_id,
        predictor_artifacts=predictor_artifacts,
        max_recommendations=5,
    )

    if not recommendations:
        print("No recommendations triggered for this customer.")
        return recommendations

    for index, rec in enumerate(recommendations, start=1):
        print(f"\n{index}. {rec['title']} ({rec['priority']})")
        print(f"   Type: {rec['recommendation_type']}")
        print(f"   Message: {rec['message']}")
        print(f"   Why: {rec['rationale']}")
        print(f"   Expected impact: {format_currency(float(rec['expected_impact_usd']))}")

    return recommendations


def run_chatbot_step(customer_id: int, transaction_limit: Optional[int], interactive: bool) -> None:
    """Demonstrate chatbot responses backed by analytics/prediction/recommendations."""
    print_section("6) CHATBOT INTERACTION")

    coach = FinanceCoach(transaction_limit=transaction_limit)
    demo_questions = [
        "Give me a financial summary",
        "Will I overspend next month?",
        "Where is my money going?",
        "What should I do to improve my finances?",
    ]

    print("Sample chatbot Q&A:")
    for question in demo_questions:
        response = coach.answer_question(customer_id=customer_id, question=question)
        print(f"\nQ: {question}")
        print(f"A ({response.intent}):\n{response.answer}")

    if interactive:
        print("\nInteractive mode: type questions (type 'exit' to quit)")
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                print("\nInput stream closed. Exiting chat.")
                break

            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "q"}:
                print("Goodbye.")
                break

            response = coach.answer_question(customer_id=customer_id, question=user_input)
            print(f"Coach ({response.intent}):\n{response.answer}\n")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for demo customization."""
    parser = argparse.ArgumentParser(
        description="Run the complete ClearLedger Personal Finance Coach workflow demo."
    )
    parser.add_argument(
        "--transaction-limit",
        type=int,
        default=None,
        help="Optional row limit for faster demo runs.",
    )
    parser.add_argument(
        "--customer-id",
        type=int,
        default=None,
        help="Optional specific customer ID. If omitted, a suitable sample is auto-selected.",
    )
    parser.add_argument(
        "--interactive-chat",
        action="store_true",
        help="Enable interactive chatbot loop after sample Q&A.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the full project workflow from raw data to AI coach interaction."""
    args = parse_args()

    # 1) Data loading preview.
    _ = run_data_loading_step(transaction_limit=args.transaction_limit)

    # 2) Preprocessing pipeline.
    cleaned_df = run_preprocessing_step(transaction_limit=args.transaction_limit)

    # Choose customer context.
    customer_id = args.customer_id if args.customer_id is not None else choose_sample_customer(cleaned_df)
    print(f"\nUsing customer_id={customer_id} for downstream analytics/predictions.")

    # 3) Analytics outputs.
    _ = run_analytics_step(cleaned_df, customer_id)

    # 4) Prediction output.
    prediction_result = run_prediction_step(cleaned_df, customer_id)

    # 5) Recommendations output.
    _ = run_recommendation_step(
        cleaned_df=cleaned_df,
        customer_id=customer_id,
        predictor_artifacts=prediction_result["artifacts"],
    )

    # 6) Chatbot responses backed by all previous modules.
    run_chatbot_step(
        customer_id=customer_id,
        transaction_limit=args.transaction_limit,
        interactive=args.interactive_chat,
    )

    print_section("WORKFLOW COMPLETE")
    print("The end-to-end Personal Finance Coach demo executed successfully.")


if __name__ == "__main__":
    main()
