"""Analytics module for ClearLedger personal finance dashboard metrics.

This module calculates high-value financial summaries from the cleaned,
merged transaction dataset produced by `preprocess.get_cleaned_dataframe`.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import pandas as pd

from preprocess import get_cleaned_dataframe


# Shared column names used across analytics functions.
DATE_COLUMN = "date"
MONTH_COLUMN = "month"
CLIENT_ID_COLUMN = "client_id"
AMOUNT_COLUMN = "amount"


def _ensure_columns(dataframe: pd.DataFrame, required: Iterable[str], context: str) -> None:
    """Validate required columns before running an analytics calculation."""
    missing = [column for column in required if column not in dataframe.columns]
    if missing:
        raise ValueError(f"Missing columns for {context}: {missing}")


def _add_month_column(dataframe: pd.DataFrame, date_column: str = DATE_COLUMN) -> pd.DataFrame:
    """Return a copy with a normalized `month` column (YYYY-MM)."""
    df = dataframe.copy()
    df[date_column] = pd.to_datetime(df[date_column], errors="coerce")
    df = df.dropna(subset=[date_column]).copy()
    df[MONTH_COLUMN] = df[date_column].dt.to_period("M").astype(str)
    return df


def _sum_unique_client_metric_by_month(
    dataframe: pd.DataFrame,
    value_column: str,
    output_column: str,
) -> pd.DataFrame:
    """Sum a user-level monthly metric without transaction duplication.

    Some user fields (e.g., yearly income, discretionary limits) repeat on every
    transaction row. This helper keeps one value per (month, client_id) before
    monthly aggregation.
    """
    base = (
        dataframe[[MONTH_COLUMN, CLIENT_ID_COLUMN, value_column]]
        .dropna(subset=[CLIENT_ID_COLUMN, value_column])
        .drop_duplicates(subset=[MONTH_COLUMN, CLIENT_ID_COLUMN])
        .copy()
    )

    return (
        base.groupby(MONTH_COLUMN, as_index=False)[value_column]
        .sum(min_count=1)
        .rename(columns={value_column: output_column})
        .sort_values(MONTH_COLUMN)
        .reset_index(drop=True)
    )


def calculate_monthly_spending(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate total spending per month across all customers.

    Why useful:
    - Core trend metric for a finance dashboard.
    - Helps detect spending growth/decline month over month.
    """
    _ensure_columns(cleaned_df, [DATE_COLUMN, AMOUNT_COLUMN], "monthly spending")
    df = _add_month_column(cleaned_df)

    return (
        df.groupby(MONTH_COLUMN, as_index=False)[AMOUNT_COLUMN]
        .sum(min_count=1)
        .rename(columns={AMOUNT_COLUMN: "monthly_spending"})
        .sort_values(MONTH_COLUMN)
        .reset_index(drop=True)
    )


def calculate_monthly_income(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Estimate monthly income from user yearly income values.

    Implementation note:
    - Income fields are user-level and repeated across transactions.
    - To avoid double counting, we take one income record per (month, client_id).
    - Monthly income is derived as `user_yearly_income / 12`.
    """
    income_column = "user_yearly_income"
    _ensure_columns(cleaned_df, [DATE_COLUMN, CLIENT_ID_COLUMN, income_column], "monthly income")

    df = _add_month_column(cleaned_df)
    df = df[[MONTH_COLUMN, CLIENT_ID_COLUMN, income_column]].copy()
    df["monthly_income"] = df[income_column] / 12.0

    return _sum_unique_client_metric_by_month(
        dataframe=df,
        value_column="monthly_income",
        output_column="monthly_income",
    )


def calculate_monthly_discretionary_limit(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate total monthly discretionary budget capacity.

    Uses each user's `user_monthly_discretionary_limits`, deduplicated per
    (month, client_id) so transaction volume does not inflate totals.
    """
    discretionary_column = "user_monthly_discretionary_limits"
    _ensure_columns(
        cleaned_df,
        [DATE_COLUMN, CLIENT_ID_COLUMN, discretionary_column],
        "monthly discretionary limit",
    )
    df = _add_month_column(cleaned_df)

    return _sum_unique_client_metric_by_month(
        dataframe=df,
        value_column=discretionary_column,
        output_column="monthly_discretionary_limit",
    )


def calculate_spending_by_merchant_category(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate spending totals by merchant category (MCC description).

    This reveals where money is being spent and is useful for category charts
    and coaching recommendations.
    """
    _ensure_columns(cleaned_df, [AMOUNT_COLUMN, "mcc", "mcc_description"], "spending by merchant category")

    df = cleaned_df.copy()
    df["merchant_category"] = df["mcc_description"].fillna("Unknown")

    return (
        df.groupby(["mcc", "merchant_category"], as_index=False)[AMOUNT_COLUMN]
        .sum(min_count=1)
        .rename(columns={AMOUNT_COLUMN: "total_spending"})
        .sort_values("total_spending", ascending=False)
        .reset_index(drop=True)
    )


def calculate_customer_transaction_summaries(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Create per-customer transaction summaries for profile-level analytics.

    Output includes:
    - transaction_count
    - total_spending
    - average_transaction_amount
    - first_transaction_date
    - last_transaction_date
    """
    _ensure_columns(cleaned_df, [CLIENT_ID_COLUMN, DATE_COLUMN, AMOUNT_COLUMN, "id"], "customer transaction summaries")

    df = cleaned_df.copy()
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df = df.dropna(subset=[CLIENT_ID_COLUMN, DATE_COLUMN, AMOUNT_COLUMN]).copy()

    return (
        df.groupby(CLIENT_ID_COLUMN, as_index=False)
        .agg(
            transaction_count=("id", "count"),
            total_spending=(AMOUNT_COLUMN, "sum"),
            average_transaction_amount=(AMOUNT_COLUMN, "mean"),
            first_transaction_date=(DATE_COLUMN, "min"),
            last_transaction_date=(DATE_COLUMN, "max"),
        )
        .sort_values("total_spending", ascending=False)
        .reset_index(drop=True)
    )


def run_dashboard_analytics(transaction_limit: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    """Run all requested analytics metrics in one call.

    Args:
        transaction_limit: Optional row limit for faster development runs.

    Returns:
        Dictionary of analytics-ready DataFrames keyed by metric name.
    """
    cleaned_df = get_cleaned_dataframe(transaction_limit=transaction_limit)

    return {
        "monthly_spending": calculate_monthly_spending(cleaned_df),
        "monthly_income": calculate_monthly_income(cleaned_df),
        "monthly_discretionary_limit": calculate_monthly_discretionary_limit(cleaned_df),
        "spending_by_merchant_category": calculate_spending_by_merchant_category(cleaned_df),
        "customer_transaction_summaries": calculate_customer_transaction_summaries(cleaned_df),
    }


if __name__ == "__main__":
    analytics_outputs = run_dashboard_analytics(transaction_limit=5000)
    for metric_name, metric_df in analytics_outputs.items():
        print(f"\n=== {metric_name} ===")
        print(f"Shape: {metric_df.shape}")
        print(metric_df.head(5))
