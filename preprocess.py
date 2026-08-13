"""Preprocessing utilities for ClearLedger transaction analytics.

This module:
1) Cleans and standardizes transaction amount/date fields.
2) Merges transactions with user, card, and MCC metadata.
3) Returns one analytics-ready DataFrame.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from load_data import load_all_dataframes


def clean_transaction_amounts(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure transaction amount is numeric and remove rows without a valid amount."""
    cleaned = transactions_df.copy()
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")

    # Rows with missing amount cannot be used for spend analytics.
    cleaned = cleaned.dropna(subset=["amount"]).copy()
    return cleaned


def ensure_transaction_dates(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure transaction date is datetime and drop rows with invalid dates."""
    cleaned = transactions_df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    # Remove records with invalid dates because time-based analysis depends on this.
    cleaned = cleaned.dropna(subset=["date"]).copy()
    return cleaned


def merge_datasets(
    transactions_df: pd.DataFrame,
    users_df: pd.DataFrame,
    cards_df: pd.DataFrame,
    mcc_codes_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge transactions with users, cards, and MCC descriptions."""
    merged = transactions_df.copy()

    # Prefix user fields to keep column meanings clear after merge.
    users_enriched = users_df.rename(columns={col: f"user_{col}" for col in users_df.columns if col != "id"})
    users_enriched = users_enriched.rename(columns={"id": "user_id"})

    # Prefix card fields for the same reason.
    cards_enriched = cards_df.rename(columns={col: f"card_{col}" for col in cards_df.columns if col != "id"})
    cards_enriched = cards_enriched.rename(columns={"id": "card_id_ref"})

    merged = merged.merge(
        users_enriched,
        how="left",
        left_on="client_id",
        right_on="user_id",
    )

    merged = merged.merge(
        cards_enriched,
        how="left",
        left_on="card_id",
        right_on="card_id_ref",
    )

    merged = merged.merge(mcc_codes_df, how="left", on="mcc")

    return merged


def get_cleaned_dataframe(transaction_limit: Optional[int] = None) -> pd.DataFrame:
    """Load raw datasets, preprocess them, and return analytics-ready transactions.

    Args:
        transaction_limit: Optional row cap for faster local iteration.

    Returns:
        A merged and cleaned DataFrame ready for downstream analytics modules.
    """
    dataframes = load_all_dataframes(transaction_limit=transaction_limit)

    transactions_df = dataframes["transactions"]
    users_df = dataframes["users"]
    cards_df = dataframes["cards"]
    mcc_codes_df = dataframes["mcc_codes"]

    transactions_df = clean_transaction_amounts(transactions_df)
    transactions_df = ensure_transaction_dates(transactions_df)

    cleaned_df = merge_datasets(
        transactions_df=transactions_df,
        users_df=users_df,
        cards_df=cards_df,
        mcc_codes_df=mcc_codes_df,
    )

    # Stable ordering helps reproducibility for analytics and debugging.
    cleaned_df = cleaned_df.sort_values(["date", "id"]).reset_index(drop=True)
    return cleaned_df


if __name__ == "__main__":
    preview_df = get_cleaned_dataframe(transaction_limit=5000)
    print(f"Cleaned dataset shape: {preview_df.shape}")
    print(preview_df.head(5))
