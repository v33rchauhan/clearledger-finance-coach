"""Pandas-based dataset loader for ClearLedger.

This module is the single entry point for loading raw files from `data/`
into clean `pandas.DataFrame` objects that are ready for preprocessing,
analytics, visualization, and ML feature engineering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional, Union

import json
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


@dataclass(frozen=True)
class DatasetPaths:
    """Container for dataset file locations."""

    users: Path = DATA_DIR / "users.csv"
    cards: Path = DATA_DIR / "cards.csv"
    transactions: Path = DATA_DIR / "transactions.csv"
    mcc_codes: Path = DATA_DIR / "mcc_codes.json"


# Expected schema contracts for early failure when source files change.
REQUIRED_COLUMNS: Dict[str, list[str]] = {
    "users": [
        "id",
        "current_age",
        "retirement_age",
        "birth_year",
        "birth_month",
        "gender",
        "address",
        "latitude",
        "longitude",
        "per_capita_income",
        "yearly_income",
        "total_debt",
        "credit_score",
        "num_credit_cards",
        "monthly_discretionary_limits",
    ],
    "cards": [
        "id",
        "client_id",
        "card_brand",
        "card_type",
        "card_number",
        "expires",
        "cvv",
        "has_chip",
        "num_cards_issued",
        "credit_limit",
        "acct_open_date",
        "year_pin_last_changed",
        "card_on_dark_web",
    ],
    "transactions": [
        "id",
        "date",
        "client_id",
        "card_id",
        "amount",
        "use_chip",
        "merchant_id",
        "merchant_city",
        "merchant_state",
        "zip",
        "mcc",
        "errors",
    ],
}


def _validate_columns(df: pd.DataFrame, required: list[str], source_name: str) -> None:
    """Raise a clear error if required columns are missing."""
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {source_name}: {missing}")


def _currency_to_float(series: pd.Series) -> pd.Series:
    """Convert '$1,234 ' style values to float."""
    cleaned = (
        series.astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce").astype("Float64")


def _yes_no_to_bool(series: pd.Series) -> pd.Series:
    """Convert yes/no-like text values to pandas nullable booleans."""
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.map({"yes": True, "y": True, "true": True, "1": True,
                           "no": False, "n": False, "false": False, "0": False}).astype("boolean")


def _read_csv(path: Path, *, dtype: Optional[Dict[str, str]] = None, parse_dates: Optional[list[str]] = None) -> pd.DataFrame:
    """Read a CSV file with consistent defaults."""
    return pd.read_csv(path, dtype=dtype, parse_dates=parse_dates, low_memory=False)


def load_users_df(paths: DatasetPaths = DatasetPaths()) -> pd.DataFrame:
    """Load `users.csv` and normalize numeric/currency fields."""
    df = _read_csv(paths.users)
    _validate_columns(df, REQUIRED_COLUMNS["users"], paths.users.name)

    currency_columns = ["per_capita_income", "yearly_income", "total_debt", "monthly_discretionary_limits"]
    for column in currency_columns:
        df[column] = _currency_to_float(df[column])

    numeric_columns = ["id", "current_age", "retirement_age", "birth_year", "birth_month", "credit_score", "num_credit_cards"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    return df


def load_cards_df(paths: DatasetPaths = DatasetPaths()) -> pd.DataFrame:
    """Load `cards.csv` and normalize types."""
    df = _read_csv(paths.cards, dtype={"card_number": "string", "cvv": "string"})
    _validate_columns(df, REQUIRED_COLUMNS["cards"], paths.cards.name)

    df["has_chip"] = _yes_no_to_bool(df["has_chip"])
    df["card_on_dark_web"] = _yes_no_to_bool(df["card_on_dark_web"])
    df["credit_limit"] = _currency_to_float(df["credit_limit"])

    numeric_columns = ["id", "client_id", "num_cards_issued", "year_pin_last_changed"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")

    return df


def load_transactions_df(
    paths: DatasetPaths = DatasetPaths(),
    *,
    limit: Optional[int] = None,
    chunksize: Optional[int] = None,
) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
    """Load `transactions.csv` with optional row limit or chunked iteration.

    Use cases:
    - Full DataFrame for medium-size analyses.
    - `limit` for fast development/debug loops.
    - `chunksize` for memory-safe processing on large data.
    """

    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if chunksize is not None and chunksize <= 0:
        raise ValueError("chunksize must be positive")

    read_options = {
        "parse_dates": ["date"],
        "dtype": {"zip": "string"},
        "nrows": limit,
        "low_memory": False,
    }

    if chunksize is not None:
        def _normalized_chunks() -> Iterator[pd.DataFrame]:
            with pd.read_csv(paths.transactions, chunksize=chunksize, **read_options) as iterator:
                for chunk in iterator:
                    _validate_columns(chunk, REQUIRED_COLUMNS["transactions"], paths.transactions.name)
                    yield _normalize_transactions(chunk)

        return _normalized_chunks()

    df = pd.read_csv(paths.transactions, **read_options)
    _validate_columns(df, REQUIRED_COLUMNS["transactions"], paths.transactions.name)
    return _normalize_transactions(df)


def _normalize_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize transactions DataFrame fields."""
    df = df.copy()

    df["amount"] = _currency_to_float(df["amount"])

    numeric_columns = ["id", "client_id", "card_id", "merchant_id", "mcc"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")

    if "zip" in df.columns:
        # Keep ZIP as string to preserve leading zeros.
        df["zip"] = df["zip"].astype("string")

    text_columns = ["use_chip", "merchant_city", "merchant_state", "errors"]
    for column in text_columns:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()

    return df


def load_mcc_codes_df(paths: DatasetPaths = DatasetPaths()) -> pd.DataFrame:
    """Load `mcc_codes.json` into a tidy DataFrame with columns [mcc, mcc_description]."""
    with paths.mcc_codes.open("r", encoding="utf-8") as file:
        mapping = json.load(file)

    df = pd.DataFrame(
        {
            "mcc": pd.Series(mapping.keys(), dtype="string"),
            "mcc_description": pd.Series(mapping.values(), dtype="string"),
        }
    )
    df["mcc"] = pd.to_numeric(df["mcc"], errors="coerce").astype("Int64")
    return df


def load_all_dataframes(
    *,
    paths: DatasetPaths = DatasetPaths(),
    transaction_limit: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Load all datasets at once for preprocessing and analytics modules."""
    return {
        "users": load_users_df(paths),
        "cards": load_cards_df(paths),
        "transactions": load_transactions_df(paths, limit=transaction_limit),
        "mcc_codes": load_mcc_codes_df(paths),
    }


if __name__ == "__main__":
    # Lightweight smoke run for local validation.
    dataframes = load_all_dataframes(transaction_limit=1000)
    for name, dataframe in dataframes.items():
        print(f"{name}: {len(dataframe)} rows, {len(dataframe.columns)} columns")
