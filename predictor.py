"""Prediction module for ClearLedger monthly spending forecasts.

This module trains a supervised machine-learning model to predict a
customer's next-month total spending based on cleaned, merged financial data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from preprocess import get_cleaned_dataframe


# Column constants keep feature engineering readable and maintainable.
CLIENT_ID_COLUMN = "client_id"
DATE_COLUMN = "date"
AMOUNT_COLUMN = "amount"
MONTH_COLUMN = "month"
TARGET_COLUMN = "next_month_spending"


# Features used by the model for training and prediction.
FEATURE_COLUMNS: List[str] = [
    "monthly_spending",
    "lag_1_spending",
    "lag_2_spending",
    "lag_3_spending",
    "transaction_count",
    "average_transaction_amount",
    "distinct_merchant_count",
    "distinct_mcc_count",
    "online_transaction_ratio",
    "monthly_income",
    "monthly_discretionary_limit",
    "credit_score",
    "total_debt",
    "credit_limit_mean",
    "month_sin",
    "month_cos",
]


@dataclass(frozen=True)
class PredictorConfig:
    """Configuration for model training and forecasting behavior."""

    lag_months: Tuple[int, ...] = (1, 2, 3)
    test_fraction: float = 0.2
    random_state: int = 42
    learning_rate: float = 0.05
    max_depth: int = 6
    max_iter: int = 300


@dataclass
class PredictorArtifacts:
    """Container for trained model, feature metadata, and evaluation metrics."""

    model: HistGradientBoostingRegressor
    train_months: List[str]
    test_months: List[str]
    feature_columns: List[str]
    feature_medians: Dict[str, float]
    monthly_supervised_df: pd.DataFrame
    mae: float
    rmse: float


DEFAULT_CONFIG = PredictorConfig()


def _ensure_required_columns(dataframe: pd.DataFrame, required: List[str], context: str) -> None:
    """Validate required columns before running a prediction step."""
    missing = [column for column in required if column not in dataframe.columns]
    if missing:
        raise ValueError(f"Missing columns for {context}: {missing}")


def _prepare_feature_matrix(
    dataframe: pd.DataFrame,
    *,
    feature_columns: List[str],
    fill_values: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Create numeric model features and apply consistent missing-value handling.

    When `fill_values` is None, medians are learned from the provided DataFrame.
    When `fill_values` is provided, those medians are reused (inference-time).
    """
    features = dataframe[feature_columns].copy()

    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    if fill_values is None:
        medians: Dict[str, float] = {}
        for column in feature_columns:
            median_value = features[column].dropna().median()
            medians[column] = 0.0 if pd.isna(median_value) else float(median_value)
    else:
        medians = fill_values

    for column in feature_columns:
        fallback = medians.get(column, 0.0)
        if np.isnan(fallback):
            fallback = 0.0
        features[column] = features[column].fillna(fallback)

    return features, medians


def build_monthly_customer_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction-level data into customer-month features.

    Each output row represents one customer in one month. This is the base
    table used for machine learning.
    """
    required = [
        DATE_COLUMN,
        CLIENT_ID_COLUMN,
        AMOUNT_COLUMN,
        "id",
        "merchant_id",
        "mcc",
        "use_chip",
        "user_yearly_income",
        "user_monthly_discretionary_limits",
        "user_credit_score",
        "user_total_debt",
        "card_credit_limit",
    ]
    _ensure_required_columns(cleaned_df, required, "monthly feature engineering")

    df = cleaned_df.copy()
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df = df.dropna(subset=[DATE_COLUMN, CLIENT_ID_COLUMN, AMOUNT_COLUMN]).copy()

    # Month key for grouped time-series features.
    df[MONTH_COLUMN] = df[DATE_COLUMN].dt.to_period("M")

    # Binary signal: online vs non-online usage pattern.
    df["is_online"] = (
        df["use_chip"]
        .astype("string")
        .str.lower()
        .str.contains("online", na=False)
    )

    monthly = (
        df.groupby([CLIENT_ID_COLUMN, MONTH_COLUMN], as_index=False)
        .agg(
            monthly_spending=(AMOUNT_COLUMN, "sum"),
            transaction_count=("id", "count"),
            average_transaction_amount=(AMOUNT_COLUMN, "mean"),
            distinct_merchant_count=("merchant_id", "nunique"),
            distinct_mcc_count=("mcc", "nunique"),
            online_transaction_ratio=("is_online", "mean"),
            monthly_income=("user_yearly_income", "first"),
            monthly_discretionary_limit=("user_monthly_discretionary_limits", "first"),
            credit_score=("user_credit_score", "first"),
            total_debt=("user_total_debt", "first"),
            credit_limit_mean=("card_credit_limit", "mean"),
        )
        .sort_values([CLIENT_ID_COLUMN, MONTH_COLUMN])
        .reset_index(drop=True)
    )

    # Convert yearly income to monthly scale.
    monthly["monthly_income"] = monthly["monthly_income"] / 12.0

    # Seasonal encoding captures cyclical month effects smoothly.
    month_number = monthly[MONTH_COLUMN].dt.month.astype("int64")
    monthly["month_sin"] = np.sin(2.0 * np.pi * month_number / 12.0)
    monthly["month_cos"] = np.cos(2.0 * np.pi * month_number / 12.0)

    return monthly


def add_lag_and_target_columns(
    monthly_df: pd.DataFrame,
    lag_months: Tuple[int, ...] = DEFAULT_CONFIG.lag_months,
) -> pd.DataFrame:
    """Add historical lag features and next-month target per customer.

    Lags help the model learn spending momentum, while target is the value to
    predict: next month's total spending.
    """
    df = monthly_df.copy()
    df = df.sort_values([CLIENT_ID_COLUMN, MONTH_COLUMN]).reset_index(drop=True)

    for lag in lag_months:
        df[f"lag_{lag}_spending"] = df.groupby(CLIENT_ID_COLUMN)["monthly_spending"].shift(lag)

    # Shift backward so each row learns to predict the following month.
    df[TARGET_COLUMN] = df.groupby(CLIENT_ID_COLUMN)["monthly_spending"].shift(-1)
    return df


def build_training_dataset(
    cleaned_df: pd.DataFrame,
    config: PredictorConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Create the final supervised modeling dataset with features + target."""
    monthly = build_monthly_customer_features(cleaned_df)
    supervised = add_lag_and_target_columns(monthly, lag_months=config.lag_months)

    # Keep rows with a known target; features are imputed later.
    training_df = supervised.dropna(subset=[TARGET_COLUMN]).copy()
    return training_df


def _time_based_train_test_split(
    training_df: pd.DataFrame,
    test_fraction: float = DEFAULT_CONFIG.test_fraction,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """Split by time (not random) to mimic real forecasting conditions."""
    unique_months = sorted(training_df[MONTH_COLUMN].astype(str).unique().tolist())
    if len(unique_months) < 2:
        raise ValueError("Not enough monthly history to create train/test split.")

    test_month_count = max(1, int(np.ceil(len(unique_months) * test_fraction)))
    test_months = unique_months[-test_month_count:]
    train_months = unique_months[:-test_month_count]

    if not train_months:
        raise ValueError("Train split is empty. Increase data size or adjust test_fraction.")

    month_text = training_df[MONTH_COLUMN].astype(str)
    train_df = training_df[month_text.isin(train_months)].copy()
    test_df = training_df[month_text.isin(test_months)].copy()

    return train_df, test_df, train_months, test_months


def train_spending_predictor(
    cleaned_df: pd.DataFrame,
    config: PredictorConfig = DEFAULT_CONFIG,
) -> PredictorArtifacts:
    """Train a gradient boosting regressor and return model artifacts.

    Prediction logic:
    - Build customer-month feature rows.
    - Use historical lags + behavior features.
    - Learn mapping to next-month spending.
    """
    training_df = build_training_dataset(cleaned_df, config=config)
    if training_df.empty:
        raise ValueError("Training dataset is empty after preprocessing and lag generation.")

    train_df, test_df, train_months, test_months = _time_based_train_test_split(
        training_df,
        test_fraction=config.test_fraction,
    )

    x_train, feature_medians = _prepare_feature_matrix(train_df, feature_columns=FEATURE_COLUMNS)
    x_test, _ = _prepare_feature_matrix(
        test_df,
        feature_columns=FEATURE_COLUMNS,
        fill_values=feature_medians,
    )
    y_train = train_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    # Tree boosting handles nonlinear spending behavior and mixed feature scales.
    model = HistGradientBoostingRegressor(
        learning_rate=config.learning_rate,
        max_depth=config.max_depth,
        max_iter=config.max_iter,
        random_state=config.random_state,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))

    return PredictorArtifacts(
        model=model,
        train_months=train_months,
        test_months=test_months,
        feature_columns=FEATURE_COLUMNS,
        feature_medians=feature_medians,
        monthly_supervised_df=add_lag_and_target_columns(
            build_monthly_customer_features(cleaned_df),
            lag_months=config.lag_months,
        ),
        mae=mae,
        rmse=rmse,
    )


def predict_customer_next_month_spending(
    cleaned_df: pd.DataFrame,
    customer_id: int,
    artifacts: Optional[PredictorArtifacts] = None,
    config: PredictorConfig = DEFAULT_CONFIG,
) -> float:
    """Predict a specific customer's next-month spending.

    How prediction is calculated:
    1) Build monthly features and lag features per customer.
    2) Take the most recent feature row for the requested customer.
    3) Apply training-time median fills for missing feature values.
    4) Use the trained model to estimate next-month spending.
    """
    if artifacts is None:
        artifacts = train_spending_predictor(cleaned_df, config=config)

    if artifacts.monthly_supervised_df is not None:
        supervised = artifacts.monthly_supervised_df
    else:
        supervised = add_lag_and_target_columns(
            build_monthly_customer_features(cleaned_df),
            lag_months=config.lag_months,
        )

    customer_rows = supervised[supervised[CLIENT_ID_COLUMN] == customer_id].copy()
    if customer_rows.empty:
        raise ValueError(f"No records found for customer_id={customer_id}.")

    customer_rows = customer_rows.sort_values(MONTH_COLUMN)
    latest_features_row = customer_rows.iloc[[-1]]

    x_latest, _ = _prepare_feature_matrix(
        latest_features_row,
        feature_columns=artifacts.feature_columns,
        fill_values=artifacts.feature_medians,
    )

    prediction = float(artifacts.model.predict(x_latest)[0])
    return prediction


def run_prediction_pipeline(
    customer_id: int,
    transaction_limit: Optional[int] = None,
    config: PredictorConfig = DEFAULT_CONFIG,
) -> Dict[str, object]:
    """End-to-end utility for quick testing or integration.

    Loads cleaned data, trains model, predicts one customer's next-month spend,
    and returns both prediction and model-quality metrics.

    If a small `transaction_limit` does not contain enough month history for
    lag-based training, this function automatically retries with full data.
    """
    cleaned_df = get_cleaned_dataframe(transaction_limit=transaction_limit)

    try:
        artifacts = train_spending_predictor(cleaned_df, config=config)
    except ValueError as error:
        not_enough_history = "empty after preprocessing and lag generation" in str(error).lower()
        if transaction_limit is not None and not_enough_history:
            cleaned_df = get_cleaned_dataframe(transaction_limit=None)
            artifacts = train_spending_predictor(cleaned_df, config=config)
        else:
            raise

    predicted_spend = predict_customer_next_month_spending(
        cleaned_df=cleaned_df,
        customer_id=customer_id,
        artifacts=artifacts,
        config=config,
    )

    return {
        "customer_id": customer_id,
        "predicted_next_month_spending": predicted_spend,
        "mae": artifacts.mae,
        "rmse": artifacts.rmse,
        "train_months": artifacts.train_months,
        "test_months": artifacts.test_months,
        "feature_columns": artifacts.feature_columns,
    }


if __name__ == "__main__":
    # Demo run for local verification.
    demo_customer_id = 140
    output = run_prediction_pipeline(customer_id=demo_customer_id, transaction_limit=20000)

    print("=== PREDICTION OUTPUT ===")
    for key, value in output.items():
        print(f"{key}: {value}")
