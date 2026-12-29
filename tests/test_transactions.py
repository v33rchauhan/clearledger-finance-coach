"""Regression tests for transaction loading and analytics using synthetic inputs."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from analytics import calculate_monthly_income, calculate_monthly_spending
from load_data import DatasetPaths, REQUIRED_COLUMNS, _currency_to_float, load_transactions_df
from preprocess import clean_transaction_amounts


class TransactionLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name) / "transactions.csv"
        rows = [
            dict.fromkeys(REQUIRED_COLUMNS["transactions"], ""),
            dict.fromkeys(REQUIRED_COLUMNS["transactions"], ""),
            dict.fromkeys(REQUIRED_COLUMNS["transactions"], ""),
        ]
        for i, (row, amount) in enumerate(zip(rows, ["$1,234.50", "invalid", "$-4.00"]), 1):
            row.update(id=i, date="2026-01-01", client_id=10, card_id=20,
                       amount=amount, merchant_id=30, zip="00123", mcc=5411)
        pd.DataFrame(rows).to_csv(path, index=False)
        self.paths = DatasetPaths(transactions=path)

    def test_preserves_zip_and_normalizes_amounts(self):
        loaded = load_transactions_df(self.paths)
        self.assertEqual(loaded.loc[0, "zip"], "00123")
        self.assertEqual(loaded.loc[0, "amount"], 1234.5)
        self.assertTrue(pd.isna(loaded.loc[1, "amount"]))
        self.assertEqual(loaded.loc[2, "amount"], -4)
        self.assertEqual(len(clean_transaction_amounts(loaded)), 2)

    def test_row_limit_in_full_and_chunked_reads(self):
        full = load_transactions_df(self.paths, limit=2)
        chunks = list(load_transactions_df(self.paths, limit=2, chunksize=1))
        pd.testing.assert_frame_equal(full.reset_index(drop=True), pd.concat(chunks, ignore_index=True))

    def test_zero_row_limit(self):
        self.assertTrue(load_transactions_df(self.paths, limit=0).empty)

    def test_invalid_read_options(self):
        for kwargs in ({"limit": -1}, {"chunksize": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                load_transactions_df(self.paths, **kwargs)

    def test_nullable_currency_conversion(self):
        actual = _currency_to_float(pd.Series(["$7.25", pd.NA, "unknown"]))
        expected = pd.Series([7.25, pd.NA, pd.NA], dtype="Float64")
        pd.testing.assert_series_equal(actual, expected)


class AnalyticsTests(unittest.TestCase):
    def test_monthly_income_does_not_double_count_repeat_customers(self):
        frame = pd.DataFrame({"date": ["2026-01-01", "2026-01-02", "2026-01-03"],
                              "client_id": [1, 1, 2], "user_yearly_income": [12000, 12000, 24000],
                              "amount": [10, 20, 40]})
        self.assertEqual(calculate_monthly_income(frame).iloc[0]["monthly_income"], 3000)
        self.assertEqual(calculate_monthly_spending(frame).iloc[0]["monthly_spending"], 70)


if __name__ == "__main__":
    unittest.main()
