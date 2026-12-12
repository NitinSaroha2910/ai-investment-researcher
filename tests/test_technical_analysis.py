import unittest

import pandas as pd

from src.technical_analysis import calculate_technical_indicators


class TechnicalAnalysisTests(unittest.TestCase):
    def make_history(self, closes):
        return [
            {
                "Date": f"2025-01-{(index % 28) + 1:02d}",
                "Close": close,
                "High": close + 2,
                "Low": close - 2,
            }
            for index, close in enumerate(closes)
        ]

    def test_empty_history_returns_error(self):
        result = calculate_technical_indicators([])
        self.assertIn("error", result)

    def test_indicators_for_sufficient_history(self):
        closes = [100 + index for index in range(220)]
        result = calculate_technical_indicators(self.make_history(closes))
        self.assertEqual(result["data_points"], 220)
        self.assertIsNotNone(result["sma_20"])
        self.assertIsNotNone(result["sma_50"])
        self.assertIsNotNone(result["sma_200"])
        self.assertIsNotNone(result["rsi_14"])
        self.assertIsNotNone(result["annualized_volatility_percent"])
        self.assertEqual(result["high_52_week"], max(closes) + 2)
        self.assertEqual(result["low_52_week"], min(closes) - 2)

    def test_flat_prices_have_neutral_rsi(self):
        result = calculate_technical_indicators(self.make_history([100] * 30))
        self.assertEqual(result["rsi_14"], 50.0)

    def test_short_history_leaves_long_averages_unavailable(self):
        result = calculate_technical_indicators(self.make_history([10, 11, 12, 13]))
        self.assertIsNone(result["sma_20"])
        self.assertIsNone(result["sma_50"])
        self.assertIsNone(result["sma_200"])


if __name__ == "__main__":
    unittest.main()
