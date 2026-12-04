from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from src.forecasting import FEATURES, METHODS, generate_forecast, load_project, make_features, score_predictions

ROOT = Path(__file__).resolve().parents[1]


class ForecastingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_project(ROOT)
        cls.raw = cls.bundle['raw']

    def test_current_and_future_sales_cannot_change_available_features(self):
        cutoff = pd.Timestamp(self.bundle['summary']['test_start'])
        changed = self.raw.copy()
        changed.loc[changed.Date >= cutoff, 'Weekly_Sales'] = 9e12
        before, after = make_features(self.raw), make_features(changed)
        pd.testing.assert_frame_equal(before.loc[before.Date <= cutoff, FEATURES],
                                      after.loc[after.Date <= cutoff, FEATURES])

    def test_store_history_isolation(self):
        changed = self.raw.copy()
        changed.loc[changed.Store == 1, 'Weekly_Sales'] *= 3
        before, after = make_features(self.raw), make_features(changed)
        pd.testing.assert_frame_equal(before.loc[before.Store != 1, FEATURES],
                                      after.loc[after.Store != 1, FEATURES])

    def test_metrics_match_saved_original_test(self):
        scores = score_predictions(self.bundle['predictions'])
        reference = self.bundle['summary']['test_metrics']
        self.assertAlmostEqual(scores['WAPE'], reference['WAPE_pct'], places=9)
        self.assertAlmostEqual(scores['MAE'], reference['MAE_USD'], places=6)

    def test_all_methods_generate_valid_next_week_forecasts(self):
        for method in METHODS:
            with self.subTest(method=method):
                forecast = generate_forecast(self.raw, method)
                self.assertEqual(len(forecast), 45)
                self.assertTrue((forecast.Date == self.raw.Date.max()+pd.Timedelta(days=7)).all())
                self.assertTrue(np.isfinite(forecast.Forecast_Weekly_Sales).all())
                self.assertTrue((forecast.Forecast_Weekly_Sales >= 0).all())
                self.assertEqual(forecast.Store.nunique(), 45)
                if method == 'RandomForest':
                    np.testing.assert_allclose(forecast.Forecast_Weekly_Sales,
                        self.bundle['forecast'].Forecast_Weekly_Sales, rtol=1e-10)


if __name__ == '__main__':
    unittest.main()
