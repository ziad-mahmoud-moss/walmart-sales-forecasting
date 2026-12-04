from datetime import date
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'app.py'


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=60).run()
        self.assertEqual(len(self.app.exception), 0)

    def assert_clean(self):
        self.assertEqual(len(self.app.exception), 0, [x.message for x in self.app.exception])

    def navigate(self, page):
        self.app.radio(key='navigation').set_value(page).run()
        self.assert_clean()

    def test_explorer_filters_and_empty_selections(self):
        self.app.selectbox(key='store_scope').set_value(15).run()
        self.navigate('Store explorer')
        self.app.date_input(key='test_dates').set_value((date(2012,9,7),date(2012,9,28))).run()
        self.assert_clean()
        table = self.app.dataframe[0].value
        self.assertEqual(table.Store.unique().tolist(), [15])
        self.assertEqual(len(table), 4)
        self.assertTrue((table.Date.dt.date >= date(2012,9,7)).all())
        self.assertTrue((table.Date.dt.date <= date(2012,9,28)).all())
        self.app.multiselect(key='chart_series').set_value([]).run()
        self.assert_clean()
        self.assertTrue(any('Select at least one' in x.value for x in self.app.info))
        self.app.date_input(key='test_dates').set_value((date(2012,9,7),)).run()
        self.assert_clean()
        self.assertTrue(any('Choose both' in x.value for x in self.app.info))

    def test_model_lab_and_seasonality_navigation(self):
        self.navigate('Model lab')
        self.assertEqual(len(self.app.dataframe[0].value), 6)
        for experiment in ['Original held-out test','Original validation']:
            self.app.radio(key='experiment').set_value(experiment).run()
            self.assert_clean()
            self.assertIn('MAE_USD', self.app.dataframe[0].value)
        self.navigate('Seasonality')
        self.app.multiselect(key='components').set_value(['Trend']).run()
        self.assert_clean()
        self.assertEqual(len(self.app.get('plotly_chart')), 1)
        self.app.multiselect(key='components').set_value([]).run()
        self.assert_clean()
        self.assertTrue(any('Select a component' in x.value for x in self.app.info))

    def test_live_forecast_and_method_switch(self):
        self.navigate('Next-week forecast')
        self.app.selectbox(key='store_scope').set_value(45).run()
        self.app.selectbox(key='forecast_method').set_value('LightGBM').run()
        self.app.button(key='generate_forecast').click().run()
        self.assert_clean()
        table = self.app.dataframe[0].value
        self.assertEqual(table.Store.tolist(), [45])
        self.assertEqual(table.Method.tolist(), ['LightGBM'])
        self.app.selectbox(key='forecast_method').set_value('Ridge').run()
        self.assert_clean()
        self.assertEqual(len(self.app.dataframe), 0)
        self.assertTrue(any('Choose Generate forecast' in x.value for x in self.app.info))
        self.app.button(key='generate_forecast').click().run()
        self.assert_clean()
        self.assertEqual(self.app.dataframe[0].value.Method.tolist(), ['Ridge'])


if __name__ == '__main__':
    unittest.main()
