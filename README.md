# Walmart Sales Forecasting

Interactive Streamlit dashboard and an explained Jupyter notebook.

Rolling one-week-ahead store-level sales forecasting with regression models and seasonal baselines.

## Data

- 6,435 weekly observations across 45 stores, February 2010–October 2012.
- Source: https://www.kaggle.com/datasets/yasserh/walmart-dataset
- The original CSV is included unchanged. See data/SOURCE.md for provenance.
- Target: Weekly_Sales. This is store-level data, not the store-department competition dataset.

## Methods

Calendar features, store-specific lags, shifted rolling means, Ridge, Random Forest,
HistGradientBoosting, and LightGBM. Last-week and 52-week seasonal forecasts provide baselines.
STL decomposition examines training-only trend, seasonality, and residuals.

The main experiment uses chronological training, validation, and test periods.
The final 13 weeks are held out; the preceding 13 weeks select the original method by MAE.
The later LightGBM extension compares methods on three expanding development-period folds
without using the original test to choose a new model or claim a new independent test result.

## Results

| Experiment | Method | MAE (USD/store-week) | WAPE (%) |
|---|---|---:|---:|
| Original test: August–October 2012 | Random Forest | 35,712.54 | 3.47 |
| Three temporal validation folds: mean | Seasonal 52-week baseline | 61,503.37 | 5.70 |
| Three temporal validation folds: mean | LightGBM | 75,563.36 | 6.87 |

Results refer to different periods and should not be conflated. Seasonal52 has the lowest
mean validation MAE across the three folds. Model complexity does not guarantee better forecasts.

Evaluation assumes prior realized sales are available before each one-week forecast; it is
not a multi-week fixed-origin forecast. The original test excludes major year-end holiday peaks.
The data ends in 2012 and does not establish present-day forecasting performance.

## Interactive dashboard

The app provides five views:

- **Overview:** sales history, test performance, and actual-versus-predicted trends.
- **Store explorer:** filter the store and test dates, compare baselines, and export predictions.
- **Model lab:** compare the original holdout results with three temporal validation folds.
- **Seasonality:** inspect training-only STL components and export the decomposition.
- **Next-week forecast:** fit a selected regression model or use a historical baseline,
  then generate the immediately following week's forecast and download the selected stores.

The dashboard loads the included results immediately. The Generate forecast button fits
models on the included historical data; no serialized model or external credentials are required.

## Files

- app.py: Streamlit dashboard.
- src/forecasting.py: feature engineering, metric calculation, and next-week inference.
- Walmart_Sales_Forecasting.ipynb: analysis, models, results, and charts.
- tests/: forecasting invariants and Streamlit interaction tests.
- data/: source CSV and provenance.
- outputs/: metrics, predictions, charts, and run metadata.
- requirements.txt: dependencies.

## Run locally

Use Python 3.11 or 3.12. From the project directory:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. On Windows, run_app.bat also starts the app
using a .venv in this directory if present, or the Python on PATH.

The notebook can be run independently from the same directory. Computation runs on CPU.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover chronological feature availability, isolation between store histories,
parity with the original saved Random Forest forecast, all six forecast methods,
page navigation, date/store filters, empty selections, and method switching.

## GitHub / Streamlit deployment

Upload the extracted project contents to the repository, preserving data/, outputs/,
src/, tests/, and .streamlit/ next to app.py. Do not upload only the ZIP file or a local virtual environment.
For Streamlit deployment, use app.py as the entry point, repository root as the working
location, and requirements.txt for dependencies. The package itself is not a deployed app.
