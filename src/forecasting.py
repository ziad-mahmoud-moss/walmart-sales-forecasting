"""Data loading, evaluation and one-week-ahead inference for the dashboard."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LAGS = [1, 2, 4, 13, 52]
ROLLS = [4, 13]
NUMERIC = ['day', 'month', 'year', 'week', 'week_sin', 'week_cos'] + [
    f'lag_{lag}' for lag in LAGS
] + [f'rolling_mean_{window}' for window in ROLLS]
FEATURES = ['Store'] + NUMERIC
METHODS = ['RandomForest', 'LightGBM', 'Ridge', 'HistGradientBoosting', 'Seasonal52', 'LastWeek']
LABELS = {
    'RandomForest': 'Random Forest', 'LightGBM': 'LightGBM', 'Ridge': 'Ridge Regression',
    'HistGradientBoosting': 'Histogram Gradient Boosting',
    'Seasonal52': 'Seasonal baseline · 52 weeks', 'LastWeek': 'Last-week baseline',
}


def load_project(root: Path) -> dict:
    raw = pd.read_csv(root / 'data' / 'Walmart.csv')
    raw['Date'] = pd.to_datetime(raw['Date'], format='%d-%m-%Y', errors='raise')
    raw = raw.sort_values(['Store', 'Date']).reset_index(drop=True)
    validate_history(raw)
    names = {
        'predictions': 'test_predictions.csv', 'forecast': 'next_week_forecast.csv',
        'validation': 'validation_metrics.csv', 'test': 'test_metrics.csv',
        'cv': 'bonus_cv_summary.csv', 'cv_folds': 'bonus_cv_fold_metrics.csv',
        'splits': 'bonus_time_splits.csv', 'components': 'bonus_seasonal_components.csv',
    }
    bundle = {'raw': raw}
    for key, name in names.items():
        frame = pd.read_csv(root / 'outputs' / name)
        if 'Date' in frame:
            frame['Date'] = pd.to_datetime(frame['Date'])
        bundle[key] = frame
    bundle['summary'] = json.loads((root / 'outputs' / 'run_summary.json').read_text())
    bundle['bonus'] = json.loads((root / 'outputs' / 'bonus_summary.json').read_text())
    return bundle


def validate_history(raw: pd.DataFrame) -> None:
    required = ['Store', 'Date', 'Weekly_Sales']
    if not set(required).issubset(raw):
        raise ValueError('History requires Store, Date, and Weekly_Sales.')
    if raw[required].isna().any().any() or raw.duplicated(['Store', 'Date']).any():
        raise ValueError('Missing values or duplicate store-week records.')
    if not np.isfinite(raw.Weekly_Sales).all() or (raw.Weekly_Sales < 0).any():
        raise ValueError('Sales must be finite and nonnegative.')
    ordered = raw.sort_values(['Store', 'Date'])
    gaps = ordered.groupby('Store').Date.diff().dropna()
    if not gaps.eq(pd.Timedelta(days=7)).all():
        raise ValueError('History must contain consecutive weekly observations per store.')
    coverage = ordered.groupby('Store').Date.agg(['min', 'max', 'count'])
    if coverage.nunique().max() != 1 or coverage['count'].min() < 53:
        raise ValueError('Stores must share a common history of at least 53 weeks.')


def make_features(history: pd.DataFrame) -> pd.DataFrame:
    frame = history[['Store', 'Date', 'Weekly_Sales']].copy()
    frame = frame.sort_values(['Store', 'Date']).reset_index(drop=True)
    frame['day'] = frame.Date.dt.day
    frame['month'] = frame.Date.dt.month
    frame['year'] = frame.Date.dt.year
    frame['week'] = frame.Date.dt.isocalendar().week.astype(int)
    frame['week_sin'] = np.sin(2 * np.pi * frame.week / 52.1775)
    frame['week_cos'] = np.cos(2 * np.pi * frame.week / 52.1775)
    sales = frame.groupby('Store').Weekly_Sales
    for lag in LAGS:
        frame[f'lag_{lag}'] = sales.shift(lag)
    for window in ROLLS:
        frame[f'rolling_mean_{window}'] = sales.transform(
            lambda values: values.shift(1).rolling(window, min_periods=window).mean())
    return frame


def build_estimator(method: str) -> Pipeline:
    if method not in METHODS or method in ['Seasonal52', 'LastWeek']:
        raise ValueError(f'Unsupported regression method: {method}')
    prepare = ColumnTransformer([
        ('store', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['Store']),
        ('numbers', StandardScaler() if method == 'Ridge' else 'passthrough', NUMERIC),
    ])
    if method == 'Ridge':
        estimator = Ridge(alpha=10.0)
    elif method == 'RandomForest':
        estimator = RandomForestRegressor(n_estimators=200, max_depth=14,
            min_samples_leaf=3, max_features=0.8, random_state=42, n_jobs=2)
    elif method == 'HistGradientBoosting':
        estimator = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15,
            learning_rate=0.06, l2_regularization=1.0, early_stopping=False, random_state=42)
    else:
        from lightgbm import LGBMRegressor
        estimator = LGBMRegressor(objective='regression', n_estimators=300,
            learning_rate=0.04, num_leaves=15, max_depth=-1, min_child_samples=20,
            reg_lambda=1.0, random_state=42, n_jobs=2, verbosity=-1)
    return Pipeline([('prepare', prepare), ('model', estimator)])


def generate_forecast(raw: pd.DataFrame, method: str) -> pd.DataFrame:
    """Fit on the shipped history and forecast its immediately following week."""
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')
    validate_history(raw)
    train = make_features(raw).dropna(subset=FEATURES + ['Weekly_Sales'])
    future_date = raw.Date.max() + pd.Timedelta(days=7)
    future = pd.DataFrame({'Store': sorted(raw.Store.unique()), 'Date': future_date,
                           'Weekly_Sales': np.nan})
    features = make_features(pd.concat([raw[['Store', 'Date', 'Weekly_Sales']], future], ignore_index=True))
    features = features[features.Date == future_date].copy()
    if features[FEATURES].isna().any().any():
        raise ValueError('Insufficient history for the next-week features.')
    if method in ['LastWeek', 'Seasonal52']:
        prediction = features['lag_1' if method == 'LastWeek' else 'lag_52'].to_numpy()
    else:
        estimator = build_estimator(method)
        estimator.fit(train[FEATURES], train.Weekly_Sales)
        prediction = np.maximum(0, estimator.predict(features[FEATURES]))
    output = features[['Store', 'Date']].copy()
    output['Forecast_Weekly_Sales'] = prediction
    output['Method'] = method
    return output.reset_index(drop=True)


def score_predictions(frame: pd.DataFrame, column: str = 'Predicted') -> dict:
    if frame.empty:
        return {'MAE': np.nan, 'RMSE': np.nan, 'WAPE': np.nan, 'R2': np.nan}
    actual, predicted = frame.Actual.to_numpy(), frame[column].to_numpy()
    denominator = np.abs(actual).sum()
    return {
        'MAE': float(mean_absolute_error(actual, predicted)),
        'RMSE': float(np.sqrt(mean_squared_error(actual, predicted))),
        'WAPE': float(100 * np.abs(actual-predicted).sum()/denominator) if denominator else np.nan,
        'R2': float(r2_score(actual, predicted)) if len(actual) > 1 else np.nan,
    }
