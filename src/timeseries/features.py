"""Feature engineering for the daily temperature series (task T14, requirement A5).

Forecasting task: at the end of day t, predict T2M on day t+1.
Every feature in row t uses only observations up to and including day t, or
calendar facts about day t.

Regenerate the feature file from the project root:
    python -m src.timeseries.features
"""
import holidays
import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_timeseries

WINDOWS = (7, 30, 90)
ROLLING_STATS = ("mean", "std", "min", "max", "skew")
HOLIDAY_COUNTRY = "IN"
HOLIDAY_SUBDIV = "DL"  # Delhi
HOLIDAY_LANGUAGE = "en_IN"  # fixed so names do not depend on the machine
FEATURE_FILE = config.PROCESSED_DIR / "timeseries" / "features_t2m.parquet"


def _check_series(series):
    """Rolling windows count rows, so the series must be complete and daily."""
    steps = series.index.to_series().diff().dropna()
    if not (steps == pd.Timedelta(days=1)).all():
        raise ValueError("The index must be consecutive days in increasing order")
    if series.isna().any():
        raise ValueError("The series has missing values")


def cyclical_encode(values, period):
    """(sin, cos) of 2*pi*x/period for x = 0 .. period-1."""
    angle = 2 * np.pi * np.asarray(values, dtype=float) / period
    return np.sin(angle), np.cos(angle)


def calendar_features(index):
    """Day of week (Monday = 0) and month (January = 0) on the unit circle."""
    day_sin, day_cos = cyclical_encode(index.day_of_week, 7)
    month_sin, month_cos = cyclical_encode(index.month - 1, 12)
    return pd.DataFrame({"day_of_week_sin": day_sin, "day_of_week_cos": day_cos,
                         "month_sin": month_sin, "month_cos": month_cos}, index=index)


def holiday_names(index, subdiv=HOLIDAY_SUBDIV):
    """Name of the public holiday on each date, or an empty string."""
    calendar = holidays.country_holidays(
        HOLIDAY_COUNTRY, subdiv=subdiv, language=HOLIDAY_LANGUAGE,
        years=range(index.min().year, index.max().year + 1))
    return pd.Series([calendar.get(day.date(), "") for day in index],
                     index=index, name="holiday_name")


def rolling_features(series, windows=WINDOWS):
    """Trailing rolling statistics over days t-w+1 .. t.

    std is the sample standard deviation (ddof=1). skew is the adjusted
    Fisher-Pearson coefficient; it stays NaN when it is undefined (constant
    window). The first w-1 rows are NaN because the window is not full.
    """
    _check_series(series)
    columns = {}
    for window in windows:
        rolling = series.rolling(window=window, min_periods=window)
        for stat in ROLLING_STATS:
            columns[f"{series.name}_{stat}_{window}"] = getattr(rolling, stat)()
    return pd.DataFrame(columns, index=series.index)


def build_features(series):
    """Numeric feature matrix: 4 cyclical + 1 holiday + 15 rolling columns."""
    _check_series(series)
    calendar = calendar_features(series.index)
    calendar["is_holiday"] = (holiday_names(series.index) != "").astype("int8")
    return pd.concat([calendar, rolling_features(series)], axis=1)


def next_day_target(series):
    """T2M of day t+1, placed in row t. The last row is NaN."""
    return series.shift(-1).rename("target_next_day")


def save_features(features, path=FEATURE_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(path)
    return path


def main():
    series = load_timeseries()[0][config.TS_TARGET]
    features = build_features(series)
    path = save_features(features)
    print(f"Saved {features.shape[0]} rows x {features.shape[1]} features to "
          f"{path.relative_to(config.PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
