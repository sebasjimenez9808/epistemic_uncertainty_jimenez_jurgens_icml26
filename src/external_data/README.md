# external_data/

The taxi-data experiments load two CSV files from this directory:

- `train_non_outliers.csv` — training/validation/test rows with the target
  `log_trip_duration`. Rows with `month < 6` form the training pool;
  rows with `month >= 6` form the held-out test/val set.
- `test.csv` — auxiliary file used by the taxi data exploration utilities
  (no target column).

These files are **not committed** to the repository because of their size
(~120 MB and ~68 MB respectively). They are derived from the public
[NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration)
Kaggle dataset, with preprocessing (outlier removal, feature engineering
of distance / weekday / hour / direction) applied beforehand.

Place both files directly inside this folder before running any
`--dataset taxi_data` experiment. The expected columns for
`train_non_outliers.csv` are (in any order):

```
pickup_latitude, pickup_longitude, dropoff_latitude, dropoff_longitude,
passenger_count, distance_km, manhattan_distance_km, month, weekday_num,
pickup_hour, is_weekend, log_trip_duration,
direction_NW, direction_SE, direction_SW
```

The synthetic experiments (`sine_data`, `cubic_data`, `binary_data`) do
not require anything in this folder.
