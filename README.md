# DriveNow — AI Course Practical

Two machine-learning models built on the team's vehicle rental data (DriveNow / VehicleRentalDB).

| # | Task | Target | Models |
|---|------|--------|--------|
| 1 | Price prediction (regression) | `Price_Per_Day` | Linear Regression, Random Forest Regressor |
| 2 | Booking outcome prediction (classification) | `Booking_Status` | Logistic Regression, Random Forest Classifier |

## Data files

**`price_train.csv`, `price_test.csv`** — one row per vehicle

| Column | Type | Values |
|---|---|---|
| Vehicle_Type | text | Car / Motorcycle / Bicycle / Scooter |
| Year | int | |
| Booking_Count | int | 0 or more |
| Month | int | 1–12 |
| Price_Per_Day | float | target |

**`book_train.csv`, `book_test.csv`** — one row per booking

| Column | Type | Values |
|---|---|---|
| Vehicle_Type | text | Car / Motorcycle / Bicycle |
| Price_Per_Day | float | |
| Month | int | 1–12 |
| Booking_Status | text | Completed / Cancelled (target) |

## Splits

- Price: `GroupShuffleSplit` on `Vehicle_ID`, `test_size=0.2`, `random_state=42`
- Booking: `train_test_split`, `test_size=0.2`, `random_state=42`, `stratify=y`

Fit the encoders and scalers on the training set only, then apply them to the test set.

## Outputs (fixed names — do not rename)

| Owner | Files |
|---|---|
| 03_price_lr | `price_lr_pred.csv` (`y_test`, `y_pred`), `price_lr_metrics.json` (`mae`, `rmse`, `r2`) |
| 04_book_log | `book_log_pred.csv` (`y_test`, `y_pred`), `book_log_metrics.json` (`accuracy`, `precision`, `recall`, `f1`) |
| 05_random_forest | `price_rf_pred.csv`, `price_rf_metrics.json`, `book_rf_pred.csv`, `book_rf_metrics.json`, `rf_importance.csv` (`feature`, `importance`) |
| 06_charts_report | reads the files above and draws the figures |


