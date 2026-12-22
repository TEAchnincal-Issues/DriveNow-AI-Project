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
| Vehicle_Type | text | Car / Motorcycle / Bicycle |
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

## Folders

| Folder | Owner | What goes in it |
|---|---|---|
| `data/` | shared | the generated CSVs |
| `01_data/` | member 1 | cleaning notebook + the cleaning notes |
| `02_prepare/` | member 2 | encoding, scaling, splits |
| `03_price_lr/` | member 3 | Linear Regression |
| `04_book_log/` | member 4 | Logistic Regression |
| `05_random_forest/` | member 5 | Random Forest for both tasks |
| `06_charts_report/` | member 6 | figures + the report |

Everyone works in her own folder. Do not edit another member's folder.

## Notes

- The 2000 rows are **synthetic** — say so in the report.
- The price task uses one row per vehicle on purpose: the same vehicle repeated across booking rows would put the same vehicle in both train and test.
- Never commit large files (GitHub rejects anything over 100 MB).
