# DriveNow AI Project

Team: TEAchnincal Issues

## Goal
Two models on the rental data:
- **Model 1: Price prediction (regression)** — predict `Price_Per_Day`.
- **Model 2: Vehicle recommendation (classification)** — predict whether a user will book a given vehicle.

## Data files

`data/vehicles.csv` — one row per vehicle

| Column | Meaning |
|---|---|
| `Vehicle_ID` | vehicle code |
| `Vehicle_Type` | Car / Motorcycle / Bicycle |
| `Brand` | brand |
| `Model` | model |
| `Colour` | colour |
| `Year` | model year |
| `Booking_Count` | how many bookings this vehicle has |
| `Month` | month of its last booking (1-12) |
| `Price_Per_Day` | target for Model 1 |
| `Owner_ID` | the owner |

`data/bookings.csv` — one row per booking

| Column | Meaning |
|---|---|
| `Booking_ID` | booking code |
| `User_ID` | the user |
| `Vehicle_ID` | the vehicle |
| `Start_Date` | start date |
| `End_Date` | end date |
| `Booking_Status` | Approved |
| `Total_Price` | total price of the booking |

## Folders

| Folder | Contents |
|---|---|
| `01_data` | raw data + `rec_pairs.csv` |
| `02_prepare` | train/test splits for both models |
| `03_price_lr` | Linear Regression (price) |
| `04_book_log` | Logistic Regression (recommender) |
| `05_random_forest` | Random Forest for both models |
| `06_charts_report` | charts, metrics table, final report |
| `data` | `vehicles.csv`, `bookings.csv` |

## Model 1 — Price prediction
- Features: `Vehicle_Type`, `Brand`, `Model`, `Colour`, `Year`, `Booking_Count`, `Month`
- Target: `Price_Per_Day`
- Split: 0.2 test, `random_state = 42`

## Model 2 — Vehicle recommendation
For each user and each month they booked, take the vehicle they booked as `Label = 1`, and 5 random vehicles they did not book as `Label = 0`.

`01_data/rec_pairs.csv` columns:

| Column | Meaning |
|---|---|
| `User_ID` | the user |
| `Vehicle_ID` | the vehicle offered |
| `Vehicle_Type` | type of that vehicle |
| `Brand` | brand of that vehicle |
| `Price_Per_Day` | price per day |
| `Month` | month of the booking (1–12) |
| `User_Prior_Bookings` | how many bookings the user made before |
| `User_Pref_Type` | the type this user books most |
| `User_Avg_Price` | average price this user paid |
| `Type_Match` | 1 if vehicle type = `User_Pref_Type`, else 0 |
| `Price_Ratio` | `Price_Per_Day / User_Avg_Price` |
| `Label` | 1 = booked, 0 = not booked |

`User_Pref_Type`, `User_Avg_Price`, `Type_Match` and `Price_Ratio` are required. Without them the model cannot learn and precision drops to chance level.

Split: 0.2 test, stratified on `Label`.

## Tasks 
### 1. `01_data` — the data
Nobody else makes the data. This person produces it and nothing runs before it is in the repo.

- Output: `data/vehicles.csv` (one row per vehicle), `data/bookings.csv` (one row per booking), `01_data/rec_pairs.csv`
- `rec_pairs.csv` rule: for each user and each month they booked, the vehicle they booked is `Label = 1`, plus 5 random vehicles they did not book as `Label = 0`
- `User_Pref_Type` and `User_Avg_Price` are computed from that user's bookings **before** that month only (no leakage)
- The 12 columns are the table above, in that order

### 2. `02_prepare` — the splits
- Input: `data/vehicles.csv`, `01_data/rec_pairs.csv`
- Output: `price_train.csv`, `price_test.csv` (random, test 0.2, `random_state=42`) and `rec_train.csv`, `rec_test.csv` (stratified on `Label`, test 0.2, `random_state=42`)
- Nothing else changes the data; everyone else reads these four files

### 3. `03_price_lr` — Linear Regression
- Input: `02_prepare/price_train.csv`, `02_prepare/price_test.csv`
- Columns used: `Vehicle_Type`, `Year`, `Booking_Count`, `Month` → target `Price_Per_Day`
- Model: `LinearRegression`
- Output: `price_lr_pred.csv` (`y_test`, `y_pred`), `price_lr_metrics.json` (`mae`, `rmse`, `r2`)

### 4. `04_book_log` — Logistic Regression
- Input: `02_prepare/rec_train.csv`, `02_prepare/rec_test.csv`
- Columns used: `Vehicle_Type`, `Brand`, `Price_Per_Day`, `Month`, `User_Prior_Bookings`, `User_Avg_Price`, `Type_Match`, `Price_Ratio` → target `Label`
- Model: `LogisticRegression(class_weight='balanced')`
- Output: `rec_log_pred.csv` (`y_test`, `y_pred`, `y_proba`), `rec_log_metrics.json` (`accuracy`, `precision`, `recall`, `f1`)

### 5. `05_random_forest` — Random Forest for both models
- Input: the same four split files as tasks 3 and 4
- Model: `RandomForest(n_estimators=200, random_state=42)`
- Output: `price_rf_pred.csv`, `price_rf_metrics.json`, `rec_rf_pred.csv`, `rec_rf_metrics.json`, `rf_importance.csv` (`feature`, `importance`)

### 6. `06_charts_report` — charts and report
- Input: the output files of tasks 3, 4 and 5
- Output: price distribution, actual vs predicted, feature importance, confusion matrix, and the final report

Text columns (`Vehicle_Type`, `Brand`) must be one-hot encoded with `pd.get_dummies`, fit on the training set only, and the test set reindexed to the same columns.


