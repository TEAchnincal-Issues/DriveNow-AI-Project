# DriveNow AI Project

Team: TEAchnincal Issues
Course: Artificial Intelligence — practical project

## 1. What the project does

Two machine-learning models built on the DriveNow vehicle rental data:

- **Model 1 — Price prediction (regression):** predict a vehicle's `Price_Per_Day`.
- **Model 2 — Vehicle recommendation (classification):** predict whether a given user will book a given vehicle, so the app can rank vehicles and suggest the best ones for that user.

## 2. Data files

### `data/vehicles.csv` — one row per vehicle

| Column | Meaning |
|---|---|
| `Vehicle_ID` | vehicle code |
| `Vehicle_Type` | Car / Motorcycle / Bicycle |
| `Brand` | brand |
| `Model` | model |
| `Colour` | colour |
| `Year` | model year |
| `Booking_Count` | how many bookings this vehicle has |
| `Month` | month of its last booking (1–12) |
| `Price_Per_Day` | price per day — target of Model 1 |
| `Owner_ID` | the owner |

### `data/bookings.csv` — one row per booking

| Column | Meaning |
|---|---|
| `Booking_ID` | booking code |
| `User_ID` | the user |
| `Vehicle_ID` | the vehicle |
| `Start_Date` | start date |
| `End_Date` | end date |
| `Booking_Status` | Approved |
| `Total_Price` | total price of the booking |

## 3. Model 1 — Price prediction

- Features: `Vehicle_Type`, `Year`, `Booking_Count`, `Month`
- Target: `Price_Per_Day`
- Split: 0.2 test, `random_state = 42`
- Models compared: Linear Regression and Random Forest Regressor
- Outputs: `price_lr_pred.csv` + `price_lr_metrics.json` (mae, rmse, r2), and `price_rf_pred.csv` + `price_rf_metrics.json` (mae, rmse, r2)
- Split stays random because there is no date column in the vehicle table

## 4. Model 2 — Vehicle recommendation

The model is trained on user–vehicle pairs, not on vehicles alone. For each user and each month they booked:

- the vehicle they booked → `Label = 1`
- 5 random vehicles they did not book and that were available at that time → `Label = 0`
- a vehicle that had an overlapping booking in that period is excluded, because it was not available

`User_Pref_Type` and `User_Avg_Price` are computed from that user's bookings **before** that month only, so there is no leakage.

### `01_data/rec_pairs.csv` — the 12 columns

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

### New users (cold start)

A user with no previous bookings is not dropped. Their rows use:

| Column | Value |
|---|---|
| `User_Prior_Bookings` | 0 |
| `User_Avg_Price` | average price of all vehicles in the data |
| `User_Pref_Type` | `Unknown` |
| `Type_Match` | 0 |

So the model can still recommend for a brand-new user.

`Price_Ratio` needs a guard: if `User_Avg_Price` is 0, do not divide. Use 1.0 instead. `Unknown` is a normal category and is one-hot encoded like the rest.

### Split — by time, not at random

The pairs are ordered by month:

- Training = the oldest 80% of bookings
- Testing = the newest 20%

The model learns from the past and is tested on the future, which is how the system is actually used. (Model 1 has no date column, so it keeps a random 0.2 split.)

Every user feature (`User_Prior_Bookings`, `User_Pref_Type`, `User_Avg_Price`) is computed from bookings **before** that month only. Nothing from the test period is used to build the training data.

- Features: `Vehicle_Type`, `Brand`, `Price_Per_Day`, `Month`, `User_Prior_Bookings`, `User_Avg_Price`, `Type_Match`, `Price_Ratio`
- Target: `Label`
- Models compared: Logistic Regression and Random Forest Classifier
- Outputs: `rec_log_pred.csv` + `rec_log_metrics.json`, and `rec_rf_pred.csv` + `rec_rf_metrics.json`

### Metrics for the recommender

- `accuracy`, `precision`, `recall`, `f1`
- `precision@3` and `recall@3`: computed **per user**, then averaged over all test users (never on all users at once):
  1. rank the vehicles by predicted probability for that user
  2. take the top 3
  3. compare them with the vehicles that user actually booked in the test period
  4. `precision@3` = how many of the top 3 were booked, `recall@3` = how many of the user's real bookings appear in the top 3
  5. average both over all test users

This measures the recommendation as the user really sees it.

## 5. Folders

| Folder | What it holds |
|---|---|
| `data` | `vehicles.csv`, `bookings.csv` |
| `01_data` | `rec_pairs.csv` |
| `02_prepare` | `price_train.csv`, `price_test.csv`, `rec_train.csv`, `rec_test.csv` |
| `03_price_lr` | Linear Regression script and its outputs |
| `04_rec_log` | Logistic Regression script and its outputs |
| `05_random_forest` | Random Forest script, `price_rf_importance.csv` and `rec_rf_importance.csv` |
| `06_charts_report` | charts (price + recommendation evaluation) and the final report |

## 6. Order of work

1. `data` → `01_data` (build `rec_pairs.csv`)
2. `02_prepare` (build the four split files)
3. `03_price_lr`, `04_rec_log`, `05_random_forest` (can run in parallel, all read from `02_prepare`)
4. `06_charts_report` (reads the outputs of 3, 4 and 5)


