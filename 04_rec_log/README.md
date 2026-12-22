# 04_book_log

Owner: Member 4

Logistic Regression predicting whether a user books a vehicle.

- Input: `02_prepare/rec_train.csv`, `02_prepare/rec_test.csv`
- Features: `Vehicle_Type`, `Brand`, `Price_Per_Day`, `Month`, `User_Prior_Bookings`, `User_Avg_Price`, `Type_Match`, `Price_Ratio` (one-hot encode the text ones)
- Target: `Label`
- Output: `rec_log_pred.csv` (`y_test`, `y_pred`, `y_proba`), `rec_log_metrics.json` (`accuracy`, `precision`, `recall`, `f1`)
- Use `class_weight='balanced'`.
