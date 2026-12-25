import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

BASE_DIR=Path(__file__).resolve().parent
DATA_DIR=BASE_DIR.parent/"02_prepare"
TRAIN_PATH=DATA_DIR/"price_train.csv"
TEST_PATH=DATA_DIR/"price_test.csv"

train_data=pd.read_csv(TRAIN_PATH)
test_data=pd.read_csv(TEST_PATH)

features=["Vehicle_Type","Year","Booking_Count","Month"]
target="Price_Per_Day"
# y=b0+b1x1+b2x2+b3x3+b4x4

preprocessor=ColumnTransformer(transformers=[ ("categorical", OneHotEncoder(handle_unknown="ignore"),["Vehicle_Type"])], remainder="passthrough")

X_train=train_data[features]
y_train=train_data[target]
X_test=test_data[features]
y_test=test_data[target]

model=Pipeline(steps=[("preprocessing", preprocessor),("regression", LinearRegression())])
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

mae=mean_absolute_error(y_test, y_pred)
rmse=np.sqrt(mean_squared_error(y_test, y_pred))
r2=r2_score(y_test, y_pred)

print("Linear Regression Results")
print("-------------------------")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

predictions=pd.DataFrame({ "y_test": y_test.values,"y_pred": y_pred})
predictions.to_csv(BASE_DIR/"price_lr_pred.csv",index=False)

metrics={"mae":float(mae),"rmse":float(rmse),"r2":float(r2)}

with open(BASE_DIR/"price_lr_metrics.json","w") as file:json.dump(metrics, file, indent=4)

print("Output files saved successfully!")