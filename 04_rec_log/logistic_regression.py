import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "02_prepare"
TRAIN_PATH = DATA_DIR / "rec_train.csv"
TEST_PATH = DATA_DIR / "rec_test.csv"

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

categorical_features = ["Vehicle_Type", "Brand", "User_Pref_Type"]
numeric_features = [
    "Price_Per_Day",
    "Month",
    "User_Prior_Bookings",
    "User_Avg_Price",
    "Type_Match",
    "Price_Ratio",
]
features = categorical_features + numeric_features
target = "Label"

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numeric", StandardScaler(), numeric_features),
    ]
)

X_train = train_data[features]
y_train = train_data[target]
X_test = test_data[features]
y_test = test_data[target]

model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight={0: 1, 1: 2.5}, random_state=42)),
    ]
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Standard classification metrics
accuracy = float(accuracy_score(y_test, y_pred))
precision = float(precision_score(y_test, y_pred, zero_division=0))
recall = float(recall_score(y_test, y_pred, zero_division=0))
f1 = float(f1_score(y_test, y_pred, zero_division=0))

# Per-user ranking metrics: precision@3 and recall@3
eval_df = test_data[["User_ID", "Vehicle_ID", "Label"]].copy()
eval_df["pred_label"] = y_pred
eval_df["pred_prob"] = y_prob

p3_list = []
r3_list = []
for user_id, group in eval_df.groupby("User_ID"):
    ranked = group.sort_values("pred_prob", ascending=False).head(3)
    hits = int(ranked["Label"].sum())
    total_actual = int(group["Label"].sum())
    p3_list.append(hits / 3.0)
    if total_actual > 0:
        r3_list.append(hits / float(total_actual))

precision_at_3 = float(np.mean(p3_list)) if p3_list else 0.0
recall_at_3 = float(np.mean(r3_list)) if r3_list else 0.0

metrics = {
    "accuracy": round(accuracy, 4),
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "f1": round(f1, 4),
    "precision@3": round(precision_at_3, 4),
    "recall@3": round(recall_at_3, 4),
}

pred_out_path = BASE_DIR / "rec_log_pred.csv"
metrics_out_path = BASE_DIR / "rec_log_metrics.json"

eval_df.to_csv(pred_out_path, index=False)
with open(metrics_out_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("Logistic Regression Recommendation Results")
print("------------------------------------------")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")
print(f"\nSaved predictions to: {pred_out_path}")
print(f"Saved metrics to:     {metrics_out_path}")
