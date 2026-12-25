
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ---------------------------------------------------------
# 1. FOLDERS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
PRICE_LR_DIR = PROJECT_DIR / "03_price_lr"
REC_LOG_DIR = PROJECT_DIR / "04_rec_log"
RF_DIR = PROJECT_DIR / "05_random_forest"

CHARTS_DIR = BASE_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------

def read_csv_file(file_path):
    """Read a CSV file. Return None if it is missing or empty."""
    if not file_path.exists():
        print(f"[SKIP] File not found: {file_path}")
        return None

    if file_path.stat().st_size == 0:
        print(f"[SKIP] File is empty: {file_path}")
        return None

    try:
        data = pd.read_csv(file_path)
        if data.empty:
            print(f"[SKIP] No rows in: {file_path}")
            return None
        return data
    except Exception as error:
        print(f"[SKIP] Could not read {file_path.name}: {error}")
        return None


def read_json_file(file_path):
    """Read a JSON metrics file. Return None if it is missing or invalid."""
    if not file_path.exists() or file_path.stat().st_size == 0:
        print(f"[SKIP] Metrics file missing or empty: {file_path}")
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        print(f"[SKIP] Could not read {file_path.name}: {error}")
        return None


def save_chart(file_name):
    """Save the current chart and close it."""
    output_path = CHARTS_DIR / file_name
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {output_path}")


def find_column(data, possible_names):
    """Find the first matching column name, ignoring upper/lower case."""
    columns = {column.lower(): column for column in data.columns}
    for name in possible_names:
        if name.lower() in columns:
            return columns[name.lower()]
    return None


def normalize_metric_name(name):
    """Make different JSON key styles consistent."""
    name = name.lower().strip()
    name = name.replace("_at_", "@")
    name = name.replace("_", "")
    return name


# ---------------------------------------------------------
# 3. PRICE DISTRIBUTION
# ---------------------------------------------------------

def plot_price_distribution():
    vehicles = read_csv_file(DATA_DIR / "vehicles.csv")
    if vehicles is None:
        return

    price_column = find_column(vehicles, ["Price_Per_Day"])
    if price_column is None:
        print("[SKIP] Price_Per_Day column not found in vehicles.csv")
        return

    prices = pd.to_numeric(vehicles[price_column], errors="coerce").dropna()
    if prices.empty:
        print("[SKIP] No valid vehicle prices found.")
        return

    plt.figure(figsize=(9, 5))
    sns.histplot(prices, bins=20, kde=True)
    plt.title("Vehicle Price Distribution")
    plt.xlabel("Price Per Day")
    plt.ylabel("Number of Vehicles")
    save_chart("price_distribution.png")


# ---------------------------------------------------------
# 4. ACTUAL VS PREDICTED PRICE
# ---------------------------------------------------------

def plot_actual_vs_predicted(file_path, model_name, output_name):
    predictions = read_csv_file(file_path)
    if predictions is None:
        return

    actual_column = find_column(predictions, ["y_test", "actual", "actual_price"])
    predicted_column = find_column(predictions, ["y_pred", "predicted", "predicted_price"])

    if actual_column is None or predicted_column is None:
        print(f"[SKIP] Actual/predicted columns not found in {file_path.name}")
        return

    actual = pd.to_numeric(predictions[actual_column], errors="coerce")
    predicted = pd.to_numeric(predictions[predicted_column], errors="coerce")
    valid = actual.notna() & predicted.notna()
    actual = actual[valid]
    predicted = predicted[valid]

    if actual.empty:
        print(f"[SKIP] No valid predictions in {file_path.name}")
        return

    plt.figure(figsize=(7, 6))
    plt.scatter(actual, predicted, alpha=0.55)

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())
    plt.plot([minimum, maximum], [minimum, maximum], linestyle="--", label="Perfect Prediction")

    plt.title(f"Actual vs Predicted Price - {model_name}")
    plt.xlabel("Actual Price Per Day")
    plt.ylabel("Predicted Price Per Day")
    plt.legend()
    save_chart(output_name)


# ---------------------------------------------------------
# 5. RECOMMENDATION CONFUSION MATRICES
# ---------------------------------------------------------

def plot_confusion_matrix(file_path, model_name, output_name):
    predictions = read_csv_file(file_path)
    if predictions is None:
        return

    actual_column = find_column(predictions, ["y_test", "Label", "actual"])
    predicted_column = find_column(predictions, ["y_pred", "predicted", "predicted_label"])

    if actual_column is None or predicted_column is None:
        print(f"[SKIP] Actual/predicted label columns not found in {file_path.name}")
        return

    actual = pd.to_numeric(predictions[actual_column], errors="coerce")
    predicted = pd.to_numeric(predictions[predicted_column], errors="coerce")
    valid = actual.notna() & predicted.notna()
    actual = actual[valid].astype(int)
    predicted = predicted[valid].astype(int)

    if actual.empty:
        print(f"[SKIP] No valid labels in {file_path.name}")
        return

    matrix = confusion_matrix(actual, predicted, labels=[0, 1])

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Booked (0)", "Booked (1)"],
        yticklabels=["Not Booked (0)", "Booked (1)"]
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    save_chart(output_name)


# ---------------------------------------------------------
# 6. MODEL METRICS COMPARISON
# ---------------------------------------------------------

def load_metrics(file_path):
    metrics = read_json_file(file_path)
    if metrics is None:
        return {}

    normalized = {}
    for key, value in metrics.items():
        normalized[normalize_metric_name(key)] = value
    return normalized


def plot_classification_metrics():
    log_metrics = load_metrics(REC_LOG_DIR / "rec_log_metrics.json")
    rf_metrics = load_metrics(RF_DIR / "rec_rf_metrics.json")

    metric_names = ["accuracy", "precision", "recall", "f1"]
    rows = []

    for metric in metric_names:
        row = {"Metric": metric.capitalize()}
        if metric in log_metrics:
            row["Logistic Regression"] = log_metrics[metric]
        if metric in rf_metrics:
            row["Random Forest"] = rf_metrics[metric]
        rows.append(row)

    comparison = pd.DataFrame(rows).set_index("Metric")

    if comparison.empty or comparison.dropna(how="all").empty:
        print("[SKIP] No classification metrics available.")
        return

    comparison.plot(kind="bar", figsize=(9, 5))
    plt.title("Recommendation Models - Classification Metrics")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend(title="Model")
    save_chart("classification_metrics_comparison.png")

    comparison.to_csv(CHARTS_DIR / "classification_metrics_comparison.csv")


def plot_ranking_metrics():
    log_metrics = load_metrics(REC_LOG_DIR / "rec_log_metrics.json")
    rf_metrics = load_metrics(RF_DIR / "rec_rf_metrics.json")

    metric_names = ["precision@3", "recall@3"]
    rows = []

    for metric in metric_names:
        row = {"Metric": metric.replace("@", " at ").upper()}
        if metric in log_metrics:
            row["Logistic Regression"] = log_metrics[metric]
        if metric in rf_metrics:
            row["Random Forest"] = rf_metrics[metric]
        rows.append(row)

    comparison = pd.DataFrame(rows).set_index("Metric")

    if comparison.empty or comparison.dropna(how="all").empty:
        print("[SKIP] No Precision@3 / Recall@3 metrics available.")
        return

    comparison.plot(kind="bar", figsize=(8, 5))
    plt.title("Recommendation Models - Top 3 Ranking Metrics")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend(title="Model")
    save_chart("ranking_metrics_comparison.png")

def plot_price_metrics_comparison():
    lr_metrics = load_metrics(
        PRICE_LR_DIR / "price_lr_metrics.json"
    )

    rf_metrics = load_metrics(
        RF_DIR / "price_rf_metrics.json"
    )

    # Compare MAE and RMSE
    comparison = pd.DataFrame({
        "Metric": ["MAE", "RMSE"],
        "Linear Regression": [
            lr_metrics.get("mae"),
            lr_metrics.get("rmse")
        ],
        "Random Forest": [
            rf_metrics.get("mae"),
            rf_metrics.get("rmse")
        ]
    })

    comparison.plot(
        x="Metric",
        kind="bar",
        figsize=(8, 5)
    )

    plt.title("Price Prediction - Error Comparison")
    plt.ylabel("Error (EGP)")
    plt.xticks(rotation=0)
    plt.legend(title="Model")

    save_chart("price_error_comparison.png")

    # Compare R2 Score
    r2_comparison = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest"],
        "R2 Score": [
            lr_metrics.get("r2"),
            rf_metrics.get("r2")
        ]
    })

    r2_comparison.plot(
        x="Model",
        y="R2 Score",
        kind="bar",
        figsize=(7, 5),
        legend=False
    )

    plt.title("Price Prediction - R2 Score Comparison")
    plt.ylabel("R2 Score")
    plt.xticks(rotation=0)

    save_chart("price_r2_comparison.png")
# ---------------------------------------------------------
# 7. RANDOM FOREST FEATURE IMPORTANCE
# ---------------------------------------------------------

def plot_feature_importance(file_path, title, output_name):
    importance = read_csv_file(file_path)
    if importance is None:
        return

    feature_column = find_column(importance, ["feature"])
    importance_column = find_column(importance, ["importance"])

    if feature_column is None or importance_column is None:
        print(f"[SKIP] feature/importance columns not found in {file_path.name}")
        return

    importance[importance_column] = pd.to_numeric(
        importance[importance_column], errors="coerce"
    )
    importance = importance.dropna(subset=[importance_column])
    importance = importance.sort_values(importance_column, ascending=True)

    if importance.empty:
        print(f"[SKIP] No valid feature importance values in {file_path.name}")
        return

    plt.figure(figsize=(9, 6))
    plt.barh(importance[feature_column], importance[importance_column])
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    save_chart(output_name)


# ---------------------------------------------------------
# 8. RUN ALL CHARTS
# ---------------------------------------------------------

def main():
    print("\n========== DriveNow Visualization Started ==========\n")

    plot_price_distribution()

    plot_actual_vs_predicted(
        PRICE_LR_DIR / "price_lr_pred.csv",
        "Linear Regression",
        "price_lr_actual_vs_predicted.png"
    )

    plot_actual_vs_predicted(
        RF_DIR / "price_rf_pred.csv",
        "Random Forest",
        "price_rf_actual_vs_predicted.png"
    )

    plot_confusion_matrix(
        REC_LOG_DIR / "rec_log_pred.csv",
        "Logistic Regression",
        "logistic_regression_confusion_matrix.png"
    )

    plot_confusion_matrix(
        RF_DIR / "rec_rf_pred.csv",
        "Random Forest",
        "random_forest_confusion_matrix.png"
    )

    plot_classification_metrics()
    plot_ranking_metrics()
    plot_price_metrics_comparison()

    plot_feature_importance(
        RF_DIR / "price_rf_importance.csv",
        "Price Prediction - Random Forest Feature Importance",
        "price_feature_importance.png"
    )

    plot_feature_importance(
        RF_DIR / "rec_rf_importance.csv",
        "Vehicle Recommendation - Random Forest Feature Importance",
        "recommendation_feature_importance.png"
    )

    print("\n========== Visualization Finished ==========")
    print(f"Charts folder: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
