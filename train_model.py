from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
FEATURES = ["study_hours_per_day", "attendance_percentage", "previous_exam_score",
            "sleep_hours_per_day", "assignments_completed_out_of_10",
            "class_participation_out_of_10"]

def main():
    data = pd.read_csv(ROOT / "data" / "student_performance.csv")
    X, y = data[FEATURES], data["final_exam_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = RandomForestRegressor(n_estimators=250, max_depth=8,
                                  min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "test_rows": int(len(X_test)),
        "mae": round(float(mean_absolute_error(y_test, pred)), 2),
        "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 2),
        "r2": round(float(r2_score(y_test, pred)), 3),
    }
    joblib.dump(model, ROOT / "student_performance_model.joblib")
    (ROOT / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Model trained successfully!")
    print(f"Test rows: {metrics['test_rows']} | MAE: {metrics['mae']} | "
          f"RMSE: {metrics['rmse']} | R2: {metrics['r2']}")
if __name__ == "__main__":
    main()