# Student Performance Prediction — AI/ML Portfolio Project

A runnable demo using Python, Pandas, Scikit-learn and Streamlit.

> The 500-row dataset is synthetic. This is an educational prototype, not a validated assessment tool. Do not use it to grade, rank or make high-stakes decisions about real students.

## Run on Windows (VS Code)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Streamlit prints a local URL, usually http://localhost:8501.

## Features used

- `study_hours_per_day`
- `attendance_percentage`
- `previous_exam_score`
- `sleep_hours_per_day`
- `assignments_completed_out_of_10`
- `class_participation_out_of_10`

Target: `final_exam_score` (0–100).

## How it works

Pandas loads the CSV. The six input columns form X and final score is y. Scikit-learn splits the data into 80% training and 20% testing. A RandomForestRegressor trains 250 decision trees. Each tree predicts a score and the forest averages them. The held-out test set is evaluated using MAE, RMSE and R².

- MAE: average absolute error, in score points.
- RMSE: error metric that penalises larger errors more.
- R²: compares model predictions with predicting the test-set mean.

## Files

- `app.py`: Streamlit user interface
- `train_model.py`: training and evaluation
- `data/student_performance.csv`: generated sample data
- `requirements.txt`: dependencies
