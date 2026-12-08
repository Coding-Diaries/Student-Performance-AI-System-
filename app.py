from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "student_performance_model.joblib"
DATA = ROOT / "data" / "student_performance.csv"
FEATURES = ["study_hours_per_day", "attendance_percentage", "previous_exam_score",
            "sleep_hours_per_day", "assignments_completed_out_of_10",
            "class_participation_out_of_10"]

st.set_page_config(page_title="Student Performance AI", page_icon="🎓", layout="wide")
st.title("🎓 Student Performance Prediction")
st.caption("Machine-learning demo | Python • Pandas • Scikit-learn • Streamlit")
st.info("This project uses synthetic sample data for demonstration only. It is not validated "
        "for real student assessment or high-stakes decisions.")

if not MODEL.exists():
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

@st.cache_resource
def get_model():
    return joblib.load(MODEL)

@st.cache_data
def get_data():
    return pd.read_csv(DATA)

model, data = get_model(), get_data()
tab1, tab2, tab3 = st.tabs(["🔮 Predict a score", "📊 Explore data", "🧠 How it works"])

with tab1:
    st.subheader("Enter student learning indicators")
    c1, c2, c3 = st.columns(3)
    with c1:
        study = st.slider("Study hours per day", 0.0, 10.0, 4.0, 0.5)
        attendance = st.slider("Attendance (%)", 40, 100, 80)
    with c2:
        previous = st.slider("Previous exam score", 0, 100, 65)
        sleep = st.slider("Sleep hours per day", 3.0, 10.0, 7.0, 0.5)
    with c3:
        assignments = st.slider("Assignments completed (out of 10)", 0, 10, 7)
        participation = st.slider("Class participation (out of 10)", 0.0, 10.0, 6.0, 0.5)
    if st.button("Predict exam score", type="primary"):
        row = pd.DataFrame([{
            "study_hours_per_day": study, "attendance_percentage": attendance,
            "previous_exam_score": previous, "sleep_hours_per_day": sleep,
            "assignments_completed_out_of_10": assignments,
            "class_participation_out_of_10": participation
        }], columns=FEATURES)
        st.session_state.prediction = float(np.clip(model.predict(row)[0], 0, 100))
    if "prediction" in st.session_state:
        value = st.session_state.prediction
        st.metric("Predicted exam score", f"{value:.1f} / 100")
        st.progress(int(round(value)))
        st.caption("An estimate from the trained model, not a guarantee or judgement of ability.")

with tab2:
    st.subheader(f"Sample dataset: {len(data)} synthetic records")
    st.dataframe(data.head(15), use_container_width=True)
    st.write("Final exam score distribution")
    st.bar_chart(data["final_exam_score"].round(0).value_counts().sort_index())
    st.write("Study hours compared with final score")
    st.scatter_chart(data, x="study_hours_per_day", y="final_exam_score")
    st.write("Average score by attendance range")
    bands = pd.cut(data.attendance_percentage, [0,60,75,90,101],
                   labels=["Below 60%", "60–75%", "75–90%", "Above 90%"])
    st.bar_chart(data.assign(attendance_band=bands).groupby(
        "attendance_band", observed=False).final_exam_score.mean())

with tab3:
    st.subheader("How the model makes a prediction")
    st.markdown("""
    1. **Input features:** Study hours, attendance, previous score, sleep,
       assignments completed and class participation.
    2. **Data preparation:** Pandas reads the CSV. The six input columns form
       **X**; the final exam score is the target **y**.
    3. **Train/test split:** 80% of rows train the model; 20% are held out
       to evaluate it on unseen examples.
    4. **Random Forest:** Scikit-learn trains 250 decision trees. Each tree
       learns rules by splitting examples on feature values. Their numeric
       predictions are averaged to produce the final score.
    5. **Evaluation:** MAE is average absolute error in score points; RMSE
       penalises large errors more; R² compares the model with predicting
       the test-set average.
    """)
    metrics_path = ROOT / "model_metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        a,b,c = st.columns(3)
        a.metric("MAE", f"{m['mae']} points")
        b.metric("RMSE", f"{m['rmse']} points")
        c.metric("R²", str(m["r2"]))
        st.caption(f"Evaluated on {m['test_rows']} held-out records.")
    st.warning("The dataset is synthetic. The model learns patterns deliberately "
               "built into generated sample data; it does not prove cause and effect "
               "or predict real students reliably.")

st.divider()
st.caption("Educational portfolio prototype")
