import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Alzheimer's Disease Classification", page_icon="🧠", layout="wide")

MODEL_PATH = Path(__file__).with_name("alzheimers_best_of_four.joblib")

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

st.title("🧠 Alzheimer's Disease Classification")
st.caption("Enter the patient information below to generate a prediction.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.name}. Keep it in the same folder as app.py.")
    st.stop()

try:
    bundle = load_bundle()
    model = bundle["model"]
    features = bundle["features"]
    threshold = float(bundle.get("threshold", 0.5))
except Exception as exc:
    st.error("Could not load the model. Install the same library versions used when the model was saved.")
    st.code(str(exc))
    st.stop()

with st.form("patient_form"):
    st.subheader("Demographic information")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", min_value=60, max_value=90, value=70)
        gender = st.selectbox("Gender code", [0, 1], format_func=lambda x: f"{x}")
    with c2:
        ethnicity = st.selectbox("Ethnicity code", [0, 1, 2, 3])
        education = st.selectbox("Education level code", [0, 1, 2, 3])
    with c3:
        smoking = st.selectbox("Smoking", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
        family_history = st.selectbox("Family history of Alzheimer's", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")

    st.divider()
    st.subheader("Lifestyle and health measurements")
    c1, c2, c3 = st.columns(3)
    with c1:
        bmi = st.number_input("BMI", 10.0, 60.0, 25.0, 0.1)
        alcohol = st.number_input("Alcohol consumption", 0.0, 20.0, 5.0, 0.1)
        physical = st.number_input("Physical activity", 0.0, 10.0, 5.0, 0.1)
        diet = st.number_input("Diet quality", 0.0, 10.0, 5.0, 0.1)
    with c2:
        sleep = st.number_input("Sleep quality", 0.0, 10.0, 9.0, 0.1)
        systolic = st.number_input("Systolic BP (mmHg)", 70, 250, 120)
        diastolic = st.number_input("Diastolic BP (mmHg)", 40, 150, 80)
        total_chol = st.number_input("Total cholesterol", 50.0, 500.0, 200.0, 0.1)
    with c3:
        ldl = st.number_input("LDL cholesterol", 10.0, 400.0, 100.0, 0.1)
        hdl = st.number_input("HDL cholesterol", 5.0, 150.0, 50.0, 0.1)
        triglycerides = st.number_input("Triglycerides", 20.0, 1000.0, 150.0, 0.1)

    st.divider()
    st.subheader("Medical history")
    c1, c2, c3 = st.columns(3)
    with c1:
        cardiovascular = st.selectbox("Cardiovascular disease", [0, 1], key="cvd", format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
        diabetes = st.selectbox("Diabetes", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    with c2:
        depression = st.selectbox("Depression", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
        head_injury = st.selectbox("Head injury", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    with c3:
        hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")

    st.divider()
    st.subheader("Cognitive and functional measurements")
    c1, c2, c3 = st.columns(3)
    with c1:
        mmse = st.number_input("MMSE", 0.0, 30.0, 20.0, 0.1)
        functional = st.number_input("Functional assessment", 0.0, 10.0, 4.0, 0.1)
    with c2:
        adl = st.number_input("ADL", 0.0, 10.0, 5.0, 0.1)
    with c3:
        st.caption("Enter the recorded symptom indicators below.")

    st.divider()
    st.subheader("Symptom indicators")
    symptom_labels = [
        ("Memory complaints", "memory"), ("Behavioral problems", "behavior"),
        ("Confusion", "confusion"), ("Disorientation", "disorientation"),
        ("Personality changes", "personality"),
        ("Difficulty completing tasks", "tasks"), ("Forgetfulness", "forgetfulness")
    ]
    symptom_values = {}
    cols = st.columns(4)
    for i, (label, key) in enumerate(symptom_labels):
        with cols[i % 4]:
            symptom_values[key] = st.selectbox(label, [0, 1], key=f"sym_{key}",
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    age_group = "61_70" if age <= 70 else "71_80" if age <= 80 else "81_90"
    symptom_count = sum(symptom_values.values())
    comorbidity_count = sum([cardiovascular, diabetes, depression, head_injury, hypertension])
    safe_hdl = hdl if hdl != 0 else np.nan

    patient = {
        "Gender": gender,
        "Ethnicity": ethnicity,
        "EducationLevel": education,
        "AgeGroup": age_group,
        "Smoking": smoking,
        "FamilyHistoryAlzheimers": family_history,
        "CardiovascularDisease": cardiovascular,
        "Diabetes": diabetes,
        "Depression": depression,
        "HeadInjury": head_injury,
        "Hypertension": hypertension,
        "MemoryComplaints": symptom_values["memory"],
        "BehavioralProblems": symptom_values["behavior"],
        "Confusion": symptom_values["confusion"],
        "Disorientation": symptom_values["disorientation"],
        "PersonalityChanges": symptom_values["personality"],
        "DifficultyCompletingTasks": symptom_values["tasks"],
        "Forgetfulness": symptom_values["forgetfulness"],
        "Age": age,
        "BMI": bmi,
        "AlcoholConsumption": alcohol,
        "PhysicalActivity": physical,
        "DietQuality": diet,
        "SleepQuality": sleep,
        "SystolicBP": systolic,
        "DiastolicBP": diastolic,
        "CholesterolTotal": total_chol,
        "CholesterolLDL": ldl,
        "CholesterolHDL": hdl,
        "CholesterolTriglycerides": triglycerides,
        "MMSE": mmse,
        "FunctionalAssessment": functional,
        "ADL": adl,
        "PulsePressure": systolic - diastolic,
        "MeanArterialPressure": (systolic + 2 * diastolic) / 3,
        "TotalCholesterol_HDL_Ratio": total_chol / safe_hdl,
        "LDL_HDL_Ratio": ldl / safe_hdl,
        "SymptomBurdenCount": symptom_count,
        "ComorbidityCount": comorbidity_count,
    }

    input_df = pd.DataFrame([patient]).reindex(columns=features)
    if input_df.isna().any().any():
        st.error("Some required values are missing or invalid. Please review the inputs.")
    else:
        try:
            probability = float(model.predict_proba(input_df)[0][1])
            prediction = int(probability >= threshold)
            st.subheader("Model result")
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.metric("Predicted probability (Class 1)", f"{probability:.1%}")
                st.caption(f"Classification threshold: {threshold:.3f}")
            with res_col2:
                if prediction == 1:
                    st.warning("Classification: **Class 1 (Positive)**")
                else:
                    st.success("Classification: **Class 0 (Negative)**")
        except Exception as exc:
            st.error("Prediction failed. Check model/library compatibility and input feature definitions.")
            st.code(str(exc))
