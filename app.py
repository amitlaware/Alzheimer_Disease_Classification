import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Alzheimer's Disease Classification",
    page_icon="🧠",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD SAVED MODEL BUNDLE
# --------------------------------------------------

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "alzheimers_best_of_four.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path.name}. "
            "Keep the model file in the same folder as app.py."
        )
    bundle = joblib.load(model_path)  # type: ignore
    return bundle

try:
    bundle = load_model()

    model = bundle["model"]
    FEATURES = bundle["features"]
    THRESHOLD = float(bundle["threshold"])
    if not hasattr(model, "predict_proba"):
        raise TypeError("The saved model does not support predict_proba().")

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.title("🧠 Alzheimer's Disease Classification")

st.write(
    "Enter patient information below to generate "
    "a prediction using the trained XGBoost classification pipeline."
)


st.divider()


# --------------------------------------------------
# 4. PATIENT INPUT FORM
# --------------------------------------------------

with st.form("patient_form"):

    st.info("Demo mode: prefilled with synthetic test values. These values are for testing the app only, not for assessing a real patient.")

    st.subheader("1. Demographic Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 60, 90, 88)

    with col2:
        gender = st.selectbox(
            "Gender",
            options=[0, 1],
            format_func=lambda x: {
                0: "Male",
                1: "Female"
            }[x]
        )

    with col3:
        ethnicity = st.selectbox(
            "Ethnicity",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "Caucasian",
                1: "African American",
                2: "Asian",
                3: "Other"
            }[x]
        )

    education = st.selectbox(
        "Education Level",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "None",
            1: "High School",
            2: "Bachelor's",
            3: "Higher Education"
        }[x]
    )

    st.divider()

    # ----------------------------------------------
    # 5. LIFESTYLE INFORMATION
    # ----------------------------------------------

    st.subheader("2. Lifestyle Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        bmi = st.number_input(
            "BMI",
            min_value=15.0,
            max_value=40.0,
            value=23.0
        )

        smoking = st.selectbox("Smoking", [0, 1], index=1)

        alcohol = st.number_input(
            "Alcohol Consumption",
            min_value=0.0,
            max_value=20.0,
            value=10.0
        )

    with col2:
        physical_activity = st.number_input(
            "Physical Activity (hours)",
            min_value=0.0,
            max_value=10.0,
            value=1.0
        )

        diet_quality = st.number_input(
            "Diet Quality",
            min_value=0.0,
            max_value=10.0,
            value=2.0
        )

        sleep_quality = st.number_input(
            "Sleep Quality",
            min_value=4.0,
            max_value=10.0,
            value=4.0
        )

    st.divider()

    # ----------------------------------------------
    # 6. MEDICAL HISTORY
    # ----------------------------------------------

    st.subheader("3. Medical History")

    col1, col2, col3 = st.columns(3)

    with col1:
        family_history = st.selectbox(
            "Family History of Alzheimer's",
            [0, 1], index=1
        )

        cardiovascular = st.selectbox(
            "Cardiovascular Disease",
            [0, 1], index=1
        )

        diabetes = st.selectbox("Diabetes", [0, 1], index=1)

        depression = st.selectbox("Depression", [0, 1], index=1)

        head_injury = st.selectbox("Head Injury", [0, 1], index=1)

        hypertension = st.selectbox("Hypertension", [0, 1], index=1)

    with col2:
        systolic_bp = st.number_input(
            "Systolic Blood Pressure",
            min_value=35.0,
            max_value=250.0,
            value=160.0
        )

        diastolic_bp = st.number_input(
            "Diastolic Blood Pressure",
            min_value=30.0,
            max_value=180.0,
            value=95.0
        )

        cholesterol_total = st.number_input(
            "Total Cholesterol",
            min_value=0.0,
            max_value=500.0,
            value=250.0
        )

        cholesterol_ldl = st.number_input(
            "LDL Cholesterol",
            min_value=0.0,
            max_value=500.0,
            value=170.0
        )

    with col3:
        cholesterol_hdl = st.number_input(
            "HDL Cholesterol",
            min_value=0.0,
            max_value=250.0,
            value=35.0
        )

        cholesterol_triglycerides = st.number_input(
            "Triglycerides",
            min_value=0.0,
            max_value=1000.0,
            value=250.0
        )

    st.divider()

    # ----------------------------------------------
    # 7. COGNITIVE AND FUNCTIONAL INFORMATION
    # ----------------------------------------------

    st.subheader("4. Cognitive and Functional Assessment")

    col1, col2, col3 = st.columns(3)

    with col1:
        mmse = st.number_input(
            "MMSE Score",
            min_value=0.0,
            max_value=30.0,
            value=5.0
        )

        functional_assessment = st.number_input(
            "Functional Assessment",
            min_value=0.0,
            max_value=10.0,
            value=1.0
        )

    with col2:
        adl = st.number_input(
            "ADL Score",
            min_value=0.0,
            max_value=10.0,
            value=1.0
        )

        memory_complaints = st.selectbox(
            "Memory Complaints",
            [0, 1], index=1
        )

        behavioral_problems = st.selectbox(
            "Behavioral Problems",
            [0, 1], index=1
        )

    with col3:
        confusion = st.selectbox("Confusion", [0, 1], index=1)

        disorientation = st.selectbox(
            "Disorientation",
            [0, 1], index=1
        )

        personality_changes = st.selectbox(
            "Personality Changes",
            [0, 1], index=1
        )

        difficulty_tasks = st.selectbox(
            "Difficulty Completing Tasks",
            [0, 1], index=1
        )

        forgetfulness = st.selectbox(
            "Forgetfulness",
            [0, 1], index=1
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Alzheimer's Risk",
        use_container_width=True
    )


# --------------------------------------------------
# 8. FEATURE ENGINEERING
# --------------------------------------------------

if submitted:

    # Original input features

    input_data = {
        "Gender": gender,
        "Ethnicity": ethnicity,
        "EducationLevel": education,

        "Smoking": smoking,
        "FamilyHistoryAlzheimers": family_history,
        "CardiovascularDisease": cardiovascular,
        "Diabetes": diabetes,
        "Depression": depression,
        "HeadInjury": head_injury,
        "Hypertension": hypertension,

        "MemoryComplaints": memory_complaints,
        "BehavioralProblems": behavioral_problems,
        "Confusion": confusion,
        "Disorientation": disorientation,
        "PersonalityChanges": personality_changes,
        "DifficultyCompletingTasks": difficulty_tasks,
        "Forgetfulness": forgetfulness,

        "Age": age,
        "BMI": bmi,
        "AlcoholConsumption": alcohol,
        "PhysicalActivity": physical_activity,
        "DietQuality": diet_quality,
        "SleepQuality": sleep_quality,

        "SystolicBP": systolic_bp,
        "DiastolicBP": diastolic_bp,

        "CholesterolTotal": cholesterol_total,
        "CholesterolLDL": cholesterol_ldl,
        "CholesterolHDL": cholesterol_hdl,
        "CholesterolTriglycerides": cholesterol_triglycerides,

        "MMSE": mmse,
        "FunctionalAssessment": functional_assessment,
        "ADL": adl
    }

    # Create DataFrame

    input_df = pd.DataFrame([input_data])

    # Engineered features

    input_df["PulsePressure"] = (
        input_df["SystolicBP"] -
        input_df["DiastolicBP"]
    )

    input_df["MeanArterialPressure"] = (
        input_df["SystolicBP"] +
        2 * input_df["DiastolicBP"]
    ) / 3

    denominator = input_df["CholesterolHDL"].replace(
        0, np.nan
    )

    input_df["TotalCholesterol_HDL_Ratio"] = (
        input_df["CholesterolTotal"] / denominator
    )

    input_df["LDL_HDL_Ratio"] = (
        input_df["CholesterolLDL"] / denominator
    )

    symptom_cols = [
        "MemoryComplaints",
        "BehavioralProblems",
        "Confusion",
        "Disorientation",
        "PersonalityChanges",
        "DifficultyCompletingTasks",
        "Forgetfulness"
    ]

    comorbidity_cols = [
        "CardiovascularDisease",
        "Diabetes",
        "Depression",
        "HeadInjury",
        "Hypertension"
    ]

    input_df["SymptomBurdenCount"] = (
        input_df[symptom_cols].sum(axis=1)
    )

    input_df["ComorbidityCount"] = (
        input_df[comorbidity_cols].sum(axis=1)
    )

    input_df["AgeGroup"] = pd.cut(
        input_df["Age"],
        bins=[0, 60, 70, 80, 90, np.inf],
        labels=[
            "60_or_below",
            "61_70",
            "71_80",
            "81_90",
            "above_90"
        ],
        right=True
    )

    # Arrange features in the exact training order

    input_df = input_df.reindex(columns=FEATURES)


    # --------------------------------------------------
    # 9. MODEL PREDICTION
    # --------------------------------------------------

    try:

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        positive_class_index = list(model.classes_).index(1)

        probability = probabilities[positive_class_index]

        st.divider()

        st.subheader("5. Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            if probability >= THRESHOLD:
                st.error("Higher predicted risk")
            else:
                st.success("Lower predicted risk")

        with col2:
            st.metric(
                "Predicted probability for class 1",
                f"{probability:.2%}"
            )

        st.progress(float(probability))

        st.caption(
            f"Model class prediction: {prediction} | "
            f"Decision threshold: {THRESHOLD:.3f}"
        )

        with st.expander("View model input features"):
            st.dataframe(input_df.T.rename(columns={0: "Value"}))

    except Exception as e:
        st.error(f"Prediction error: {e}")


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

