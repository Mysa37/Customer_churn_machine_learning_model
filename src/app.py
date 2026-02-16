import os
import pickle
import pandas as pd
import streamlit as st

# =====================
# LOAD MODEL SAFELY
# =====================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "churn_model.pkl")
columns_path = os.path.join(BASE_DIR, "model_columns.pkl")

model = pickle.load(open(model_path, "rb"))
model_columns = pickle.load(open(columns_path, "rb"))

# =====================
# PAGE CONFIG
# =====================

st.set_page_config(page_title="Customer Churn Predictor")

st.title("📊 Customer Churn Prediction App")
st.write("Predict the probability of customer churn.")

# =====================
# USER INPUTS
# =====================

gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.slider("Tenure (months)", 0, 72, 12)
PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
Contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
PaymentMethod = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
TotalCharges = st.number_input("Total Charges", min_value=0.0, value=1000.0)

# =====================
# PREDICTION
# =====================

if st.button("Predict Churn"):

    input_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [SeniorCitizen],
        "Partner": [Partner],
        "Dependents": [Dependents],
        "tenure": [tenure],
        "PhoneService": [PhoneService],
        "InternetService": [InternetService],
        "Contract": [Contract],
        "PaperlessBilling": [PaperlessBilling],
        "PaymentMethod": [PaymentMethod],
        "MonthlyCharges": [MonthlyCharges],
        "TotalCharges": [TotalCharges]
    })

    # One-hot encode
    input_data = pd.get_dummies(input_data)

    # Align with training columns
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    # Predict
    probability = model.predict_proba(input_data)[0][1]

    st.subheader(f"Churn Probability: {probability:.2%}")

    if probability > 0.5:
        st.error("⚠️ High Risk Customer")
    else:
        st.success("✅ Low Risk Customer")