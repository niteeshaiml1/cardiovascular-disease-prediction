import streamlit as st
import joblib
import pandas as pd

# Load model and scaler
model = joblib.load("cardio_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Cardiovascular Disease Prediction")
st.write("Enter patient details to predict cardiovascular disease")

# Input fields
age = st.number_input("Age (years)", min_value=1, max_value=120)
gender = st.selectbox("Gender", [1, 2])  # 1: Female, 2: Male
height = st.number_input("Height (cm)", min_value=100, max_value=250)
weight = st.number_input("Weight (kg)", min_value=30, max_value=200)
ap_hi = st.number_input("Systolic BP", min_value=80, max_value=250)
ap_lo = st.number_input("Diastolic BP", min_value=50, max_value=200)
cholesterol = st.selectbox("Cholesterol Level", [1, 2, 3])
gluc = st.selectbox("Glucose Level", [1, 2, 3])
smoke = st.selectbox("Smoker", [0, 1])
alco = st.selectbox("Alcohol Intake", [0, 1])
active = st.selectbox("Physically Active", [0, 1])

# Create input DataFrame
input_data = pd.DataFrame([{
    "age_years": age,
    "gender": gender,
    "height": height,
    "weight": weight,
    "ap_hi": ap_hi,
    "ap_lo": ap_lo,
    "cholesterol": cholesterol,
    "gluc": gluc,
    "smoke": smoke,
    "alco": alco,
    "active": active
}])

# Scale input
input_scaled = scaler.transform(input_data)
input_scaled = pd.DataFrame(input_scaled, columns=input_data.columns)

# Predict
if st.button("Predict"):
    prediction = model.predict(input_scaled)[0]
    if prediction == 1:
        st.error("⚠️ High risk of cardiovascular disease")
    else:
        st.success("✅ Low risk of cardiovascular disease")

