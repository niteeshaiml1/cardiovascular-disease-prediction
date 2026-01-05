import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("cardio_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Cardiovascular Disease Prediction")
st.write("Enter patient details to predict cardiovascular disease")

# User inputs
age = st.number_input("Age (years)", min_value=1, max_value=120, value=35)
gender = st.selectbox("Gender (1 = Female, 2 = Male)", [1, 2])
height = st.number_input("Height (cm)", value=170)
weight = st.number_input("Weight (kg)", value=70)
ap_hi = st.number_input("Systolic BP", value=120)
ap_lo = st.number_input("Diastolic BP", value=80)
cholesterol = st.selectbox("Cholesterol Level (1–Normal, 2–Above Normal, 3–High)", [1, 2, 3])
gluc = st.selectbox("Glucose Level (1–Normal, 2–Above Normal, 3–High)", [1, 2, 3])
smoke = st.selectbox("Smoker (0 = No, 1 = Yes)", [0, 1])
alco = st.selectbox("Alcohol Intake (0 = No, 1 = Yes)", [0, 1])
active = st.selectbox("Physically Active (0 = No, 1 = Yes)", [0, 1])

# BMI calculation
BMI = weight / ((height / 100) ** 2)

# Create DataFrame with EXACT feature names & order
input_df = pd.DataFrame([[
    gender,
    height,
    weight,
    ap_hi,
    ap_lo,
    cholesterol,
    gluc,
    smoke,
    alco,
    active,
    age,
    BMI
]], columns=[
    'gender',
    'height',
    'weight',
    'ap_hi',
    'ap_lo',
    'cholesterol',
    'gluc',
    'smoke',
    'alco',
    'active',
    'age_years',
    'BMI'
])

# Scale input
input_scaled = scaler.transform(input_df)

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ High risk of cardiovascular disease")
    else:
        st.success("✅ Low risk of cardiovascular disease")
