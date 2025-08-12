import streamlit as st
import joblib
import numpy as np

# Load the saved model and scaler
loaded_model = joblib.load("diabetes_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")

# App title
st.title("🩺 Diabetes Prediction App")
st.write("Enter patient details below to check if they are likely to have diabetes.")

# Input fields
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, step=1)
glucose = st.number_input("Glucose Level", min_value=0, max_value=300, step=1)
blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, step=1)
skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, step=1)
insulin = st.number_input("Insulin Level", min_value=0, max_value=900, step=1)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, step=0.1, format="%.1f")
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, step=0.001, format="%.3f")
age = st.number_input("Age", min_value=0, max_value=120, step=1)

# Predict button
if st.button("Predict"):
    # Prepare input data
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
    
    # Scale input
    scaled_data = loaded_scaler.transform(input_data)
    
    # Prediction
    prediction = loaded_model.predict(scaled_data)
    
    # Display result
    if prediction[0] == 1:
        st.error("🚨 The model predicts: *Diabetic*")
    else:
        st.success("✅ The model predicts: *Not Diabetic*")

