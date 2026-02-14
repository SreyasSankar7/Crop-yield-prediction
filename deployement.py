import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.title("🌾 Crop Yield Prediction System")

# -----------------------------
# Load trained pipeline
# -----------------------------
with open("final_model2.sav", "rb") as f1:
    pipeline = pickle.load(f1)

# -----------------------------
# Extract categories from pipeline
# -----------------------------
ohe = pipeline.named_steps['preprocessing'] \
              .named_transformers_['cat']

crop_values = ohe.categories_[0]
state_values = ohe.categories_[1]
season_values = ohe.categories_[2]

# -----------------------------
# User Input
# -----------------------------
def user_input_features():
    crop = st.selectbox("Crop", crop_values)
    state = st.selectbox("State", state_values)
    season = st.selectbox("Season", season_values)

    year = st.number_input("Crop Year", min_value=1990, max_value=2025, value=2020)
    area = st.number_input("Area (hectares)", min_value=0.1, value=2.5)
    rainfall = st.number_input("Annual Rainfall", min_value=0.0, value=800.0)

    fertilizer = st.number_input("Fertilizer used", min_value=0.0, value=500.0)
    pesticide = st.number_input("Pesticide used", min_value=0.0, value=50.0)

    # SAME feature engineering as training
    fertilizer_per_area = fertilizer / (area + 1)
    pesticide_per_area = pesticide / (area + 1)

    data = {
        "Crop": crop,
        "Crop_Year": year,
        "Season": season,
        "State": state,
        "Area": area,
        "Annual_Rainfall": rainfall,
        "Fertilizer_per_area": fertilizer_per_area,
        "Pesticide_per_area": pesticide_per_area
    }

    return pd.DataFrame([data])

# -----------------------------
# Get input
# -----------------------------
input_df = user_input_features()
st.subheader("Input Data")
st.write(input_df)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Yield"):
    prediction = pipeline.predict(input_df)
    st.success(f"🌱 Predicted Crop Yield: {prediction[0]:.3f}")
