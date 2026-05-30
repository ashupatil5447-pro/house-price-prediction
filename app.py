import streamlit as st
import pickle
import numpy as np

# Load trained model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# Page settings
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Title
st.title("🏠 House Price Prediction App")

st.write("Enter house details to predict the estimated price.")

# User Inputs
sqft = st.number_input(
    "Enter Area (SqFt)",
    min_value=100,
    max_value=10000,
    value=1000,
    step=50
)

bhk = st.slider(
    "Select BHK",
    min_value=1,
    max_value=5,
    value=2
)

bath = st.slider(
    "Number of Bathrooms",
    min_value=1,
    max_value=5,
    value=2
)

# Prediction Button
if st.button("Predict Price"):
    
    # Prepare input data
    user_data = np.array([[sqft, bhk, bath]])

    # Predict
    prediction = model.predict(user_data)

    # Final result
    final_price = round(prediction[0], 2)

    # Display output
    st.success(f"Estimated House Price: ₹ {final_price} Lakhs")