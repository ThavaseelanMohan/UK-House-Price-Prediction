import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="UK House Price Predictor", page_icon="🏡", layout="centered")

st.title("🏡 UK House Price Predictor")
st.write("Simple ML model to predict house prices in the UK")

# ---------------------------
# LOAD DATA SAFELY
# ---------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("data.csv")

    # Clean column names (IMPORTANT FIX)
    data.columns = data.columns.str.strip().str.lower()

    return data

data = load_data()

# ---------------------------
# TRAIN MODEL
# ---------------------------
X = data[['area', 'bedrooms', 'bathrooms', 'location']]
y = data['price']

model = LinearRegression()
model.fit(X, y)

# ---------------------------
# PREDICTION FUNCTION
# ---------------------------
def predict_price(area, bedrooms, bathrooms, location):
    input_data = np.array([[area, bedrooms, bathrooms, location]])
    return model.predict(input_data)[0]

# ---------------------------
# UI INPUTS
# ---------------------------
st.subheader("Enter House Details")

area = st.number_input("Area (sq ft)", min_value=300, max_value=5000, value=1200)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
location = st.slider("Location (1 = rural, 5 = central London)", 1, 5, 3)

# ---------------------------
# PREDICT BUTTON
# ---------------------------
if st.button("Predict Price"):
    price = predict_price(area, bedrooms, bathrooms, location)

    st.success(f"Estimated House Price: £{int(price):,}")

    st.info("Model: Linear Regression | Dataset: Sample UK Housing Data")

# ---------------------------
# DATA PREVIEW
# ---------------------------
with st.expander("View Dataset"):
    st.dataframe(data)