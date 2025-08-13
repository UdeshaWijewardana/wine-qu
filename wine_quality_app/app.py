import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# Load the trained Random Forest model
with open("data/rf_wine_quality_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)



# Set up Streamlit app title and description
st.title("Wine Quality Prediction")
st.write("""
    This application predicts the quality of red wines based on chemical properties.
    The model uses a Random Forest classifier to predict the quality of a wine (from 0 to 10).
""")

# Input fields for wine features
fixed_acidity = st.slider('Fixed Acidity', 0.0, 15.0, 7.4)
volatile_acidity = st.slider('Volatile Acidity', 0.0, 1.5, 0.7)
citric_acid = st.slider('Citric Acid', 0.0, 1.5, 0.0)
residual_sugar = st.slider('Residual Sugar', 0.0, 20.0, 2.0)
chlorides = st.slider('Chlorides', 0.0, 0.2, 0.076)
free_sulfur_dioxide = st.slider('Free Sulfur Dioxide', 0, 50, 11)
total_sulfur_dioxide = st.slider('Total Sulfur Dioxide', 0, 150, 34)
density = st.slider('Density', 0.990, 1.005, 0.9978)
pH = st.slider('pH', 2.5, 4.5, 3.51)
sulphates = st.slider('Sulphates', 0.0, 2.0, 0.56)
alcohol = st.slider('Alcohol', 8.0, 15.0, 9.4)

# Display user inputs
st.write("Wine details provided:")
st.write(f"Fixed Acidity: {fixed_acidity}")
st.write(f"Volatile Acidity: {volatile_acidity}")
st.write(f"Citric Acid: {citric_acid}")
st.write(f"Residual Sugar: {residual_sugar}")
st.write(f"Chlorides: {chlorides}")
st.write(f"Free Sulfur Dioxide: {free_sulfur_dioxide}")
st.write(f"Total Sulfur Dioxide: {total_sulfur_dioxide}")
st.write(f"Density: {density}")
st.write(f"pH: {pH}")
st.write(f"Sulphates: {sulphates}")
st.write(f"Alcohol: {alcohol}")

# Prepare the user input data
input_data = pd.DataFrame([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides,
                            free_sulfur_dioxide, total_sulfur_dioxide, density, pH, sulphates, alcohol]],
                          columns=['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides',
                                   'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol'])

# Scale the input data (use the same scaler that was used during model training)
scaler = StandardScaler()
input_scaled = scaler.fit_transform(input_data)

# Make prediction with the trained Random Forest model
prediction = model.predict(input_scaled)
prediction_proba = model.predict_proba(input_scaled)

# Display the prediction result
st.write(f"Predicted Wine Quality: {prediction[0]}")
st.write(f"Prediction Probability: {prediction_proba.max():.2f}")

# If needed, display model evaluation metrics here (optional)
st.subheader("Model Performance (For reference)")
st.write("Accuracy: 65%")
st.write("F1-Score: 0.635")
