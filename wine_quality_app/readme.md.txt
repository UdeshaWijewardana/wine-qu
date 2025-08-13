# Wine Quality Prediction

This project uses machine learning to predict the quality of red wines based on its chemical properties. The model was trained on the **Wine Quality Dataset** and utilizes a **Random Forest classifier** for predictions.

## Project Overview

The app predicts the quality of red wines based on 11 input features (such as alcohol content, acidity, pH, etc.). The **Random Forest model** is trained to predict wine quality ratings on a scale from 0 to 10. The app allows users to input various features and receive a prediction of the wine quality.

### Features:
- Input wine characteristics like **alcohol**, **fixed acidity**, **volatile acidity**, and more using **sliders**.
- Receive predictions for wine quality.
- View the model's prediction probability.

## How to Run the Project

### Prerequisites:
Make sure you have **Python 3.x** installed. You will also need to install the dependencies listed in the `requirements.txt` file.

### Steps:
1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/wine-quality-prediction.git


2.Install the required dependencies:
Navigate to your project folder and install dependencies:pip install -r requirements.txt


3.Run the Streamlit app:
Run the app by executing the following command:streamlit run app.py

4.The app will open in your default web browser. If it doesn’t open automatically, go to http://localhost:8501/.

