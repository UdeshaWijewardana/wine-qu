import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pickle
import os

# Create 'data' folder if it doesn't exist
if not os.path.exists("data"):
    os.makedirs("data")

# Load the dataset
data = pd.read_csv("winequality-red.csv")

# Separate features (X) and target (y)
X = data.drop(columns=['quality'])
y = data['quality']

# Preprocess the features (standardize)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train the Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Model Evaluation (accuracy score)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy * 100:.2f}%")

# Save the trained model and the scaler inside the 'data' folder using pickle
with open("data/rf_wine_quality_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

with open("data/scaler.pkl", "wb") as scaler_file:
    pickle.dump(scaler, scaler_file)

print("Model and scaler saved in 'data/' folder as rf_wine_quality_model.pkl and scaler.pkl")
