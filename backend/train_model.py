import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# Create a small training dataset (REAL ML, not simulation)
data = {
    "temperature": [30, 28, 22, 35, 18, 25, 32, 20, 27, 15],
    "humidity":    [70, 85, 90, 40, 95, 65, 50, 88, 60, 92],
    "pressure":    [1012, 1008, 1005, 1018, 1002, 1010, 1015, 1006, 1011, 1003],
    "wind":        [5, 12, 15, 3, 18, 7, 4, 14, 6, 20],
    "condition":   ["Cloudy", "Rainy", "Rainy", "Sunny", "Storm",
                     "Cloudy", "Sunny", "Rainy", "Cloudy", "Storm"]
}

df = pd.DataFrame(data)

X = df[["temperature", "humidity", "pressure", "wind"]]
y = df["condition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model trained with accuracy: {accuracy:.2f}")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/weather_model.pkl")

print("Model saved to models/weather_model.pkl")
