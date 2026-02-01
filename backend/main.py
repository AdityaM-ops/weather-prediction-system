from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Load trained ML model
model = joblib.load("models/weather_model.pkl")

app = FastAPI(title="Weather Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Define input schema
class WeatherInput(BaseModel):
    temperature: float
    humidity: float
    pressure: float
    wind: float

# Prediction endpoint
@app.post("/predict")
def predict_weather(data: WeatherInput):
    X = [[
        data.temperature,
        data.humidity,
        data.pressure,
        data.wind
    ]]
    
    prediction = model.predict(X)[0]

    return {
        "predicted_condition": prediction
    }
