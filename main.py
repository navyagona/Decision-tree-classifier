from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="Smart Weather API")

# Load model and metadata
model_path = 'weather_model.joblib'
metadata_path = 'model_metadata.joblib'

if os.path.exists(model_path) and os.path.exists(metadata_path):
    model = joblib.load(model_path)
    metadata = joblib.load(metadata_path)
    feature_names = metadata['feature_names']
    target_names = metadata['target_names']
else:
    raise FileNotFoundError("Weather model or metadata files not found. Please run train_model.py first.")

class WeatherFeatures(BaseModel):
    # Features: Temp, Humidity, Cloud Cover, Wind Speed
    features: list[float]

@app.get("/")
def read_root():
    return {
        "message": "Smart Weather Classification API is running",
        "features": feature_names,
        "targets": target_names
    }

@app.post("/predict")
def predict(data: WeatherFeatures):
    prediction = model.predict([data.features])
    predicted_class = int(prediction[0])
    class_name = target_names[predicted_class]
    
    return {
        "prediction": predicted_class,
        "class_name": class_name
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
