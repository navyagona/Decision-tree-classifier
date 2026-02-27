import gradio as gr
import requests
import joblib
import os

# Load metadata to get feature names and target names
metadata_path = 'model_metadata.joblib'
if os.path.exists(metadata_path):
    metadata = joblib.load(metadata_path)
    feature_names = metadata['feature_names']
    target_names = metadata['target_names']
else:
    raise FileNotFoundError("Metadata file not found. Please run train_model.py first.")

def predict_weather(*features):
    # This function will call the FastAPI backend
    url = "http://localhost:8000/predict"
    payload = {"features": list(features)}
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        result = response.json()
        return result['class_name']
    except Exception as e:
        return f"Error: {str(e)}. (Make sure FastAPI is running on port 8000)"

# Define the interface with better components
inputs = [
    gr.Slider(minimum=-10, maximum=45, label="Temperature (°C)"),
    gr.Slider(minimum=0, maximum=100, label="Humidity (%)"),
    gr.Slider(minimum=0, maximum=100, label="Cloud Cover (%)"),
    gr.Slider(minimum=0, maximum=50, label="Wind Speed (km/h)")
]
output = gr.Textbox(label="Predicted Weather Condition")

app = gr.Interface(
    fn=predict_weather,
    inputs=inputs,
    outputs=output,
    title="🌤️ Smart Weather Assistant",
    description="Predict daily weather conditions based on environmental metrics using a Decision Tree model.",
    examples=[
        [25, 40, 10, 5],   # Sunny
        [15, 60, 60, 10],  # Cloudy
        [18, 85, 90, 15],  # Rainy
        [12, 90, 95, 40]   # Stormy
    ],
    theme="soft"
)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
