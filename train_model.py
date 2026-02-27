import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

def generate_weather_data(n_samples=1000):
    np.random.seed(42)
    
    # Features: Temp, Humidity, Cloud Cover, Wind Speed
    temp = np.random.uniform(-10, 45, n_samples)
    humidity = np.random.uniform(10, 100, n_samples)
    cloud_cover = np.random.uniform(0, 100, n_samples)
    wind_speed = np.random.uniform(0, 50, n_samples)
    
    X = np.column_stack([temp, humidity, cloud_cover, wind_speed])
    
    # Heuristic for target classes: 0: Sunny, 1: Cloudy, 2: Rainy, 3: Stormy
    y = []
    for t, h, c, w in X:
        if w > 35 and c > 70:
            y.append(3) # Stormy
        elif h > 75 and c > 70:
            y.append(2) # Rainy
        elif c > 50:
            y.append(1) # Cloudy
        else:
            y.append(0) # Sunny
            
    return X, np.array(y), ["Temperature", "Humidity", "Cloud Cover", "Wind Speed"], ["Sunny", "Cloudy", "Rainy", "Stormy"]

def train_and_save_model():
    # Generate synthetic dataset
    X, y, feature_names, target_names = generate_weather_data()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and train Decision Tree Classifier
    clf = DecisionTreeClassifier(random_state=42, max_depth=5)
    clf.fit(X_train, y_train)

    # Save the model
    joblib.dump(clf, 'weather_model.joblib')
    
    # Save feature names and target names for later use
    joblib.dump({
        'feature_names': feature_names,
        'target_names': target_names
    }, 'model_metadata.joblib')

    print("Weather model and metadata saved successfully.")
    print(f"Accuracy on test set: {clf.score(X_test, y_test):.2f}")

if __name__ == "__main__":
    train_and_save_model()
