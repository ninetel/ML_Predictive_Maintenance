from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

model_path = os.path.join("models", "xgb_model.pkl")
model = joblib.load(model_path)


app = FastAPI(title="Predictive Maintenance API")

class SensorData(BaseModel):
    Air_temperature: float
    Process_temperature: float
    Rotational_speed: float
    Torque: float
    Tool_wear: float
    Type: int  #

@app.post("/predict")
def predict(data: SensorData):
    input_array = np.array([[data.Air_temperature,
                             data.Process_temperature,
                             data.Rotational_speed,
                             data.Torque,
                             data.Tool_wear,
                             data.Type]])
    
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]

    return {
        "prediction": int(prediction),
        "failure_probability": float(round(probability, 4))
    }
