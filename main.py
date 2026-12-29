
import os
from typing import Literal, Optional
import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

model = joblib.load("heart_model.pkl")
app = FastAPI(title="Heart Disease API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Patient(BaseModel):
    Age: int
    Sex: Literal["M", "F"]
    ChestPainType: Literal["TA", "ATA", "NAP", "ASY"]
    RestingBP: Optional[float] = None
    Cholesterol: Optional[float] = None
    FastingBS: Literal[0, 1]
    RestingECG: Literal["Normal", "ST", "LVH"]
    MaxHR: int
    ExerciseAngina: Literal["Y", "N"]
    Oldpeak: float
    ST_Slope: Literal["Up", "Flat", "Down"]

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(p: Patient, x_api_key: Optional[str] = Header(None)):
    key = os.getenv("API_KEY")
    if key and x_api_key != key:
        raise HTTPException(401, "Invalid API key")
    df = pd.DataFrame([p.model_dump()])
    for c in ["RestingBP", "Cholesterol"]:
        df[c] = df[c].astype(float).replace(0, float("nan"))
    prob = float(model.predict_proba(df)[0, 1])
    return {"prediction": int(prob >= 0.5), "probability": round(prob, 3)}
