"""Kazi/Nyumba Price — property sale-price model service.

Serves the trained Nairobi sale-price estimator over HTTP. The Next.js app (or any
client) posts property attributes and gets a fair-value price estimate in KSh, plus a
rough confidence band derived from the model's test error. ML only; no business logic.

Endpoints:
  GET  /health         -> liveness, model metrics, and the valid locations / types
  POST /predict-price  -> {propertyType, location, bedrooms, bathrooms} -> {price_ksh, range, ...}
"""
import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = os.environ.get("PRICE_MODEL_PATH", "sale_model.joblib")
_ART = None


def _load():
    global _ART
    if _ART is None:
        _ART = joblib.load(MODEL_PATH)
    return _ART


class PredictIn(BaseModel):
    propertyType: str = Field(..., examples=["Apartment"])
    location: str = Field(..., examples=["Kilimani"])
    bedrooms: float = Field(0, ge=0, le=20)
    bathrooms: float = Field(0, ge=0, le=20)


app = FastAPI(title="Nairobi Price Model Service", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",")],
    allow_methods=["*"], allow_headers=["*"],
)


@app.on_event("startup")
def _warm():
    _load()


@app.get("/health")
def health():
    art = _load()
    return {"status": "ok", "model": art["metrics"]["model"], "target": art["target"],
            "metrics": art["metrics"], "locations": art["locations"],
            "property_types": art["property_types"]}


@app.post("/predict-price")
def predict_price(p: PredictIn):
    art = _load()
    row = pd.DataFrame([{ "propertyType": p.propertyType, "Location": p.location,
                          "Bedroom": p.bedrooms, "bathroom": p.bathrooms }])
    log_pred = float(art["pipeline"].predict(row)[0])
    price = float(np.expm1(log_pred)) if art.get("log_target") else log_pred
    # rough confidence band from the model's test MAPE
    mape = art["metrics"].get("mape_pct", 30) / 100.0
    known_loc = p.location in art["locations"]
    return {
        "price_ksh": round(price),
        "range_ksh": [round(price * (1 - mape)), round(price * (1 + mape))],
        "currency": "KES",
        "inputs": p.model_dump(),
        "known_location": known_loc,
        "note": None if known_loc else "Location not in training set; estimate uses fallback and is less reliable.",
        "model": art["metrics"]["model"],
    }
