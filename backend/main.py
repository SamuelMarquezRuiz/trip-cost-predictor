"""FastAPI backend serving the trip-cost prediction model and form schema."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import features  # noqa: F401
from preprocessing import RAW_FEATURE_COLUMNS  # noqa: E402

MODEL_PATH = BACKEND_DIR / "trip_model.joblib"
SCHEMA_PATH = BACKEND_DIR / "schema.json"

DEFAULT_CORS_ORIGINS = [
    "http://localhost:4200",
    "https://samuelmarquezruiz.github.io",
]


def _get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    if not raw.strip():
        return DEFAULT_CORS_ORIGINS
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    return origins or DEFAULT_CORS_ORIGINS


app = FastAPI(title="Trip Cost Predictor API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TripPredictionRequest(BaseModel):
    """Optional trip attributes; any omitted or null fields use dataset defaults."""

    model_config = ConfigDict(extra="ignore")

    MES: int | None = None
    DESTESP: int | None = None
    PAISDEST: int | None = None
    CCAADEST: int | None = None
    MOTIV: int | None = None
    TIPOVIAJ: int | None = None
    NPERNOC_CORR: float | None = None
    ALOJAPRIN: int | None = None
    TRANSPRIN: int | None = None
    PAQUETE: int | None = None
    BLOQUE_ETAPAS: int | None = None
    VIAJA_SOLO: int | None = None
    VIAJA_PAREJA: int | None = None
    VIAJA_HIJOS: int | None = None
    VIAJA_OTROSFAMILIARES: int | None = None
    VIAJA_AMIGOS: int | None = None
    VIAJA_COMPTRABAJO: int | None = None
    MIEMV: float | None = None
    MIEMV_15MAS: float | None = None
    MIEMV_15MENOS: float | None = None
    SEXO: int | None = None
    EDAD: float | None = None
    CCAA_RESIDENCIA: int | None = None
    TAMAMU: int | None = None
    URBA: int | None = None
    NIVELEST: int | None = None
    RELAECON: int | None = None
    TIPHOGAR: int | None = None
    MH: float | None = None
    VIVSEC: int | None = None
    INGR_HOG: int | None = None


def _load_artifacts() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}. Run backend/train.py first.")
    if not SCHEMA_PATH.exists():
        raise RuntimeError(f"Schema file not found at {SCHEMA_PATH}. Run backend/train.py first.")
    model = joblib.load(MODEL_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return model, schema


_model: Any | None = None
_schema: dict[str, Any] | None = None


def get_artifacts() -> tuple[Any, dict[str, Any]]:
    global _model, _schema
    if _model is None or _schema is None:
        _model, _schema = _load_artifacts()
    return _model, _schema


@app.get("/health")
def health() -> dict[str, str]:
    """Simple health-check endpoint."""
    return {"status": "ok"}


@app.get("/schema")
def get_schema() -> dict[str, Any]:
    """Serve dataset-driven form schema."""
    try:
        _, schema = get_artifacts()
        return schema
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict")
def predict_trip_cost(payload: TripPredictionRequest) -> dict[str, Any]:
    """Predict total trip cost in EUR from optional user inputs."""
    try:
        model, schema = get_artifacts()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    defaults = {field["name"]: field["default"] for field in schema["fields"]}
    raw_input = payload.model_dump()

    row: dict[str, float | int | None] = {}
    provided_fields: dict[str, float | int] = {}
    defaults_applied: dict[str, float | int] = {}

    for col in RAW_FEATURE_COLUMNS:
        val = raw_input.get(col)
        if val is not None:
            row[col] = val
            provided_fields[col] = val
        else:
            default_val = defaults.get(col)
            row[col] = default_val
            if default_val is not None:
                defaults_applied[col] = default_val

    df = pd.DataFrame([row], columns=RAW_FEATURE_COLUMNS)
    df["ANYO"] = int(schema.get("reference_year") or 2025)
    prediction = float(model.predict(df)[0])
    prediction = max(0.0, prediction)

    return {
        "estimated_cost": round(prediction, 2),
        "currency": schema.get("currency", "EUR"),
        "provided_count": len(provided_fields),
        "defaulted_count": len(defaults_applied),
        "provided_fields": provided_fields,
    }
