"""API REST FastAPI : exposition de la fonction predict() du modèle churn."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict_model

MODEL_PATH = Path(__file__).resolve().parent / "classifier.joblib"

app = FastAPI(title="Churn Prediction API", version="1.0")


def _load():
    """Charge le modèle entraîné depuis le disque (None s'il est absent)."""
    try:
        return load_model(str(MODEL_PATH))
    except FileNotFoundError:
        return None


STATE = {"model": _load()}


class ClientFeatures(BaseModel):
    """Caractéristiques d'un client de la banque."""

    CreditScore: int
    Gender: int  # 0 = Female, 1 = Male
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "CreditScore": 720,
                "Gender": 0,
                "Age": 35,
                "Tenure": 5,
                "Balance": 85000.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 72000.0,
            }
        }
    }


@app.get("/")
def index():
    """Page d'accueil de l'API."""
    return {"message": "API de prédiction du churn. Documentation sur /docs"}


@app.post("/predict")
def predict(features: ClientFeatures):
    """Effectue une prédiction à partir des caractéristiques d'un client.

    Args:
        features (ClientFeatures): les 9 caractéristiques du client.

    Returns:
        dict: la prédiction (1 = le client va partir, 0 = il va rester).

    Raises:
        HTTPException: si le modèle est absent ou si la prédiction échoue.
    """
    model = STATE["model"]
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non chargé : lancez d'abord python main.py --save",
        )
    try:
        prediction = predict_model(model, features.model_dump())
    except (ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=500, detail=f"Erreur de prédiction : {exc}"
        ) from exc
    message = "Le client va PARTIR" if prediction == 1 else "Le client va RESTER"
    return {"prediction": prediction, "message": message}
