"""Loads the trained model artifacts and exposes a single predict() function."""
import os

import joblib
import numpy as np
import pandas as pd

from preprocess import CATEGORICAL_COLS, FEATURE_ORDER, TARGET_COL

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

_model = None
_scaler = None
_encoders = None


def _load():
    global _model, _scaler, _encoders
    if _model is None:
        _model = joblib.load(os.path.join(MODELS_DIR, "model.pkl"))
        _scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        _encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    return _model, _scaler, _encoders


def get_categories():
    """Returns the valid category options for each categorical field, for
    populating dropdowns in the dashboard."""
    _, _, encoders = _load()
    return {col: list(encoders[col].classes_) for col in CATEGORICAL_COLS}


def predict(payload: dict) -> dict:
    """
    payload keys (all required):
        supplier_reliability_score (float, 0-1)
        warehouse_inventory_level (int)
        order_quantity (int)
        shipping_distance_km (float)
        shipping_method (str)
        weather_condition (str)
        processing_time_hours (float)
        order_priority (str)
    """
    model, scaler, encoders = _load()

    row = {k: payload[k] for k in FEATURE_ORDER}
    df = pd.DataFrame([row])

    for col in CATEGORICAL_COLS:
        le = encoders[col]
        if df.at[0, col] not in le.classes_:
            raise ValueError(
                f"Unknown value '{df.at[0, col]}' for '{col}'. "
                f"Expected one of {list(le.classes_)}."
            )
        df[col] = le.transform(df[col])

    X_scaled = scaler.transform(df[FEATURE_ORDER])

    pred_encoded = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]

    label_encoder = encoders[TARGET_COL]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]
    class_probabilities = {
        cls: float(p)
        for cls, p in zip(label_encoder.classes_, proba)
    }

    return {
        "prediction": pred_label,
        "confidence": float(np.max(proba)),
        "probabilities": class_probabilities,
    }


if __name__ == "__main__":
    sample = {
        "supplier_reliability_score": 0.65,
        "warehouse_inventory_level": 300,
        "order_quantity": 420,
        "shipping_distance_km": 1500,
        "shipping_method": "Road",
        "weather_condition": "Storm",
        "processing_time_hours": 36,
        "order_priority": "High",
    }
    print(predict(sample))
