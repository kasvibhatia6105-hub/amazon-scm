"""Shared preprocessing logic used by both training and prediction,
so the dashboard and the notebook can never drift out of sync."""
import pandas as pd

DROP_COLS = ["order_id", "order_date", "delayed", "delivery_risk"]
TARGET_COL = "delivery_risk_label"
CATEGORICAL_COLS = ["shipping_method", "weather_condition", "order_priority"]

FEATURE_ORDER = [
    "supplier_reliability_score",
    "warehouse_inventory_level",
    "order_quantity",
    "shipping_distance_km",
    "shipping_method",
    "weather_condition",
    "processing_time_hours",
    "order_priority",
]


def load_raw(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop leakage / non-predictive columns and duplicate rows."""
    df = df.drop_duplicates()
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    return df.drop(columns=cols_to_drop)


def split_features_target(df: pd.DataFrame):
    X = df[FEATURE_ORDER].copy()
    y = df[TARGET_COL].copy() if TARGET_COL in df.columns else None
    return X, y
