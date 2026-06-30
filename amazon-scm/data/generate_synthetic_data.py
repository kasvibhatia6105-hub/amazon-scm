"""
Generates a synthetic, balanced version of the Amazon supply-chain dataset.

This exists ONLY because the real dataset wasn't available when this project
was scaffolded. The column names, ranges, and categories match the original
notebook's data exactly, so the rest of the pipeline (preprocessing, training,
the dashboard) works unchanged.

Replace this file's output (amazon_supply_chain_balanced_dataset_shuffled.csv)
with your real dataset whenever you have it, then re-run src/train.py.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG = np.random.default_rng(42)
N_PER_CLASS = 1452  # ~4356 rows total, balanced across 3 classes, like the original

SHIPPING_METHODS = ["Road", "Sea", "Air", "Rail"]
WEATHER_CONDITIONS = ["Clear", "Rain", "Storm", "Snow"]
ORDER_PRIORITIES = ["Low", "Medium", "High"]
RISK_LABELS = ["Low", "Medium", "High"]  # delivery_risk_label target


def _random_dates(n, start="2023-01-01", end="2023-06-30"):
    start_dt = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)
    span = (end_dt - start_dt).days
    offsets = RNG.integers(0, span, size=n)
    hours = RNG.integers(0, 24, size=n)
    return [start_dt + timedelta(days=int(d), hours=int(h)) for d, h in zip(offsets, hours)]


def _generate_class(risk_label, n):
    """Generate n rows whose feature distributions are shifted to plausibly
    produce the given risk label, with noise so the problem isn't trivial."""
    if risk_label == "Low":
        supplier_reliability = RNG.uniform(0.85, 1.0, n)
        processing_time = RNG.uniform(2, 12, n)
        weather_weights = [0.55, 0.30, 0.10, 0.05]
        distance = RNG.uniform(20, 600, n)
    elif risk_label == "Medium":
        supplier_reliability = RNG.uniform(0.70, 0.90, n)
        processing_time = RNG.uniform(10, 24, n)
        weather_weights = [0.30, 0.35, 0.25, 0.10]
        distance = RNG.uniform(300, 1200, n)
    else:  # High
        supplier_reliability = RNG.uniform(0.60, 0.78, n)
        processing_time = RNG.uniform(20, 48, n)
        weather_weights = [0.10, 0.25, 0.45, 0.20]
        distance = RNG.uniform(700, 2000, n)

    weather = RNG.choice(WEATHER_CONDITIONS, size=n, p=weather_weights)
    shipping_method = RNG.choice(SHIPPING_METHODS, size=n, p=[0.45, 0.25, 0.15, 0.15])
    order_priority = RNG.choice(ORDER_PRIORITIES, size=n, p=[0.4, 0.4, 0.2])
    warehouse_inventory = RNG.integers(50, 5000, n)
    order_quantity = RNG.integers(5, 500, n)
    delayed = RNG.choice([True, False], size=n, p=[0.65, 0.35] if risk_label == "High" else [0.15, 0.85])

    return pd.DataFrame({
        "supplier_reliability_score": np.round(supplier_reliability, 2),
        "warehouse_inventory_level": warehouse_inventory,
        "order_quantity": order_quantity,
        "shipping_distance_km": np.round(distance, 1),
        "shipping_method": shipping_method,
        "weather_condition": weather,
        "processing_time_hours": np.round(processing_time, 1),
        "order_priority": order_priority,
        "delayed": delayed,
        "delivery_risk": risk_label,
        "delivery_risk_label": risk_label,
    })


def generate(n_per_class=N_PER_CLASS):
    frames = [_generate_class(label, n_per_class) for label in RISK_LABELS]
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    df.insert(0, "order_id", np.arange(1, len(df) + 1))
    df.insert(1, "order_date", _random_dates(len(df)))
    return df


if __name__ == "__main__":
    df = generate()
    out_path = "data/amazon_supply_chain_balanced_dataset_shuffled.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print(df["delivery_risk_label"].value_counts())
