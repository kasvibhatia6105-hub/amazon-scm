"""
Trains the delivery-risk Random Forest model and saves all artifacts
(model, scaler, label encoders) needed for inference.

Usage:
    python src/train.py
    python src/train.py --data path/to/your_real_dataset.csv
"""
import argparse
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed when run as a script
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from preprocess import CATEGORICAL_COLS, FEATURE_ORDER, TARGET_COL, clean, load_raw

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def main(data_path: str):
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = clean(load_raw(data_path))

    # Encode categoricals (including the target) and keep the encoders so
    # predict.py can decode model output back to "Low"/"Medium"/"High".
    encoders = {}
    for col in CATEGORICAL_COLS + [TARGET_COL]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df[FEATURE_ORDER]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=encoders[TARGET_COL].classes_
    )
    print(f"Accuracy: {acc:.4f}\n")
    print(report)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=encoders[TARGET_COL].classes_)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"))
    plt.close()

    # Feature importance
    importances = pd.Series(model.feature_importances_, index=FEATURE_ORDER)
    importances = importances.sort_values(ascending=False)
    plt.figure()
    importances.plot(kind="bar")
    plt.title("Feature Importance - Random Forest")
    plt.xlabel("Features")
    plt.ylabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, "feature_importance.png"))
    plt.close()

    # Persist artifacts
    joblib.dump(model, os.path.join(MODELS_DIR, "model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(MODELS_DIR, "encoders.pkl"))

    metrics = {
        "accuracy": acc,
        "feature_importance": importances.to_dict(),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model, scaler, encoders, and metrics to {MODELS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=os.path.join(
            os.path.dirname(__file__),
            "..",
            "data",
            "amazon_supply_chain_balanced_dataset_shuffled.csv",
        ),
    )
    args = parser.parse_args()
    main(args.data)
