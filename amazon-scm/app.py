import json
import os
import sys

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from predict import get_categories, predict  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

app = Flask(__name__)


@app.route("/")
def index():
    categories = get_categories()
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
    return render_template("index.html", categories=categories, metrics=metrics)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    required = [
        "supplier_reliability_score",
        "warehouse_inventory_level",
        "order_quantity",
        "shipping_distance_km",
        "shipping_method",
        "weather_condition",
        "processing_time_hours",
        "order_priority",
    ]
    missing = [k for k in required if k not in payload]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        result = predict(payload)
        return jsonify(result)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {e}"}), 500


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
