const RISK_ANGLE = { Low: -62, Medium: 0, High: 62 };
const RISK_COLOR = { Low: "var(--risk-low)", Medium: "var(--risk-medium)", High: "var(--risk-high)" };

const form = document.getElementById("predict-form");
const submitBtn = document.getElementById("submit-btn");
const needle = document.getElementById("needle");
const riskLabel = document.getElementById("risk-label");
const riskConfidence = document.getElementById("risk-confidence");
const errorBox = document.getElementById("error-box");
const statusDot = document.getElementById("status-dot");

function fieldValue(id) {
  const el = document.getElementById(id);
  return el.type === "number" ? parseFloat(el.value) : el.value;
}

function setGauge(probabilities) {
  // Weighted needle angle so it reflects the full probability spread,
  // not just the winning class.
  const angle = Object.entries(probabilities).reduce(
    (sum, [cls, p]) => sum + RISK_ANGLE[cls] * p,
    0
  );
  needle.style.transform = `rotate(${angle}deg)`;
}

function setProbabilityBars(probabilities) {
  document.querySelectorAll(".prob-row").forEach((row) => {
    const cls = row.dataset.class;
    const p = probabilities[cls] ?? 0;
    row.querySelector(".prob-bar-fill").style.width = `${(p * 100).toFixed(1)}%`;
    row.querySelector(".prob-pct").textContent = `${(p * 100).toFixed(0)}%`;
  });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.textContent = "";
  submitBtn.disabled = true;
  submitBtn.textContent = "Assessing\u2026";

  const payload = {
    supplier_reliability_score: fieldValue("supplier_reliability_score"),
    warehouse_inventory_level: fieldValue("warehouse_inventory_level"),
    order_quantity: fieldValue("order_quantity"),
    shipping_distance_km: fieldValue("shipping_distance_km"),
    shipping_method: fieldValue("shipping_method"),
    weather_condition: fieldValue("weather_condition"),
    processing_time_hours: fieldValue("processing_time_hours"),
    order_priority: fieldValue("order_priority"),
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) throw new Error(data.error || "Prediction failed");

    riskLabel.textContent = data.prediction;
    riskLabel.style.color = RISK_COLOR[data.prediction] || "var(--text)";
    riskConfidence.textContent = `${(data.confidence * 100).toFixed(1)}% confidence`;
    statusDot.style.background = RISK_COLOR[data.prediction];
    statusDot.style.boxShadow = `0 0 8px ${RISK_COLOR[data.prediction]}`;

    setGauge(data.probabilities);
    setProbabilityBars(data.probabilities);
  } catch (err) {
    errorBox.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Assess Risk";
  }
});

// Run an initial assessment on load with the default field values
form.dispatchEvent(new Event("submit"));
