"""
app.py — Flask web application for the MRL Exceedance Classifier
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from flask import Flask, render_template, request, jsonify

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"

app = Flask(__name__)

# ── Load model artefacts ────────────────────────────────────────────────────
def load_model():
    pipeline = joblib.load(MODELS_DIR / "pipeline.pkl")
    feature_cols = joblib.load(MODELS_DIR / "feature_cols.pkl")
    with open(MODELS_DIR / "metrics.json") as f:
        metrics = json.load(f)
    feat_imp = pd.read_csv(MODELS_DIR / "feature_importance.csv")
    return pipeline, feature_cols, metrics, feat_imp

try:
    PIPELINE, FEATURE_COLS, METRICS, FEAT_IMP = load_model()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    print(f"[WARN] Model not loaded: {e}. Run train.py first.")

# ── Lookup tables ───────────────────────────────────────────────────────────
ORIGIN_MAP  = {"Domestic (U.S.)": "1", "Imported": "2", "Unknown": "3"}
DIST_MAP    = {"Distribution Center": "D", "Wholesale": "H", "Wholesale & Retail": "L", "Retail": "R", "Terminal Market": "T"}
CLAIM_MAP   = {"No Claim": "NC", "Other": "OT", "Organic": "PO", "Pesticide Free": "PP"}
TOP_STATES  = ["CA", "NY", "TX", "FL", "MI", "OH", "MD", "WA", "CO", "NC"]

COMMODITY_NAMES = {
    "AP": "Apples", "BB": "Blueberries", "BN": "Bananas", "BR": "Broccoli",
    "BZ": "Blueberries (Frozen)", "CB": "Cabbage", "CF": "Cauliflower",
    "CH": "Cherries", "CL": "Celery", "CO": "Corn", "CR": "Carrots",
    "CT": "Cantaloupe", "EP": "Bell Pepper", "GF": "Grapefruit",
    "GR": "Grapes", "GT": "Green Beans", "KA": "Kale",
    "LE": "Lettuce", "MN": "Mandarin Oranges", "MU": "Mushrooms",
    "NE": "Nectarines", "OC": "Cucumbers", "OG": "Oranges",
    "ON": "Onions", "PE": "Peaches", "PL": "Plums", "PN": "Peanuts",
    "PO": "Potatoes", "PP": "Sweet Bell Peppers", "PT": "Pears",
    "RD": "Radish", "SA": "Spinach", "SC": "Sweet Corn", "SF": "Strawberries",
    "SQ": "Summer Squash", "SS": "Sweet Potatoes", "TM": "Tomatoes",
    "WA": "Watermelon", "YB": "Green Beans (Canned)", "ZU": "Zucchini",
}


def encode_input(form) -> np.ndarray:
    """Convert form input into feature vector."""
    concen     = float(form.get("concen", 0.1))
    tolerance  = float(form.get("tolerance", 1.0))
    lod        = float(form.get("lod", 0.01))
    month      = int(form.get("month", 6))
    origin     = form.get("origin", "1")
    disttype   = form.get("disttype", "R")
    claim      = form.get("claim", "NC")
    state      = form.get("state", "CA")
    testclass  = form.get("testclass", "A")
    pest_freq  = float(form.get("pest_freq", 1000))
    commod_freq = float(form.get("commod_freq", 500))

    dist_enc   = {"D": 0, "H": 1, "L": 2, "R": 3, "T": 4}.get(disttype, 3)
    origin_enc = {"1": 0, "2": 1, "3": 2}.get(origin, 2)
    claim_enc  = {"NC": 0, "OT": 1, "PO": 2, "PP": 3}.get(claim, 0)

    row = {
        "concen_to_tol_ratio": concen / max(tolerance, 1e-9),
        "log_concen": np.log1p(concen),
        "log_tolerance": np.log1p(tolerance),
        "log_lod": np.log1p(lod),
        "lod_to_tol_ratio": lod / max(tolerance, 1e-9),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "origin_enc": origin_enc,
        "disttype_enc": dist_enc,
        "claim_enc": claim_enc,
        "is_enforcement": 1 if testclass == "E" else 0,
        "log_pest_freq": np.log1p(pest_freq),
        "log_commod_freq": np.log1p(commod_freq),
    }
    for feature in FEATURE_COLS:
        if feature.startswith("state_"):
            row[feature] = 1 if feature == f"state_{state}" else 0

    return np.array([[row[f] for f in FEATURE_COLS]])


# ── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    metrics = METRICS if MODEL_LOADED else {}
    return render_template("index.html", metrics=metrics, model_loaded=MODEL_LOADED)


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    X = encode_input(request.form)
    prob = float(PIPELINE.predict_proba(X)[0, 1])
    pred = int(prob >= 0.5)

    risk_label = "LOW" if prob < 0.3 else "MEDIUM" if prob < 0.6 else "HIGH"
    risk_color = "success" if prob < 0.3 else "warning" if prob < 0.6 else "danger"

    return jsonify({
        "probability": round(prob * 100, 2),
        "prediction": pred,
        "risk_label": risk_label,
        "risk_color": risk_color,
        "message": "Sample likely EXCEEDS MRL" if pred else "Sample likely WITHIN MRL",
    })


@app.route("/api/metrics")
def api_metrics():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded"}), 503
    return jsonify(METRICS)


@app.route("/api/feature_importance")
def api_feature_importance():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded"}), 503
    top = FEAT_IMP.head(15)
    return jsonify({
        "features": top["feature"].tolist(),
        "coefficients": top["coefficient"].tolist(),
        "abs_coef": top["abs_coef"].tolist(),
    })


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", metrics=METRICS if MODEL_LOADED else {},
                           model_loaded=MODEL_LOADED)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)
