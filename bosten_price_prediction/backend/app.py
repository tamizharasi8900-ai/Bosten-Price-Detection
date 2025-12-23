from flask import Flask, render_template, request, flash, redirect
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from urllib.parse import urlencode

# ------------------------------------------------------
# Correct Base Path (project root)
# ------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

# ------------------------------------------------------
# Flask App — tell it where templates/static are located
# ------------------------------------------------------
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static")
)
app.secret_key = "super_secret_key"

# ------------------------------------------------------
# Load Saved Model
# ------------------------------------------------------
MODEL_PATH = BASE_DIR / "backend" / "models" / "best_model.joblib"

if not MODEL_PATH.exists():
    raise RuntimeError("Model not found! Run model_train.py first.")

saved = joblib.load(MODEL_PATH)
model = saved["model"]
scaler = saved["scaler"]
metadata = saved.get("metadata", {})

# 13 Boston Housing Features
FEATURE_NAMES = [
    'CRIM','ZN','INDUS','CHAS','NOX','RM',
    'AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT'
]

# ------------------------------------------------------
# MAIN PAGE: SHOW FORM + HANDLE PREDICTION
# ------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    # Fill example values if user came from /example redirect
    example_data = {f: request.args.get(f, "") for f in FEATURE_NAMES}

    if request.method == "POST":
        try:
            values = {}
            for f in FEATURE_NAMES:
                v = request.form.get(f, "").strip()
                values[f] = float(v) if v != "" else np.nan

            df = pd.DataFrame([values])
            df = df.reindex(columns=FEATURE_NAMES)
            df = df.fillna(df.median())

            X_scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
            prediction = float(model.predict(X_scaled)[0])

        except Exception as e:
            flash(f"Prediction Error: {e}", "danger")

    return render_template(
        "index.html",
        features=FEATURE_NAMES,
        example=example_data,
        prediction=prediction,
        metadata=metadata
    )

# ------------------------------------------------------
# EXAMPLE BUTTON — redirects to "/" with pre-filled input values
# ------------------------------------------------------
@app.route("/example", methods=["GET"])
def example():
    example_vals = {
        'CRIM': 0.1, 'ZN': 12.5, 'INDUS': 7.87, 'CHAS': 0, 'NOX': 0.524,
        'RM': 6.5, 'AGE': 45, 'DIS': 5.0, 'RAD': 4, 'TAX': 300,
        'PTRATIO': 18.0, 'B': 390.0, 'LSTAT': 9.5
    }

    query = urlencode(example_vals)
    return redirect(f"/?{query}")

# ------------------------------------------------------
# RUN FLASK
# ------------------------------------------------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
