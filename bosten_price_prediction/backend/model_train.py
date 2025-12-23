# backend/model_train.py
import joblib
import json
from pathlib import Path
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score

from model_utils import load_boston_dataset, preprocess, split_data

MODEL_DIR = Path(__file__).resolve().parent / 'models'
MODEL_DIR.mkdir(exist_ok=True)

def main():
    print("Loading dataset...")
    X, y = load_boston_dataset()

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Preprocessing (scaling)...")
    X_train_s, scaler = preprocess(X_train, scaler=None, fit_scaler=True)
    X_test_s, _ = preprocess(X_test, scaler=scaler, fit_scaler=False)

    print("Training LinearRegression...")
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    lr_preds = lr.predict(X_test_s)
    lr_mse = mean_squared_error(y_test, lr_preds)
    lr_r2 = r2_score(y_test, lr_preds)

    print("Training RidgeCV...")
    alphas = [0.1, 1.0, 10.0, 50.0, 100.0]
    ridge = RidgeCV(alphas=alphas, cv=5)
    ridge.fit(X_train_s, y_train)
    ridge_preds = ridge.predict(X_test_s)
    ridge_mse = mean_squared_error(y_test, ridge_preds)
    ridge_r2 = r2_score(y_test, ridge_preds)

    print("\nEvaluation:")
    print(f"LinearRegression -> MSE: {lr_mse:.4f}, R2: {lr_r2:.4f}")
    print(f"RidgeCV -> MSE: {ridge_mse:.4f}, R2: {ridge_r2:.4f}, alpha: {ridge.alpha_}")

    best_model = ridge if ridge_r2 >= lr_r2 else lr
    best_name = 'ridge' if best_model is ridge else 'linear'

    metadata = {
        "model": best_name,
        "linear": {"mse": float(lr_mse), "r2": float(lr_r2)},
        "ridge": {"mse": float(ridge_mse), "r2": float(ridge_r2), "alpha": float(ridge.alpha_)},
    }

    save_path = MODEL_DIR / "best_model.joblib"
    joblib.dump({"model": best_model, "scaler": scaler, "metadata": metadata}, save_path)
    meta_path = MODEL_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(f"\nBest model ({best_name}) saved to {save_path}")
    print(f"Metadata saved to {meta_path}")

if __name__ == "__main__":
    main()
