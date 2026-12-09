import json
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR.parent / "models" / "model.pkl"
INPUT_PATH = BASE_DIR / "input.json"
OUTPUT_PATH = BASE_DIR / "output.json"


def write_output(data):
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    threshold = float(saved["threshold"])
    features = saved["features"]

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        input_data = json.load(file)

    if not isinstance(input_data, dict):
        raise ValueError("input.json must contain a JSON object.")

    missing_features = [name for name in features if name not in input_data]
    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    X_new = pd.DataFrame(
        [[input_data[name] for name in features]],
        columns=features,
    )
    X_new = X_new.apply(pd.to_numeric, errors="raise")
    fraud_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(X_new)[0, fraud_index])
    class_id = int(probability >= threshold)

    result = {
        "prediction": "Fraud" if class_id == 1 else "Legitimate",
        "class_id": class_id,
        "probability": round(probability, 4),
        "threshold": threshold,
        "status": "success",
    }

except Exception as error:
    result = {
        "status": "error",
        "error": str(error),
    }

write_output(result)
print(f"Result saved to: {OUTPUT_PATH}")