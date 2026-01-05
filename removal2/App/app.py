from flask import Flask, request, jsonify, render_template
import joblib
import json
import pandas as pd

app = Flask(__name__)

# ========= LOAD MODEL & PREPROCESSING ASSETS =========

rf_model = joblib.load("C:/removal2/App/rf_promotion_status.pkl")
label_encoder = joblib.load("C:/removal2/App/promotion_status_label_encoder.pkl")
encoders = joblib.load("C:/removal2/App/categorical_encoders.pkl")

with open("C:/removal2/App/selected_features.json") as f:
    selected_features = json.load(f)

print("\nLoaded Selected Predictors:", selected_features)


# ========= HOME PAGE =========
@app.route("/")
def home():
    return render_template("index.html")


# ========= PREDICT API =========
@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    df = pd.DataFrame([data])

    # keep only selected predictors
    df = df[selected_features]

    # ===== CATEGORICAL ENCODING =====
    for col in df.columns:
        if col in encoders:

            df[col] = df[col].astype(str)

            valid_classes = set(encoders[col].classes_)

            # validation — avoids unseen labels
            if df[col].iloc[0] not in valid_classes:
                return jsonify({
                    "error": f"Invalid value for '{col}'",
                    "allowed_values": list(valid_classes)
                }), 400

            df[col] = encoders[col].transform(df[col])

    # ===== PREDICT =====
    pred = rf_model.predict(df)[0]

    decoded_prediction = label_encoder.inverse_transform([pred])[0]

    return jsonify({
        "prediction": decoded_prediction
    })


if __name__ == "__main__":
    app.run(debug=True)
