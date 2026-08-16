import os
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "spam_model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    message = [data["message"]]

    message_tfidf = vectorizer.transform(message)

    prediction = model.predict(message_tfidf)
    probability = model.predict_proba(message_tfidf)

    return jsonify({
        "prediction": prediction[0],
        "ham_probability": float(probability[0][0]),
        "spam_probability": float(probability[0][1])
    })