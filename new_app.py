from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib

# Initialize Flask app
app = Flask(__name__)

# Load trained model and feature list
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")

# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction API (HTML form)
@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_values = []

        # Read inputs in the same order as training
        for feature in features:
            value = request.form.get(feature)

            if value is None or value == "":
                return render_template(
                    "index.html",
                    prediction="Error: Please fill all input fields"
                )

            input_values.append(float(value))

        # Convert input to numpy array
        input_array = np.array(input_values).reshape(1, -1)

        # Make prediction
        prediction = model.predict(input_array)[0]

        return render_template(
            "index.html",
            prediction=f"Predicted AQI: {round(prediction, 2)}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=f"Error occurred: {str(e)}"
        )


# JSON API (for frontend / mobile / testing)
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()
        input_values = []

        for feature in features:
            if feature not in data:
                return jsonify({"error": f"Missing feature: {feature}"})

            input_values.append(float(data[feature]))

        input_array = np.array(input_values).reshape(1, -1)
        prediction = model.predict(input_array)[0]

        return jsonify({
            "predicted_aqi": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# Run the app
if __name__ == "__main__":
    app.run(debug=True)
