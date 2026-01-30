from flask import Flask, request, render_template
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load model
model_path = os.path.join(os.path.dirname(__file__), "student_dropout_model.pkl")
model = joblib.load(model_path)

# Feature order (MUST match training)
feature_columns = [
"Marital status","Application mode","Application order","Course",
"Daytime/evening attendance","Previous qualification",
"Previous qualification (grade)","Nacionality",
"Mother's qualification","Father's qualification",
"Mother's occupation","Father's occupation","Admission grade",
"Displaced","Educational special needs","Debtor",
"Tuition fees up to date","Gender","Scholarship holder",
"Age at enrollment","International",
"Curricular units 1st sem (credited)",
"Curricular units 1st sem (enrolled)",
"Curricular units 1st sem (evaluations)",
"Curricular units 1st sem (approved)",
"Curricular units 1st sem (grade)",
"Curricular units 1st sem (without evaluations)",
"Curricular units 2nd sem (credited)",
"Curricular units 2nd sem (enrolled)",
"Curricular units 2nd sem (evaluations)",
"Curricular units 2nd sem (approved)",
"Curricular units 2nd sem (grade)",
"Curricular units 2nd sem (without evaluations)",
"Unemployment rate","Inflation rate","GDP"
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = []

        for col in feature_columns:
            values.append(float(request.form[col]))

        features = np.array(values).reshape(1,-1)

        prediction = model.predict(features)[0]

        if prediction == 1:
            result = "⚠️ Student likely to Drop Out"
        else:
            result = "✅ Student likely to Continue"

        return render_template("result.html", prediction_text=result)

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
