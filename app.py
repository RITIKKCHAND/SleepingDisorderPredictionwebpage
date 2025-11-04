import warnings
warnings.filterwarnings("ignore")
from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)
model = joblib.load('decisiontree.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            float(request.form['age']),
            float(request.form['gender']),
            float(request.form['occupation']),
            float(request.form['sleep_duration']),
            float(request.form['quality_of_sleep']),
            float(request.form['physical_activity_level']),
            float(request.form['stress_level']),
            float(request.form['bmi_category']),
            float(request.form['heart_rate']),
            float(request.form['daily_steps']),
            float(request.form['systolic_bp']),
            float(request.form['diastolic_bp']),
            float(request.form['caffeine_intake'])
        ]

        prediction = model.predict([features])[0]

        if prediction == 0:
            result_text = "No Sleeping Disorder Detected 😴"
        elif prediction == 1:
            result_text = "Mild Sleeping Disorder 💤"
        else:
            result_text = "Severe Sleeping Disorder ⚠️"

        return render_template('result.html', result=result_text)

    except Exception as e:
        return render_template('result.html', result=f"Error: {e}")

if __name__ == '__main__':
    app.run(debug=True)
