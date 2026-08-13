"""
MedFusion AI - Main Flask Application
Multi-Modal Intelligent Healthcare Diagnosis and Decision Support System
"""
import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, render_template, jsonify

app = Flask(__name__)

# ─── Load Models ─────────────────────────────────────────────────────────────
def load_model(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

heart_model    = load_model('models/heart_model.pkl')
diabetes_model = load_model('models/diabetes_model.pkl')

# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/heart')
def heart():
    return render_template('heart.html')

@app.route('/diabetes')
def diabetes():
    return render_template('diabetes.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

# ─── Prediction APIs ─────────────────────────────────────────────────────────
@app.route('/predict/heart', methods=['POST'])
def predict_heart():
    try:
        data = request.get_json()
        features = [
            float(data['age']),
            float(data['sex']),
            float(data['cp']),
            float(data['trestbps']),
            float(data['chol']),
            float(data['fbs']),
            float(data['restecg']),
            float(data['thalach']),
            float(data['exang']),
            float(data['oldpeak']),
            float(data['slope']),
            float(data['ca']),
            float(data['thal'])
        ]
        df = pd.DataFrame([features], columns=[
            'age','sex','cp','trestbps','chol','fbs','restecg',
            'thalach','exang','oldpeak','slope','ca','thal'
        ])
        pred = heart_model.predict(df)[0]
        proba = heart_model.predict_proba(df)[0]
        risk_pct = round(float(proba[1]) * 100, 1)

        # Risk level classification
        if risk_pct < 30:
            risk_level = 'Low'
            risk_color = 'green'
        elif risk_pct < 60:
            risk_level = 'Moderate'
            risk_color = 'orange'
        else:
            risk_level = 'High'
            risk_color = 'red'

        # Personalized recommendations
        recommendations = get_heart_recommendations(data, risk_pct)

        return jsonify({
            'success': True,
            'prediction': int(pred),
            'risk_percentage': risk_pct,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'result_text': 'Heart Disease Detected' if pred == 1 else 'No Heart Disease Detected',
            'recommendations': recommendations
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/predict/diabetes', methods=['POST'])
def predict_diabetes():
    try:
        data = request.get_json()
        features = [
            float(data['pregnancies']),
            float(data['glucose']),
            float(data['blood_pressure']),
            float(data['skin_thickness']),
            float(data['insulin']),
            float(data['bmi']),
            float(data['diabetes_pedigree']),
            float(data['age'])
        ]
        df = pd.DataFrame([features], columns=[
            'Pregnancies','Glucose','BloodPressure','SkinThickness',
            'Insulin','BMI','DiabetesPedigreeFunction','Age'
        ])
        pred = diabetes_model.predict(df)[0]
        proba = diabetes_model.predict_proba(df)[0]
        risk_pct = round(float(proba[1]) * 100, 1)

        if risk_pct < 30:
            risk_level = 'Low'
            risk_color = 'green'
        elif risk_pct < 60:
            risk_level = 'Moderate'
            risk_color = 'orange'
        else:
            risk_level = 'High'
            risk_color = 'red'

        recommendations = get_diabetes_recommendations(data, risk_pct)

        return jsonify({
            'success': True,
            'prediction': int(pred),
            'risk_percentage': risk_pct,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'result_text': 'Diabetic' if pred == 1 else 'Non-Diabetic',
            'recommendations': recommendations
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


# ─── Recommendation Engines ───────────────────────────────────────────────────
def get_heart_recommendations(data, risk_pct):
    recs = []
    age = float(data.get('age', 50))
    chol = float(data.get('chol', 200))
    trestbps = float(data.get('trestbps', 120))
    exang = int(data.get('exang', 0))
    fbs = int(data.get('fbs', 0))

    if chol > 200:
        recs.append({'icon': '🥗', 'title': 'Diet Control', 'desc': f'Your cholesterol ({chol} mg/dL) is elevated. Reduce saturated fats and increase fiber-rich foods.'})
    if trestbps > 130:
        recs.append({'icon': '🧂', 'title': 'Blood Pressure', 'desc': f'Resting BP ({trestbps} mmHg) is high. Limit sodium intake and practice stress management.'})
    if exang == 1:
        recs.append({'icon': '🏃', 'title': 'Exercise Caution', 'desc': 'Exercise-induced angina detected. Consult a cardiologist before strenuous activity.'})
    if fbs == 1:
        recs.append({'icon': '🩸', 'title': 'Blood Sugar', 'desc': 'Fasting blood sugar > 120 mg/dL. Monitor glucose levels and consult your physician.'})
    if age > 55:
        recs.append({'icon': '🏥', 'title': 'Regular Checkups', 'desc': 'Age is a risk factor. Schedule regular cardiac screenings every 6–12 months.'})
    if risk_pct >= 60:
        recs.append({'icon': '⚠️', 'title': 'Urgent Consultation', 'desc': 'High risk detected. Please consult a cardiologist at the earliest opportunity.'})
    if not recs:
        recs.append({'icon': '✅', 'title': 'Maintain Lifestyle', 'desc': 'Low risk! Continue regular exercise, balanced diet, and annual health checkups.'})
    return recs


def get_diabetes_recommendations(data, risk_pct):
    recs = []
    glucose = float(data.get('glucose', 100))
    bmi = float(data.get('bmi', 25))
    age = float(data.get('age', 30))
    bp = float(data.get('blood_pressure', 70))
    insulin = float(data.get('insulin', 80))

    if glucose > 140:
        recs.append({'icon': '🍬', 'title': 'Blood Glucose', 'desc': f'Glucose level ({glucose} mg/dL) is high. Reduce sugar and refined carbohydrate intake.'})
    if bmi > 25:
        recs.append({'icon': '⚖️', 'title': 'Weight Management', 'desc': f'BMI ({bmi}) indicates overweight/obesity. A 5–10% weight loss can significantly lower diabetes risk.'})
    if bp > 80:
        recs.append({'icon': '💉', 'title': 'Blood Pressure', 'desc': 'Elevated diastolic pressure increases diabetes complications risk. Monitor regularly.'})
    if insulin == 0:
        recs.append({'icon': '🔬', 'title': 'Insulin Test', 'desc': 'Insulin level not recorded. Consider getting a fasting insulin test for better assessment.'})
    if age > 45:
        recs.append({'icon': '📅', 'title': 'Periodic Screening', 'desc': 'Age > 45 is a risk factor for Type 2 diabetes. Annual HbA1c tests are recommended.'})
    if risk_pct >= 60:
        recs.append({'icon': '⚠️', 'title': 'Medical Consultation', 'desc': 'High diabetes risk. Consult an endocrinologist for proper diagnosis and management plan.'})
    if not recs:
        recs.append({'icon': '✅', 'title': 'Healthy Status', 'desc': 'Low risk! Maintain a healthy diet, stay physically active, and monitor annually.'})
    return recs


# ─── Load CNN X-ray Model ─────────────────────────────────────────────────────
import json, base64
from io import BytesIO
from PIL import Image as PILImage

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

xray_model  = tf.keras.models.load_model('models/xray_cnn_model.keras')
with open('models/xray_model_config.json') as f:
    xray_config = json.load(f)
XRAY_IMG_SIZE = xray_config['img_size']

@app.route('/xray')
def xray():
    return render_template('xray.html')

@app.route('/predict/xray', methods=['POST'])
def predict_xray():
    try:
        data = request.get_json()
        img_data = data['image']  # base64 string

        # Decode base64 → PIL → numpy
        if ',' in img_data:
            img_data = img_data.split(',')[1]
        img_bytes = base64.b64decode(img_data)
        img = PILImage.open(BytesIO(img_bytes)).convert('RGB')
        img = img.resize((XRAY_IMG_SIZE, XRAY_IMG_SIZE))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        pred_prob = float(xray_model.predict(arr, verbose=0)[0][0])
        pred_class = 1 if pred_prob >= xray_config['threshold'] else 0
        class_label = xray_config['classes'][pred_class]

        # Confidence
        confidence = pred_prob if pred_class == 1 else (1 - pred_prob)
        confidence_pct = round(confidence * 100, 1)

        # Risk level
        if pred_class == 0:
            risk_level = 'Normal'
            risk_color = 'green'
        elif confidence_pct < 70:
            risk_level = 'Suspect'
            risk_color = 'orange'
        else:
            risk_level = 'High'
            risk_color = 'red'

        recommendations = get_xray_recommendations(pred_class, confidence_pct)

        return jsonify({
            'success': True,
            'prediction': pred_class,
            'class_label': class_label,
            'confidence': confidence_pct,
            'pneumonia_prob': round(pred_prob * 100, 1),
            'normal_prob': round((1 - pred_prob) * 100, 1),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'result_text': f'Chest X-Ray: {class_label}',
            'recommendations': recommendations
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


def get_xray_recommendations(pred_class, confidence):
    if pred_class == 0:
        return [
            {'icon': '✅', 'title': 'Normal Findings', 'desc': 'No signs of pneumonia detected in the X-ray. Continue with regular health checkups.'},
            {'icon': '🏃', 'title': 'Stay Active', 'desc': 'Maintain lung health with regular aerobic exercise and deep breathing exercises.'},
            {'icon': '🚭', 'title': 'Avoid Smoking', 'desc': 'Smoking significantly increases the risk of respiratory infections and lung disease.'},
            {'icon': '💉', 'title': 'Vaccination', 'desc': 'Keep vaccinations updated including pneumococcal and influenza vaccines.'}
        ]
    else:
        recs = [
            {'icon': '⚠️', 'title': 'Pneumonia Suspected', 'desc': f'CNN detected possible pneumonia (confidence: {confidence}%). Consult a doctor immediately for proper diagnosis.'},
            {'icon': '🏥', 'title': 'See a Doctor', 'desc': 'This AI analysis is not a diagnosis. Please visit a qualified physician or radiologist for evaluation.'},
            {'icon': '💊', 'title': 'Possible Treatment', 'desc': 'Pneumonia is typically treated with antibiotics (bacterial) or antiviral medications (viral). Rest and hydration are important.'},
            {'icon': '🌡️', 'title': 'Monitor Symptoms', 'desc': 'Watch for fever, productive cough, shortness of breath, and chest pain. Seek emergency care if symptoms worsen.'}
        ]
        return recs


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
