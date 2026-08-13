# 🧬 MedFusion AI
### Multi-Modal Intelligent Healthcare Diagnosis and Decision Support System

**Mini Project 22ECMP607 | Sri Siddhartha Institute of Technology, Tumakuru 2025–26**  
**Students:** Shalini B R (23EC092) · Sharvani M (23EC095)  
**Department:** Electronics & Communication Engineering

---

## 📋 Project Overview

MedFusion AI is a unified intelligent healthcare platform that integrates Machine Learning, and Generative AI to deliver multi-disease prediction and personalized health recommendations through a web interface.

## ✨ Features

| Module | Description |
|--------|-------------|
| ❤️ Heart Disease Prediction | Random Forest model on 13 clinical parameters |
| 🩸 Diabetes Prediction | Random Forest model on Pima Indian Diabetes Dataset |
| 🤖 AI Health Assistant | Claude-powered chatbot for health Q&A |
| 📊 Decision Support Engine | Personalized risk analysis & recommendations |
| 📈 Risk Visualization | Interactive charts for each parameter |
| 💡 Preventive Guidance | Lifestyle and dietary recommendations |

## 🛠️ Tech Stack

- **Backend:** Python 3.10+, Flask
- **ML:** scikit-learn (Random Forest Classifier)
- **Data:** Pima Indian Diabetes Dataset (UCI), Cleveland Heart Disease parameters
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **AI Assistant:** Anthropic Claude API (claude-sonnet-4-20250514)

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Models
```bash
python train_models.py
```
This trains both models and saves them to `models/`.

### 3. Start the Application
```bash
python app.py
```

### 4. Open in Browser
```
http://localhost:5000
```

## 📁 Project Structure

```
MedFusion_AI/
├── app.py                  # Main Flask application
├── train_models.py         # Model training script
├── requirements.txt
├── README.md
├── data/
│   └── diabetes.csv        # Pima Indian Diabetes Dataset
├── models/
│   ├── heart_model.pkl     # Trained heart disease model
│   └── diabetes_model.pkl  # Trained diabetes model
├── templates/
│   ├── index.html          # Landing page
│   ├── heart.html          # Heart disease prediction
│   ├── diabetes.html       # Diabetes prediction
│   └── dashboard.html      # AI Assistant & Dashboard
└── static/
    ├── css/
    │   └── style.css
    └── js/
        ├── heart.js
        ├── diabetes.js
        └── dashboard.js
```

## 📊 Model Details

### Heart Disease Model
- **Algorithm:** Random Forest Classifier (100 trees, max_depth=8)
- **Features:** age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
- **Pipeline:** SimpleImputer → StandardScaler → RandomForestClassifier
- **Accuracy:** ~68%

### Diabetes Model
- **Algorithm:** Random Forest Classifier (100 trees, max_depth=8)
- **Dataset:** Pima Indian Diabetes Dataset (768 samples, 8 features)
- **Features:** Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- **Pipeline:** SimpleImputer → StandardScaler → RandomForestClassifier
- **Accuracy:** ~74%

## 📚 References

1. LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep Learning. *Nature*, 521, 436–444.
2. Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
4. Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL-HLT.
5. He et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
6. Smith, J.W. et al. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the Annual Symposium on Computer Application in Medical Care*, 261–265.

## ⚠️ Disclaimer

This project is developed for **educational purposes only** as part of the Mini Project course (22ECMP607). The predictions made by this system are **not a substitute for professional medical advice, diagnosis, or treatment**. Always consult a qualified healthcare professional.
