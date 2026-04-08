#  MedMitra – AI-Powered Clinical Decision Support

MedMitra is an AI-driven clinical decision support system that analyzes user-reported symptoms and provides:

* Probable medical conditions
* Confidence scores
* Suggested medications
* Emergency detection (red flag alerts)

---

## 🚀 Live Demo

https://med-mitra-frontend-pcs9.vercel.app/

---

##  How It Works

1. User inputs symptoms (text)
2. Symptoms are converted into numerical features using **TF-IDF**
3. A trained **Logistic Regression model** predicts probable diseases
4. Top 3 conditions are returned with confidence scores
5. Drug recommendations are fetched based on predicted condition
6. Emergency keywords trigger immediate alerts

---

##  Tech Stack

* **Backend**: FastAPI
* **ML Model**: Logistic Regression
* **Vectorization**: TF-IDF
* **Libraries**: NumPy, Pandas, Joblib
* **Deployment**: (Add if deployed – e.g., Hugging Face / Render)

---

##  Project Structure

```
MedMitra/
│── app.py
│── tfidf_vectorizer.pkl
│── disease_lr.pkl
│── label_encoder_disease.pkl
│── drug_scores.pkl
│── requirements.txt
```

---

##  Features

* ✅ Symptom-based disease prediction
* ✅ Confidence scoring for predictions
* ✅ Drug recommendation system
* ✅ Emergency red-flag detection
* ✅ FastAPI-based REST API

---

##  Emergency Detection

The system flags critical symptoms such as:

* Chest pain
* Difficulty breathing
* Stroke
* Seizure
* Paralysis

 Immediately advises medical attention

---

##  API Endpoints

### `GET /`

Check API status

```
Response:
{
  "message": "MedMitra API is running!"
}
```

---

### `POST /predict`

#### Request:

```
{
  "symptoms": "fever, headache, nausea"
}
```

#### Response:

```
{
  "red_flag": false,
  "conditions": [
    {"name": "Condition A", "confidence": 82.5},
    {"name": "Condition B", "confidence": 10.2},
    {"name": "Condition C", "confidence": 7.3}
  ],
  "top_drugs": [
    {"name": "Drug1", "acceptance": 90},
    {"name": "Drug2", "acceptance": 85}
  ]
}
```

---



##  My Contribution

* Built and integrated ML-based prediction pipeline
* Implemented FastAPI backend for real-time inference
* Designed emergency red-flag detection logic
* Integrated drug recommendation system

---

##  Disclaimer

This project is for educational purposes only.
It is NOT a substitute for professional medical advice.

---

##  Future Improvements

* Add deep learning models
* Improve dataset quality
* Add user interface (frontend)
* Integrate real-time medical APIs

---

## 📌 Author

**Ujjwal**
GitHub: https://github.com/lucifernarayan

---
