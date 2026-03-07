from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
tfidf      = joblib.load('tfidf_vectorizer.pkl')
lr         = joblib.load('disease_lr.pkl')
le_disease = joblib.load('label_encoder_disease.pkl')
drug_table = joblib.load('drug_scores.pkl')

class SymptomInput(BaseModel):
    symptoms: str

RED_FLAGS = ['chest pain','difficulty breathing','unconscious',
             'stroke','seizure','heart attack','paralysis']

@app.get("/")
def home():
    return {"message": "MedMitra API is running!"}

@app.post("/predict")
def predict(data: SymptomInput):
    if any(kw in data.symptoms.lower() for kw in RED_FLAGS):
        return {
            "red_flag": True,
            "message": "Emergency! Please consult doctor immediately."
        }

    features  = tfidf.transform([data.symptoms])
    proba     = lr.predict_proba(features)[0]
    top3_idx  = np.argsort(proba)[-3:][::-1]
    top3_cond = le_disease.inverse_transform(top3_idx)
    top3_conf = proba[top3_idx] * 100

    top_drugs = drug_table[
        drug_table['condition'] == top3_cond[0]
    ].sort_values('composite_score', ascending=False).head(4)

    return {
        "red_flag"   : False,
        "conditions" : [
            {"name": c, "confidence": round(float(f), 1)}
            for c, f in zip(top3_cond, top3_conf)
        ],
        "top_drugs"  : [
            {"name": row['drugName'], "acceptance": int(row['acceptance_pct'])}
            for _, row in top_drugs.iterrows()
        ]
    }