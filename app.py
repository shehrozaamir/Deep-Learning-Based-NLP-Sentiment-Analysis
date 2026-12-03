import os
import pickle
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "Artifacts"
STATIC_DIR = BASE_DIR / "static"

MODEL_PATH = ARTIFACTS_DIR / "LSTM_Model.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.pkl"
MAXLEN = 100

app = FastAPI(title="IMDB Sentiment Analysis API", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

model = load_model(MODEL_PATH)
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)


class ReviewRequest(BaseModel):
    review: str = Field(..., min_length=1, description="Movie review text to classify")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check():
    return {"status": "ok", "model": MODEL_PATH.name}


@app.post("/predict")
def predict_sentiment(payload: ReviewRequest):
    text = payload.review.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAXLEN, padding="post", truncating="post")
    probs = model.predict(padded, verbose=0)[0]

    neg_prob = float(probs[0])
    pos_prob = float(probs[1])
    sentiment = "positive" if pos_prob >= neg_prob else "negative"
    confidence = max(neg_prob, pos_prob)

    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "probabilities": {
            "negative": round(neg_prob, 4),
            "positive": round(pos_prob, 4),
        },
    }
