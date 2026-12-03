
from pathlib import Path
import json
import os
import shutil
import tempfile

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from joblib import load

from audio_features import extract_audio_features


PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "distress_audio_rf.joblib"
LABELS_PATH = PROJECT_DIR / "models" / "distress_labels.json"

EMOTION_MODEL_PATH = (
    PROJECT_DIR / "models" / "ravdess_svm_experimental.joblib"
)

app = FastAPI(
    title="Personal Safety Audio API",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not LABELS_PATH.exists():
    raise FileNotFoundError(f"Labels not found: {LABELS_PATH}")

model = load(MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as labels_file:
    label_map = json.load(labels_file)

# Load the experimental emotion model separately.
emotion_model = None
if EMOTION_MODEL_PATH.exists():
    emotion_model = load(EMOTION_MODEL_PATH)


def get_uploaded_features(file: UploadFile):
    """Save a WAV upload temporarily and extract its features."""
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No file was selected",
        )

    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a WAV audio file",
        )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav",
        ) as temporary_file:
            temporary_path = temporary_file.name
            shutil.copyfileobj(file.file, temporary_file)

        features = extract_audio_features(temporary_path)
        features = np.asarray(features, dtype=np.float32)

        if features.shape != (154,):
            raise HTTPException(
                status_code=400,
                detail="Audio features have an unexpected shape",
            )

        return features.reshape(1, -1)

    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


@app.get("/")
def root():
    return {
        "message": "Personal Safety Audio API",
        "audio_endpoint": "/predict",
        "emotion_endpoint": "/predict-emotion",
        "emotion_model_available": emotion_model is not None,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "audio_model_loaded": model is not None,
        "emotion_model_loaded": emotion_model is not None,
    }


@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    """Existing three-class audio classifier."""
    features = get_uploaded_features(file)

    try:
        prediction = model.predict(features)[0]
        prediction_value = str(prediction).strip()

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            confidence = float(np.max(probabilities))
        else:
            confidence = None

        class_id = (
            int(prediction)
            if str(prediction).isdigit()
            else -1
        )

        label = label_map.get(str(class_id), prediction_value)

        severity_by_label = {
            "crying_baby": "warning",
            "laughing": "safe",
            "other_sound": "unknown",
        }

        response = {
            "filename": file.filename,
            "label": label,
            "class_id": class_id,
            "severity": severity_by_label.get(label, "unknown"),
            "model": "distress_audio_rf",
        }

        if confidence is not None:
            response["confidence"] = round(confidence, 4)

        return response

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )


@app.post("/predict-emotion")
async def predict_emotion(file: UploadFile = File(...)):
    """Experimental RAVDESS emotion classifier."""
    if emotion_model is None:
        raise HTTPException(
            status_code=503,
            detail="Experimental emotion model is not available",
        )

    features = get_uploaded_features(file)

    try:
        prediction = str(emotion_model.predict(features)[0])

        response = {
            "filename": file.filename,
            "predicted_emotion": prediction,
            "model": "ravdess_svm_experimental",
            "experimental": True,
            "notice": (
                "Recognizes acted emotional speech. "
                "It is not a validated distress or emergency detector."
            ),
        }

        if hasattr(emotion_model, "predict_proba"):
            probabilities = emotion_model.predict_proba(features)[0]
            response["scores"] = {
                str(label): round(float(score), 4)
                for label, score in zip(
                    emotion_model.classes_,
                    probabilities,
                )
            }

        return response

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Emotion prediction failed: {str(error)}",
        )
