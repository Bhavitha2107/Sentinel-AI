# Audio Classification and Distress Prediction System

This project is a local audio classification prototype that allows users to upload a WAV file, extract audio features, and predict the sound class using a trained machine learning model.

## Features
- Upload WAV files
- Extract audio features using librosa
- Predict the class using a trained model
- Show the result in the browser
- Run locally with FastAPI

## Project Structure
- backend/main.py
- frontend/index.html
- audio_features.py
- train_distress_model.py
- models/distress_audio_rf.joblib
- models/distress_labels.json

## Setup
1. Install dependencies:
   pip install fastapi uvicorn librosa numpy scikit-learn joblib pandas python-multipart

2. Start backend:
   python -m uvicorn backend.main:app --reload

3. Start frontend:
   python -m http.server 8001

4. Open:
   http://localhost:8001/frontend/index.html

## Notes
This is a functional prototype for audio classification and can be extended for distress detection.
