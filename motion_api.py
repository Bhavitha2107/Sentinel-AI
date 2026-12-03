from pathlib import Path
from io import StringIO
import json
import time
import threading

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "motion_fall_model.joblib"
FEATURES_PATH = BASE_DIR / "models" / "motion_feature_names.json"
SENSOR_IDS = ["340506", "340527", "340535", "340537", "340539", "340540"]
CHANNELS = ["Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z", "Roll", "Pitch", "Yaw", "Mag_X", "Mag_Y", "Mag_Z"]
STATS = ("mean", "std", "min", "max", "rms", "range")

app = FastAPI(
    title="Motion Detection API",
    description="Experimental fall-versus-daily-activity classification using six real sensor recordings from one dataset trial.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5501", "http://localhost:5501",
        "http://127.0.0.1:5502", "http://localhost:5502",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Real-data motion model not found: {MODEL_PATH}. Run train_motion_model.py first.")
if not FEATURES_PATH.exists():
    raise FileNotFoundError(f"Motion feature list not found: {FEATURES_PATH}. Run train_motion_model.py first.")
model = joblib.load(MODEL_PATH)
feature_names = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
if isinstance(feature_names, dict):
    feature_names = feature_names.get("feature_names", feature_names.get("features", []))
if not isinstance(feature_names, list) or not feature_names:
    raise RuntimeError("motion_feature_names.json must contain a non-empty list of feature names.")

def parse_sensor_file(raw: bytes, filename: str):
    try:
        text = raw.decode("utf-8-sig", errors="replace")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode {filename}: {exc}")
    lines = text.splitlines()
    header_index = next((i for i, line in enumerate(lines) if "Counter" in line and "Acc_X" in line and "Gyr_X" in line), None)
    if header_index is None:
        raise HTTPException(status_code=400, detail=f"{filename} does not look like a supported sensor text file (header with Counter, Acc_X and Gyr_X not found).")
    try:
        frame = pd.read_csv(StringIO("\n".join(lines[header_index:])), sep=r"\s+", engine="python")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse {filename}: {exc}")
    for col in frame.columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(how="all")
    if len(frame) < 2:
        raise HTTPException(status_code=400, detail=f"{filename} has fewer than two usable sensor rows.")
    required = CHANNELS[:9]
    missing = [col for col in required if col not in frame.columns or not frame[col].notna().any()]
    if missing:
        raise HTTPException(status_code=400, detail=f"{filename} is missing required channels: {', '.join(missing)}")
    return frame

def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {stat: float("nan") for stat in STATS}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "range": float(np.max(values) - np.min(values)),
    }


def extract_trial_features(sensor_frames):
    features = {}
    total_rows = 0
    for sensor_id in sorted(SENSOR_IDS):
        frame = sensor_frames[sensor_id]
        total_rows += len(frame)
        channels = [col for col in CHANNELS if col in frame.columns and frame[col].notna().any()]
        values = frame.copy()
        values["Acc_Magnitude"] = np.sqrt(values["Acc_X"] ** 2 + values["Acc_Y"] ** 2 + values["Acc_Z"] ** 2)
        values["Gyr_Magnitude"] = np.sqrt(values["Gyr_X"] ** 2 + values["Gyr_Y"] ** 2 + values["Gyr_Z"] ** 2)
        channels += ["Acc_Magnitude", "Gyr_Magnitude"]
        for channel in channels:
            stats = summarize(values[channel].to_numpy())
            for stat in STATS:
                features[f"{sensor_id}_{channel}_{stat}"] = stats[stat]
    features["total_sensor_rows"] = float(total_rows)
    # Align to the exact order used to train the model. Missing optional channels are imputed by the saved pipeline.
    return pd.DataFrame([[features.get(name, np.nan) for name in feature_names]], columns=feature_names)


@app.get("/")
def home():
    return {"message": "Motion Detection API is running", "docs": "/docs"}

@app.get("/motion-info")
def motion_info():
    return {
        "model_loaded": True,
        "model_name": "motion_fall_model",
        "classes": [str(label) for label in getattr(model, "classes_", [] )],
        "features_per_sample": len(feature_names),
        "sensor_ids_required": SENSOR_IDS,
        "data_type": "UCI Simulated Falls and Daily Living Activities dataset; six sensor files per trial",
        "input_format": "multipart/form-data with six .txt files named by sensor ID (340506, 340527, 340535, 340537, 340539, 340540)",
        "warning": "Experimental dataset result only; not a validated real-world emergency detector.",
    }


@app.post("/motion-predict-real")
async def motion_predict_real(
    head: UploadFile = File(...),
    chest: UploadFile = File(...),
    waist: UploadFile = File(...),
    right_wrist: UploadFile = File(...),
    right_thigh: UploadFile = File(...),
    right_ankle: UploadFile = File(...),
):
    uploads = {
        "340506": head,
        "340527": chest,
        "340535": waist,
        "340537": right_wrist,
        "340539": right_thigh,
        "340540": right_ankle,
    }
    frames = {}
    for sensor_id, upload in uploads.items():
        raw = await upload.read()
        if not raw:
            raise HTTPException(status_code=400, detail=f"The uploaded file for sensor {sensor_id} is empty.")
        frames[sensor_id] = parse_sensor_file(raw, upload.filename or f"{sensor_id}.txt")
    X = extract_trial_features(frames)
    try:
        prediction = str(model.predict(X)[0])
        probabilities = model.predict_proba(X)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}")
    confidence = {str(label): round(float(prob), 4) for label, prob in zip(model.classes_, probabilities)}
    return {
        "prediction": prediction,
        "probabilities": confidence,
        "model": "motion_fall_model",
        "input_type": "six real sensor files from one dataset trial",
        "sensor_rows": {sensor_id: int(len(frame)) for sensor_id, frame in frames.items()},
        "warning": "Experimental classification from a public dataset. It is not validated for live wearable/phone use and must not be relied on for emergencies.",
    }

@app.post("/motion-predict")
def legacy_motion_predict():
    raise HTTPException(
        status_code=400,
        detail="The old synthetic six-axis input is no longer used by the real-data model. Upload all six sensor files to /motion-predict-real instead.",
    )



# ================= SIMULATED MOTION MONITORING =================
# Dataset replay only. This is NOT physical sensor monitoring.

SIMULATION_TRIAL_PATH = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\Tests\101\Testler Export\917-YataktanDusme\Test_1"
)

simulation_state = {
    "running": False,
    "frames": {},
    "cursor": 0,
    "total_rows": 0,
    "step_size": 25,
    "window_size": 250,
    "events": [],
}

simulation_lock = threading.Lock()


@app.post("/simulation-start")
def simulation_start():
    with simulation_lock:
        if not SIMULATION_TRIAL_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Simulation dataset folder not found."
            )

        frames = {}

        for sensor_id in SENSOR_IDS:
            file_path = SIMULATION_TRIAL_PATH / f"{sensor_id}.txt"

            if not file_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Missing sensor file: {sensor_id}.txt"
                )

            frames[sensor_id] = parse_sensor_file(
                file_path.read_bytes(),
                file_path.name
            )

        total_rows = min(len(frame) for frame in frames.values())

        if total_rows < 25:
            raise HTTPException(
                status_code=400,
                detail="The simulation trial contains insufficient data."
            )

        simulation_state["frames"] = frames
        simulation_state["cursor"] = 0
        simulation_state["total_rows"] = total_rows
        simulation_state["running"] = True
        simulation_state["events"] = []

        return {
            "status": "started",
            "mode": "DATASET REPLAY SIMULATION",
            "total_rows": total_rows,
            "sample_rate_hz": 25,
            "sensor_count": len(frames),
            "warning": "Simulated dataset replay. No physical sensors are connected."
        }


@app.get("/simulation-step")
def simulation_step():
    with simulation_lock:
        if not simulation_state["running"]:
            return {"running": False, "message": "Simulation is not running."}

        frames = simulation_state["frames"]
        cursor = simulation_state["cursor"]
        total_rows = simulation_state["total_rows"]
        step_size = simulation_state["step_size"]
        window_size = simulation_state["window_size"]

        end_index = min(cursor + step_size, total_rows)
        simulation_state["cursor"] = end_index

        # Graph samples from the head sensor
        head = frames["340506"].iloc[cursor:end_index]

        graph_data = []
        for _, row in head.iterrows():
            values = [
                row["Counter"],
                row["Acc_X"],
                row["Acc_Y"],
                row["Acc_Z"],
            ]

            # Skip incomplete samples so NaN/inf values cannot break JSON responses.
            if not np.isfinite(np.asarray(values, dtype=float)).all():
                continue

            graph_data.append({
                "counter": int(row["Counter"]),
                "acc_x": float(row["Acc_X"]),
                "acc_y": float(row["Acc_Y"]),
                "acc_z": float(row["Acc_Z"]),
            })

        # Run inference on the accumulated rolling window
        window_start = max(0, end_index - window_size)
        window_frames = {
            sensor_id: frame.iloc[window_start:end_index].copy()
            for sensor_id, frame in frames.items()
        }

        prediction = "insufficient_data"
        probabilities = {}

        if end_index - window_start >= 25:
            X = extract_trial_features(window_frames)
            prediction = str(model.predict(X)[0])

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[0]
                probabilities = {
                    str(label): round(float(prob), 4)
                    for label, prob in zip(model.classes_, probs)
                }

        event = None

        if prediction == "fall":
            event = {
                "row": end_index,
                "type": "FALL MODEL FLAG",
                "message": "The experimental model classified this replay window as fall."
            }
            simulation_state["events"].append(event)

        finished = end_index >= total_rows

        if finished:
            simulation_state["running"] = False

        return {
            "running": not finished,
            "finished": finished,
            "cursor": end_index,
            "total_rows": total_rows,
            "progress_percent": round((end_index / total_rows) * 100, 2),
            "prediction": prediction,
            "probabilities": probabilities,
            "graph_data": graph_data,
            "event": event,
            "events": simulation_state["events"][-10:],
            "mode": "SIMULATION",
            "warning": "Dataset replay only. This is not real-world sensor monitoring."
        }


@app.post("/simulation-stop")
def simulation_stop():
    with simulation_lock:
        simulation_state["running"] = False

        return {
            "status": "stopped",
            "mode": "SIMULATION",
            "message": "Dataset replay stopped."
        }


@app.get("/simulation-status")
def simulation_status():
    with simulation_lock:
        return {
            "running": simulation_state["running"],
            "cursor": simulation_state["cursor"],
            "total_rows": simulation_state["total_rows"],
            "mode": "DATASET REPLAY SIMULATION"
        }

# ================================================================
