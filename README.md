# Sentinel AI
## AI-Enabled Personal Security and Threat Detection System for Women

Sentinel AI is an AI-enabled personal security and threat detection prototype designed to support women's safety through intelligent audio classification, motion analysis, and a unified monitoring dashboard.

## Key Features

- **Audio Classification:** Uses machine learning to analyze uploaded audio samples and classify distress-related sounds.
- **Motion Analysis:** Analyzes motion data using trained machine learning models and dataset-based replay simulation.
- **Emotion Analysis:** Includes an emotion classification component.
- **Monitoring Dashboard:** Provides a unified interface to view predictions, graphs, and monitoring events.
- **Desktop Application:** Packaged as a Windows desktop application using Electron.js.

## Technology Stack

- Python
- Machine Learning and Scikit-learn
- FastAPI
- HTML, CSS and JavaScript
- Electron.js
- Librosa
- NumPy and Pandas

## Project Structure

| Folder/File | Description |
|---|---|
| `backend/` | Audio backend services |
| `frontend/` | Main dashboard |
| `desktop-app/` | Electron desktop application |
| `motion_frontend/` | Motion monitoring interface |
| `models/` | Trained machine learning models |
| `Documentation/` | Final PPT and project report |
| `motion_api.py` | Motion analysis API |
| `history_api.py` | History API |
| `requirements.txt` | Python dependencies |

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Bhavitha2107/Sentinel-AI.git
cd Sentinel-AI
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Electron dependencies

```bash
cd desktop-app
npm install
```

### 4. Run the application

Refer to the backend and Electron configuration files for the application startup process.

## Documentation

The `Documentation/` folder contains:

- Sentinel AI Final Project Presentation
- Sentinel AI Final Project Report

## Important Note

Motion monitoring currently includes dataset-based replay simulation. It is not a validated live physical sensor monitoring system.

## Repository

GitHub: https://github.com/Bhavitha2107/Sentinel-AI

**Project:** Sentinel AI  
**Domain:** Artificial Intelligence, Machine Learning and Personal Security
