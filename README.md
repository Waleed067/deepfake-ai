# Deepfake AI Detection Dashboard

A FastAPI-based deepfake detection project with a modern web interface.

## Project Overview

This application allows users to analyze images and videos for deepfake content using:
- **Single image mode**: Upload one image and analyze it for authenticity
- **Comparison mode**: Upload two images and determine which is more likely to be fake
- **Video mode**: Upload a video and analyze sampled frames for fake/real content

The UI is built with responsive HTML/CSS and uses Chart.js for visualization.

## Features

- Dark dashboard-style UI
- Image and video preview before analysis
- Smooth loader and error handling
- Split-image analysis for left/right regions
- Face detection fallback using MTCNN or Haar cascades
- Heuristic prediction fallback if the ML model is unavailable

## Installation

```powershell
cd C:\Users\itsab\deepfake-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

```powershell
cd api
venicorn app:app --reload --host 0.0.0.0 --port 8000
```

Then open:

```
http://localhost:8000
```

## Repository Contents

- `api/` - FastAPI backend service
- `templates/` - Frontend dashboard HTML
- `utils/` - Model and image/video processing utilities
- `requirements.txt` - Python dependency list
- `start.py` - Easy local project launcher

## Notes

- The project is optimized for local testing and demonstration.
- The virtual environment is excluded from Git tracking via `.gitignore`.
