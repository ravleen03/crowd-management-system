# Crowd Analytics & Disaster Prediction System

A comprehensive system for real-time crowd monitoring, predictive analytics, and disaster risk assessment.

## Features
- **Real-time Crowd Counting**: Uses YOLOv8 for people detection and heatmap generation.
- **Predictive Analytics**: Forecasts future crowd density using LSTM/ARIMA logic.
- **Disaster Monitoring**: Integrates earthquake, fire, and weather data for risk assessment.
- **Alert System**: Multi-channel notifications (SMS/Email/Push) for critical events.
- **Climate Monitoring**: Tracks weather conditions affecting crowd safety.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configuration**:
   - Copy `.env.example` to `.env`.
   - Update `.env` with your settings (optional for local dev).
   ```bash
   cp .env.example .env
   ```

3. **Run the Server**:
   - **One-click (Windows)**: Double-click `run.bat`.
   - **Manual**: Run `python server.py`.
   - The server will start on `http://localhost:5000`.
   - The dashboard will open automatically.

## Requirements
- Python 3.8+
- Webcam (for crowd detection features)

## Notes
- The YOLO model (`yolov8n.pt`) will be downloaded automatically on the first run.
