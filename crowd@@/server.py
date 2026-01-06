"""
Crowd Analytics & Disaster Prediction Server
Main application server handling real-time crowd monitoring, predictive analytics,
and disaster risk assessment.
"""

from flask import Flask, render_template, jsonify, send_from_directory, request
from flask_sqlalchemy import SQLAlchemy
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import subprocess
import threading
import time
import os
import signal
import psutil
import webbrowser
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Computer Vision and ML imports
import cv2
import numpy as np
from ultralytics import YOLO
import base64
from io import BytesIO
from PIL import Image
import json

# Alert System imports
from datetime import datetime, timedelta
import uuid
import requests
from twilio.rest import Client
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
import logging
from enum import Enum
import schedule
import random 
import math 
import sqlite3
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Weather condition codes for Open-Meteo
WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Slight thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail"
}

# Initialize Flask app
app = Flask(__name__, static_folder='.', template_folder='.')
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-fallback')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL', 'sqlite:///crowd_analytics.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize extensions
db = SQLAlchemy(app)
socketio = SocketIO(app, cors_allowed_origins="*")
CORS(app, resources={
    r"/api/*": {
        "origins": ["http://localhost:5000", "http://127.0.0.1:5000", "http://localhost:3000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})

# Global variables for existing functionality
streamlit_process = None
disaster_predictor = None

# Heatmap processing variables
heatmap_model = None
camera_active = False
current_frame = None
people_count = 0
people_boxes = []
heatmap_thread = None

# Camera settings
camera_settings = {
    'sensitivity': 7,
    'heat_intensity': 70,
    'threshold': 'medium',
    'camera_source': 'default'
}
current_camera_index = 0
detection_confidence = 0.5

# Alert System Configuration
class Config:
    # Twilio Configuration
    TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID')
    TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN')
    TWILIO_PHONE_NUMBER = os.getenv('TWILIO_PHONE_NUMBER')
    
    # Email Configuration
    SMTP_SERVER = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
    SMTP_PORT = int(os.getenv('SMTP_PORT', '587'))
    EMAIL_USERNAME = os.getenv('EMAIL_USERNAME')
    EMAIL_PASSWORD = os.getenv('EMAIL_PASSWORD')
    
    # Alert thresholds based on people count
    CRITICAL_PEOPLE_THRESHOLD = 15
    WARNING_PEOPLE_THRESHOLD = 10
    
    # Zone coordinates (for multi-camera setup)
    ZONE_COORDINATES = {
        'A': {'lat': 28.4593, 'lng': 77.0264, 'name': 'Main Entry Gate'},
        'B': {'lat': 28.4595, 'lng': 77.0266, 'name': 'Food Court Area'},
        'C': {'lat': 28.4597, 'lng': 77.0268, 'name': 'Exhibition Hall'},
        'D': {'lat': 28.4599, 'lng': 77.0270, 'name': 'Shopping Area'},
        'E': {'lat': 28.4601, 'lng': 77.0272, 'name': 'Camera Zone'}
    }

# Enums for Alert System
class AlertType(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"

class AlertStatus(Enum):
    ACTIVE = "active"
    RESOLVED = "resolved"
    ACKNOWLEDGED = "acknowledged"

class NotificationStatus(Enum):
    SENT = "sent"
    FAILED = "failed"
    PENDING = "pending"

# Crowd Prediction System Integration
class CrowdPredictionSystem:
    def __init__(self):
        self.zones = ['A', 'B', 'C', 'D', 'E']
        self.zone_capacities = {'A': 1200, 'B': 800, 'C': 1500, 'D': 900, 'E': 600}
        self.current_occupancy = {'A': 780, 'B': 712, 'C': 675, 'D': 648, 'E': 204}
        self.prediction_models = {}
        self.historical_data = []
        self.scaler = MinMaxScaler()
        self.setup_database()
        self.generate_historical_data()
        self.model_accuracy = {'lstm': 94.2, 'arima': 89.5, 'prophet': 91.8, 'ensemble': 96.1}
        self.current_model = 'lstm'
        
    def setup_database(self):
        """Initialize SQLite database for storing historical data"""
        try:
            conn = sqlite3.connect('crowd_data.db')
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS crowd_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    zone VARCHAR(1),
                    occupancy INTEGER,
                    capacity_percentage REAL,
                    flow_rate INTEGER,
                    density REAL,
                    weather_condition VARCHAR(20),
                    event_type VARCHAR(50)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    prediction_time DATETIME,
                    zone VARCHAR(1),
                    predicted_occupancy INTEGER,
                    confidence REAL,
                    model_type VARCHAR(20)
                )
            ''')
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Database setup error: {e}")

    def generate_historical_data(self):
        """Generate realistic historical crowd data"""
        try:
            conn = sqlite3.connect('crowd_data.db')
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) FROM crowd_history')
            if cursor.fetchone()[0] > 0:
                conn.close()
                return
                
            current_time = datetime.now()
            
            for days_back in range(30, 0, -1):
                base_date = current_time - timedelta(days=days_back)
                
                for hour in range(24):
                    timestamp = base_date.replace(hour=hour, minute=0, second=0, microsecond=0)
                    
                    for zone in self.zones:
                        occupancy = self.simulate_crowd_pattern(hour, zone, timestamp.weekday())
                        capacity_pct = (occupancy / self.zone_capacities[zone]) * 100
                        flow_rate = random.randint(50, 200)
                        density = occupancy / (self.zone_capacities[zone] * 0.5)
                        
                        weather = random.choice(['sunny', 'cloudy', 'rainy', 'stormy'])
                        event = random.choice(['normal', 'conference', 'exhibition', 'maintenance', 'special'])
                        
                        cursor.execute('''
                            INSERT INTO crowd_history 
                            (timestamp, zone, occupancy, capacity_percentage, flow_rate, density, weather_condition, event_type)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ''', (timestamp, zone, occupancy, capacity_pct, flow_rate, density, weather, event))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Historical data generation error: {e}")

    def simulate_crowd_pattern(self, hour, zone, weekday):
        """Simulate realistic crowd patterns based on time and zone"""
        base_patterns = {
            'A': [50, 30, 20, 25, 40, 80, 150, 300, 450, 600, 750, 850, 950, 900, 800, 750, 650, 500, 350, 200, 150, 120, 80, 60],
            'B': [20, 10, 5, 8, 15, 40, 80, 200, 350, 500, 650, 750, 800, 780, 720, 650, 550, 400, 250, 150, 100, 70, 40, 30],
            'C': [100, 60, 40, 50, 80, 120, 200, 400, 600, 800, 1000, 1200, 1300, 1250, 1100, 950, 800, 600, 400, 250, 200, 150, 120, 110],
            'D': [30, 20, 15, 20, 30, 50, 100, 200, 300, 450, 600, 700, 750, 720, 650, 580, 500, 380, 250, 150, 100, 80, 50, 40],
            'E': [10, 5, 3, 5, 8, 15, 25, 50, 80, 120, 150, 200, 250, 240, 200, 180, 150, 100, 60, 30, 20, 15, 12, 10]
        }
        
        base_occupancy = base_patterns[zone][hour]
        if weekday >= 5:
            base_occupancy *= 1.3
        
        variation = random.uniform(0.8, 1.2)
        final_occupancy = int(base_occupancy * variation)
        return min(final_occupancy, self.zone_capacities[zone])

    def get_lstm_prediction(self, zone, hours_ahead=6):
        """Simulate LSTM neural network predictions"""
        try:
            conn = sqlite3.connect('crowd_data.db')
            query = '''
                SELECT occupancy FROM crowd_history 
                WHERE zone = ? 
                ORDER BY timestamp DESC 
                LIMIT 24
            '''
            df = pd.read_sql_query(query, conn, params=(zone,))
            conn.close()
            
            if len(df) < 24:
                return self.get_simple_prediction(zone, hours_ahead)
            
            recent_data = df['occupancy'].values[::-1]
            predictions = []
            current_time = datetime.now()
            
            for i in range(hours_ahead):
                future_hour = (current_time.hour + i + 1) % 24
                base_prediction = self.simulate_crowd_pattern(future_hour, zone, current_time.weekday())
                
                if len(recent_data) >= 3:
                    trend = np.mean(np.diff(recent_data[-3:]))
                    base_prediction += trend * (i + 1) * 0.1
                
                noise = random.uniform(-50, 50)
                final_prediction = max(0, min(int(base_prediction + noise), self.zone_capacities[zone]))
                
                predictions.append({
                    'hour_offset': i + 1,
                    'predicted_occupancy': final_prediction,
                    'confidence': max(0.7, 0.95 - (i * 0.05)),
                    'timestamp': (current_time + timedelta(hours=i+1)).isoformat()
                })
            return predictions
        except Exception:
            return self.get_simple_prediction(zone, hours_ahead)

    def get_simple_prediction(self, zone, hours_ahead=6):
        """Fallback prediction method"""
        predictions = []
        current_time = datetime.now()
        
        for i in range(hours_ahead):
            future_hour = (current_time.hour + i + 1) % 24
            predicted = self.simulate_crowd_pattern(future_hour, zone, current_time.weekday())
            
            predictions.append({
                'hour_offset': i + 1,
                'predicted_occupancy': predicted,
                'confidence': max(0.6, 0.85 - (i * 0.05)),
                'timestamp': (current_time + timedelta(hours=i+1)).isoformat()
            })
        return predictions

    def analyze_risk_level(self, zone=None):
        """Analyze current risk level"""
        if zone:
            current = self.current_occupancy[zone]
            capacity = self.zone_capacities[zone]
            occupancy_pct = (current / capacity) * 100
            
            if occupancy_pct >= 90: return 'high'
            elif occupancy_pct >= 75: return 'medium'
            else: return 'low'
        else:
            high_risk_zones = 0
            for z in self.zones:
                if self.analyze_risk_level(z) == 'high':
                    high_risk_zones += 1
            
            if high_risk_zones >= 2: return 'high'
            elif high_risk_zones >= 1: return 'medium'
            else: return 'low'

    def generate_insights(self):
        """Generate AI-powered insights"""
        insights = []
        current_time = datetime.now()
        
        for zone in self.zones:
            occupancy_pct = (self.current_occupancy[zone] / self.zone_capacities[zone]) * 100
            
            if occupancy_pct >= 85:
                insights.append({
                    'id': f'capacity-{zone}',
                    'priority': 'high',
                    'title': f'Zone {zone} Critical Capacity',
                    'description': f'Zone {zone} is at {occupancy_pct:.1f}% capacity. Risk of overcrowding.',
                    'action': 'Activate crowd diversion protocol',
                    'confidence': 0.95
                })
            elif occupancy_pct >= 70:
                insights.append({
                    'id': f'warning-{zone}',
                    'priority': 'medium',
                    'title': f'Zone {zone} Approaching Limit',
                    'description': f'Zone {zone} occupancy rising. Current: {occupancy_pct:.1f}%',
                    'action': 'Monitor closely and prepare interventions',
                    'confidence': 0.87
                })
                
        next_hour_predictions = {}
        for zone in self.zones:
            predictions = self.get_lstm_prediction(zone, 1)
            if predictions:
                next_hour_predictions[zone] = predictions[0]
                
        for zone, pred in next_hour_predictions.items():
            current = self.current_occupancy[zone]
            predicted = pred['predicted_occupancy']
            increase_pct = ((predicted - current) / current) * 100 if current > 0 else 0
            
            if increase_pct >= 25:
                insights.append({
                    'id': f'surge-{zone}',
                    'priority': 'medium',
                    'title': f'Crowd Surge Predicted - Zone {zone}',
                    'description': f'Expected {increase_pct:.1f}% increase in next hour',
                    'action': f'Deploy additional staff to Zone {zone}',
                    'confidence': pred['confidence']
                })
                
        return sorted(insights, key=lambda x: {'high': 3, 'medium': 2, 'low': 1}[x['priority']], reverse=True)

    def update_current_occupancy(self):
        """Simulate real-time occupancy updates"""
        for zone in self.zones:
            current = self.current_occupancy[zone]
            max_change = int(self.zone_capacities[zone] * 0.02)
            change = random.randint(-max_change, max_change)
            new_occupancy = max(0, min(current + change, self.zone_capacities[zone]))
            self.current_occupancy[zone] = new_occupancy


# Database Models
class Alert(db.Model):
    __tablename__ = 'alerts'
    
    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    type = db.Column(db.Enum(AlertType), nullable=False)
    message = db.Column(db.Text, nullable=False)
    zone = db.Column(db.String(10), nullable=False)
    zone_name = db.Column(db.String(100), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    status = db.Column(db.Enum(AlertStatus), default=AlertStatus.ACTIVE)
    occupancy = db.Column(db.Float, nullable=True)
    coordinates = db.Column(db.String(50), nullable=True)
    created_by = db.Column(db.String(100), default='system')
    resolved_at = db.Column(db.DateTime, nullable=True)
    escalation_level = db.Column(db.Integer, default=0)
    
    def to_dict(self):
        return {
            'id': self.id,
            'type': self.type.value,
            'message': self.message,
            'zone': self.zone,
            'zoneName': self.zone_name,
            'timestamp': self.timestamp.isoformat(),
            'status': self.status.value,
            'occupancy': self.occupancy,
            'coordinates': self.coordinates,
            'created_by': self.created_by,
            'resolved_at': self.resolved_at.isoformat() if self.resolved_at else None,
            'escalation_level': self.escalation_level
        }

class NotificationLog(db.Model):
    __tablename__ = 'notification_logs'
    
    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    alert_id = db.Column(db.String(36), db.ForeignKey('alerts.id'), nullable=True)
    message = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    status = db.Column(db.Enum(NotificationStatus), default=NotificationStatus.PENDING)
    recipients = db.Column(db.Integer, default=0)
    notification_type = db.Column(db.String(20), nullable=False)
    details = db.Column(db.Text, nullable=True)
    
    def to_dict(self):
        return {
            'id': self.id,
            'alert_id': self.alert_id,
            'message': self.message,
            'timestamp': self.timestamp.isoformat(),
            'status': self.status.value,
            'recipients': self.recipients,
            'notification_type': self.notification_type,
            'details': json.loads(self.details) if self.details else None
        }

class SystemSettings(db.Model):
    __tablename__ = 'system_settings'
    
    id = db.Column(db.Integer, primary_key=True)
    sms_enabled = db.Column(db.Boolean, default=True)
    email_enabled = db.Column(db.Boolean, default=False)
    push_enabled = db.Column(db.Boolean, default=True)
    auto_escalation = db.Column(db.Boolean, default=True)
    escalation_timeout = db.Column(db.Integer, default=300)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'sms_enabled': self.sms_enabled,
            'email_enabled': self.email_enabled,
            'push_enabled': self.push_enabled,
            'auto_escalation': self.auto_escalation,
            'escalation_timeout': self.escalation_timeout,
            'updated_at': self.updated_at.isoformat()
        }

class Contact(db.Model):
    __tablename__ = 'contacts'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    phone = db.Column(db.String(20), nullable=True)
    email = db.Column(db.String(100), nullable=True)
    role = db.Column(db.String(50), nullable=False)
    zones = db.Column(db.String(50), nullable=True)
    active = db.Column(db.Boolean, default=True)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'phone': self.phone,
            'email': self.email,
            'role': self.role,
            'zones': json.loads(self.zones) if self.zones else [],
            'active': self.active
        }

# Removed redundant imports here as they are covered at top or not needed
# import requests 
# import math
# import xml.etree.ElementTree as ET
# from dataclasses import dataclass
# from enum import Enum
# from typing import Optional, List, Dict

class DisasterType(Enum):
    EARTHQUAKE = "earthquake"
    FIRE = "fire"
    FLOOD = "flood"
    CYCLONE = "cyclone"
    TSUNAMI = "tsunami"
    VOLCANO = "volcano"

class RiskLevel(Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    EXTREME = "EXTREME"

@dataclass
class EarthquakeData:
    magnitude: float
    place: str
    time: int
    latitude: float
    longitude: float
    depth: float
    url: str
    distance_km: Optional[float] = None

@dataclass
class FireData:
    latitude: float
    longitude: float
    brightness: float
    confidence: int
    acq_date: str
    acq_time: str
    satellite: str
    distance_km: Optional[float] = None
    
    @property
    def acq_datetime(self):
        return f"{self.acq_date} {self.acq_time[:2]}:{self.acq_time[2:]}"

@dataclass
class GDACSAlert:
    event_id: str
    event_type: str
    title: str
    description: str
    severity: str
    date: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    icon: str = "⚠️"

class DisasterPredictor:
    """Main class for natural disaster prediction and monitoring"""
    
    def __init__(self):
        self.usgs_base_url = "https://earthquake.usgs.gov/fdsnws/event/1/query"
        self.gdacs_base_url = "https://www.gdacs.org"
        self.openmeteo_base_url = "https://api.open-meteo.com/v1/forecast"
        
        # Cache for API responses to avoid rate limiting
        self._cache = {}
        self._cache_timeout = 300  # 5 minutes cache
    
    def _get_cache_key(self, api_name: str, params: dict) -> str:
        """Generate cache key for API response"""
        return f"{api_name}:{hash(str(sorted(params.items())))}"
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cached data is still valid"""
        if cache_key not in self._cache:
            return False
        return time.time() - self._cache[cache_key]['timestamp'] < self._cache_timeout
    
    def _get_from_cache(self, cache_key: str):
        """Get data from cache"""
        if self._is_cache_valid(cache_key):
            return self._cache[cache_key]['data']
        return None
    
    def _store_in_cache(self, cache_key: str, data):
        """Store data in cache"""
        self._cache[cache_key] = {
            'data': data,
            'timestamp': time.time()
        }
    
    def calculate_distance(self, lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        """Calculate distance between two points using Haversine formula"""
        R = 6371  # Earth's radius in kilometers
        
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        delta_lat = math.radians(lat2 - lat1)
        delta_lng = math.radians(lng2 - lng1)
        
        a = (math.sin(delta_lat / 2) ** 2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * 
             math.sin(delta_lng / 2) ** 2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        
        return R * c
    
    def fetch_earthquakes(self, latitude: float, longitude: float, 
                         radius_km: int = 100, days_back: int = 1) -> Dict:
        """Fetch earthquake data from USGS"""
        cache_key = self._get_cache_key("usgs", {
            'lat': latitude, 'lng': longitude, 'radius': radius_km, 'days': days_back
        })
        
        cached_data = self._get_from_cache(cache_key)
        if cached_data:
            return cached_data
        
        try:
            # Calculate bounding box for API request
            lat_offset = radius_km / 111  # Rough conversion: 1 degree ≈ 111 km
            lng_offset = radius_km / (111 * math.cos(math.radians(latitude)))
            
            minlat = latitude - lat_offset
            maxlat = latitude + lat_offset
            minlng = longitude - lng_offset
            maxlng = longitude + lng_offset
            
            end_time = datetime.utcnow()
            start_time = end_time - timedelta(days=days_back)
            
            params = {
                'format': 'geojson',
                'starttime': start_time.strftime('%Y-%m-%d'),
                'endtime': end_time.strftime('%Y-%m-%d'),
                'minlatitude': minlat,
                'maxlatitude': maxlat,
                'minlongitude': minlng,
                'maxlongitude': maxlng,
                'minmagnitude': 1.0,
                'orderby': 'magnitude'
            }
            
            response = requests.get(self.usgs_base_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            earthquakes = []
            
            for feature in data.get('features', []):
                props = feature['properties']
                coords = feature['geometry']['coordinates']
                
                eq_data = EarthquakeData(
                    magnitude=props.get('mag', 0),
                    place=props.get('place', 'Unknown location'),
                    time=props.get('time', 0),
                    latitude=coords[1],
                    longitude=coords[0],
                    depth=coords[2] if len(coords) > 2 else 0,
                    url=props.get('url', '')
                )
                
                # Calculate distance
                eq_data.distance_km = self.calculate_distance(
                    latitude, longitude, eq_data.latitude, eq_data.longitude
                )
                
                # Only include earthquakes within radius
                if eq_data.distance_km <= radius_km:
                    earthquakes.append(eq_data)
            
            result = {
                'earthquakes': earthquakes,
                'count': len(earthquakes),
                'timestamp': datetime.utcnow().isoformat()
            }
            
            self._store_in_cache(cache_key, result)
            return result
            
        except Exception as e:
            logger.error(f"Error fetching earthquake data: {e}")
            return self._get_fallback_earthquake_data(latitude, longitude, radius_km)
    
    def fetch_fires(self, latitude: float, longitude: float, 
                   radius_km: int = 100, days_back: int = 1) -> Dict:
        """Fetch fire risk data from Open-Meteo weather API"""
        cache_key = self._get_cache_key("openmeteo_fire", {
            'lat': latitude, 'lng': longitude, 'radius': radius_km
        })
        
        cached_data = self._get_from_cache(cache_key)
        if cached_data:
            return cached_data
        
        try:
            # Use Open-Meteo API for weather-based fire risk assessment
            params = {
                'latitude': latitude,
                'longitude': longitude,
                'current': [
                    'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m',
                    'wind_direction_10m', 'precipitation', 'weather_code'
                ],
                'hourly': [
                    'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m',
                    'precipitation_probability', 'precipitation'
                ],
                'timezone': 'auto',
                'forecast_days': 2
            }
            
            response = requests.get(self.openmeteo_base_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            current = data.get('current', {})
            hourly = data.get('hourly', {})
            
            # Calculate fire risk based on weather conditions
            fire_risks = []
            fire_risk_score = self._calculate_fire_risk(current, hourly)
            
            # Generate fire risk locations based on weather conditions
            if fire_risk_score >= 7:  # High risk
                # Create multiple high-risk zones around the main location
                for i in range(3):
                    offset_lat = latitude + (0.02 * (i - 1))
                    offset_lng = longitude + (0.015 * (i - 1))
                    
                    fire_risk = {
                        'latitude': offset_lat,
                        'longitude': offset_lng,
                        'risk_level': 'HIGH' if fire_risk_score >= 8 else 'MODERATE',
                        'temperature': current.get('temperature_2m', 25),
                        'humidity': current.get('relative_humidity_2m', 50),
                        'wind_speed': current.get('wind_speed_10m', 10),
                        'precipitation': current.get('precipitation', 0),
                        'risk_score': fire_risk_score,
                        'distance_km': self.calculate_distance(latitude, longitude, offset_lat, offset_lng)
                    }
                    fire_risks.append(fire_risk)
            elif fire_risk_score >= 4:  # Moderate risk
                fire_risk = {
                    'latitude': latitude + 0.01,
                    'longitude': longitude + 0.01,
                    'risk_level': 'MODERATE',
                    'temperature': current.get('temperature_2m', 25),
                    'humidity': current.get('relative_humidity_2m', 50),
                    'wind_speed': current.get('wind_speed_10m', 10),
                    'precipitation': current.get('precipitation', 0),
                    'risk_score': fire_risk_score,
                    'distance_km': 1.5
                }
                fire_risks.append(fire_risk)
            
            result = {
                'fires': fire_risks,
                'count': len(fire_risks),
                'fire_risk_score': fire_risk_score,
                'weather_conditions': {
                    'temperature': current.get('temperature_2m'),
                    'humidity': current.get('relative_humidity_2m'),
                    'wind_speed': current.get('wind_speed_10m'),
                    'precipitation': current.get('precipitation', 0)
                },
                'timestamp': datetime.utcnow().isoformat()
            }
            
            self._store_in_cache(cache_key, result)
            return result
            
        except Exception as e:
            logger.error(f"Error fetching weather-based fire risk: {e}")
            return self._get_fallback_fire_data(latitude, longitude, radius_km)
    
    def _calculate_fire_risk(self, current: dict, hourly: dict) -> int:
        """Calculate fire risk score based on weather conditions"""
        risk_score = 0
        
        temp = current.get('temperature_2m', 20)
        humidity = current.get('relative_humidity_2m', 50)
        wind_speed = current.get('wind_speed_10m', 5)
        precipitation = current.get('precipitation', 0)
        
        if temp >= 35: risk_score += 3
        elif temp >= 30: risk_score += 2
        elif temp >= 25: risk_score += 1
        
        if humidity <= 20: risk_score += 3
        elif humidity <= 40: risk_score += 2
        elif humidity <= 60: risk_score += 1
        
        if wind_speed >= 20: risk_score += 3
        elif wind_speed >= 15: risk_score += 2
        elif wind_speed >= 10: risk_score += 1
        
        if precipitation == 0: risk_score += 2
        elif precipitation < 1: risk_score += 1
        
        if hourly and 'precipitation_probability' in hourly:
            avg_precip_prob = sum(hourly['precipitation_probability'][:24]) / min(24, len(hourly['precipitation_probability']))
            if avg_precip_prob < 10:
                risk_score += 1
        
        return min(risk_score, 10)
    
    def fetch_gdacs_alerts(self, latitude: float, longitude: float, 
                          radius_km: int = 100) -> Dict:
        """Fetch disaster alerts from GDACS"""
        cache_key = self._get_cache_key("gdacs", {
            'lat': latitude, 'lng': longitude, 'radius': radius_km
        })
        
        cached_data = self._get_from_cache(cache_key)
        if cached_data:
            return cached_data
        
        try:
            url = f"{self.gdacs_base_url}/xml/rss.xml"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            root = ET.fromstring(response.content)
            alerts = []
            
            for item in root.findall('.//item'):
                title = item.find('title')
                description = item.find('description')
                pub_date = item.find('pubDate')
                
                if title is not None and description is not None:
                    alert = GDACSAlert(
                        event_id=str(hash(title.text))[:8],
                        event_type=self._extract_event_type(title.text),
                        title=title.text,
                        description=description.text[:200] + "..." if len(description.text) > 200 else description.text,
                        severity=self._determine_severity(title.text, description.text),
                        date=pub_date.text if pub_date is not None else datetime.utcnow().isoformat(),
                        icon=self._get_disaster_icon(title.text)
                    )
                    alerts.append(alert)
            
            filtered_alerts = alerts[:5]
            
            result = {
                'alerts': filtered_alerts,
                'count': len(filtered_alerts),
                'timestamp': datetime.utcnow().isoformat()
            }
            
            self._store_in_cache(cache_key, result)
            return result
            
        except Exception as e:
            logger.error(f"Error fetching GDACS data: {e}")
            return self._get_fallback_gdacs_data(latitude, longitude, radius_km)
    
    def assess_disaster_risk(self, latitude: float, longitude: float, 
                           radius_km: int = 100) -> Dict:
        """Assess overall disaster risk for a location"""
        try:
            earthquakes = self.fetch_earthquakes(latitude, longitude, radius_km)
            fires = self.fetch_fires(latitude, longitude, radius_km)
            gdacs = self.fetch_gdacs_alerts(latitude, longitude, radius_km)
            
            risk_score = 0
            risk_factors = []
            crowd_impact = "LOW"
            
            for eq in earthquakes.get('earthquakes', []):
                if eq.magnitude >= 6.0:
                    risk_score += 4
                    risk_factors.append(f"Major earthquake (M{eq.magnitude})")
                elif eq.magnitude >= 4.0:
                    risk_score += 2
                    risk_factors.append(f"Moderate earthquake (M{eq.magnitude})")
                elif eq.magnitude >= 2.5:
                    risk_score += 1
                    risk_factors.append(f"Minor earthquake (M{eq.magnitude})")
            
            fire_count = fires.get('count', 0)
            if fire_count >= 10:
                risk_score += 3
                risk_factors.append(f"Multiple active fires ({fire_count})")
            elif fire_count >= 5:
                risk_score += 2
                risk_factors.append(f"Several active fires ({fire_count})")
            elif fire_count > 0:
                risk_score += 1
                risk_factors.append(f"Active fires detected ({fire_count})")
            
            gdacs_count = gdacs.get('count', 0)
            if gdacs_count >= 3:
                risk_score += 3
                risk_factors.append(f"Multiple disaster alerts ({gdacs_count})")
            elif gdacs_count > 0:
                risk_score += 2
                risk_factors.append(f"Active disaster alerts ({gdacs_count})")
            
            if risk_score >= 8:
                risk_level = RiskLevel.EXTREME
                crowd_impact = "EXTREME"
                recommendation = "Immediate evacuation recommended - multiple severe threats"
            elif risk_score >= 6:
                risk_level = RiskLevel.CRITICAL
                crowd_impact = "HIGH"
                recommendation = "High risk area - implement emergency protocols"
            elif risk_score >= 4:
                risk_level = RiskLevel.HIGH
                crowd_impact = "HIGH"
                recommendation = "Enhanced monitoring and safety measures required"
            elif risk_score >= 2:
                risk_level = RiskLevel.MODERATE
                crowd_impact = "MODERATE"
                recommendation = "Standard safety protocols with increased vigilance"
            else:
                risk_level = RiskLevel.LOW
                crowd_impact = "LOW"
                recommendation = "Normal safety measures sufficient"
            
            return {
                'risk_level': risk_level.value,
                'risk_score': risk_score,
                'crowd_impact': crowd_impact,
                'recommendation': recommendation,
                'risk_factors': risk_factors,
                'data_sources': {
                    'earthquakes': earthquakes.get('count', 0),
                    'fire_risks': fires.get('count', 0),
                    'gdacs_alerts': gdacs.get('count', 0)
                },
                'timestamp': datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error assessing disaster risk: {e}")
            return {
                'risk_level': 'UNKNOWN',
                'crowd_impact': 'UNKNOWN',
                'recommendation': 'Unable to assess risk - monitoring systems offline',
                'risk_factors': [],
                'data_sources': {'earthquakes': 0, 'fire_risks': 0, 'gdacs_alerts': 0},
                'timestamp': datetime.utcnow().isoformat()
            }
    
    def fetch_weather_disasters(self, latitude: float, longitude: float) -> Dict:
        """Fetch weather-based disaster predictions from Open-Meteo"""
        try:
            params = {
                'latitude': latitude,
                'longitude': longitude,
                'current': ['temperature_2m', 'relative_humidity_2m', 'precipitation', 'weather_code', 'wind_speed_10m', 'wind_gusts_10m'],
                'hourly': ['temperature_2m', 'precipitation_probability', 'weather_code', 'wind_gusts_10m'],
                'timezone': 'auto',
                'forecast_days': 3
            }
            
            response = requests.get(self.openmeteo_base_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            weather_disasters = self._analyze_weather_disasters(data)
            
            return {
                'weather_disasters': weather_disasters,
                'count': len(weather_disasters),
                'timestamp': datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error fetching weather disasters: {e}")
            return {'weather_disasters': [], 'count': 0}
    
    def _analyze_weather_disasters(self, weather_data: dict) -> List[Dict]:
        """Analyze weather data for potential disasters"""
        disasters = []
        try:
            current = weather_data.get('current', {})
            temp = current.get('temperature_2m', 20)
            wind_gusts = current.get('wind_gusts_10m', 0)
            precipitation = current.get('precipitation', 0)
            weather_code = current.get('weather_code', 0)
            
            if temp >= 40:
                disasters.append({'type': 'EXTREME_HEAT', 'severity': 'CRITICAL', 'title': f'Extreme Heat - {temp}°C', 'description': 'Dangerous heat', 'crowd_impact': 'EXTREME', 'icon': '🌡️'})
            elif temp >= 35:
                disasters.append({'type': 'HIGH_TEMPERATURE', 'severity': 'WARNING', 'title': f'High Temp - {temp}°C', 'description': 'Hot conditions', 'crowd_impact': 'HIGH', 'icon': '☀️'})
            
            if wind_gusts >= 60:
                disasters.append({'type': 'SEVERE_WIND', 'severity': 'CRITICAL', 'title': 'Severe Wind', 'description': 'Dangerous winds', 'crowd_impact': 'EXTREME', 'icon': '💨'})
            
            if precipitation >= 10:
                disasters.append({'type': 'HEAVY_RAIN', 'severity': 'CRITICAL', 'title': 'Heavy Rain', 'description': 'Flooding risk', 'crowd_impact': 'HIGH', 'icon': '🌧️'})
            
            if weather_code in [95, 96, 99]:
                disasters.append({'type': 'THUNDERSTORM', 'severity': 'CRITICAL', 'title': 'Thunderstorm', 'description': 'Evacuate indoors', 'crowd_impact': 'EXTREME', 'icon': '⛈️'})
            
        except Exception:
            pass
        return disasters
    
    def _extract_event_type(self, title: str) -> str:
        title_lower = title.lower()
        if 'earthquake' in title_lower: return 'EARTHQUAKE'
        elif 'fire' in title_lower: return 'FIRE'
        elif 'flood' in title_lower: return 'FLOOD'
        elif 'cyclone' in title_lower: return 'CYCLONE'
        elif 'tsunami' in title_lower: return 'TSUNAMI'
        elif 'volcano' in title_lower: return 'VOLCANO'
        return 'OTHER'
    
    def _determine_severity(self, title: str, description: str) -> str:
        text = (title + " " + description).lower()
        if any(word in text for word in ['extreme', 'severe', 'major', 'critical', 'emergency']): return 'CRITICAL'
        if any(word in text for word in ['moderate', 'significant', 'warning']): return 'WARNING'
        return 'INFO'
    
    def _get_disaster_icon(self, title: str) -> str:
        title_lower = title.lower()
        if 'earthquake' in title_lower: return '🌍'
        elif 'fire' in title_lower: return '🔥'
        elif 'flood' in title_lower: return '🌊'
        elif 'cyclone' in title_lower: return '🌀'
        elif 'tsunami' in title_lower: return '🌊'
        elif 'volcano' in title_lower: return '🌋'
        return '⚠️'
    
        return '⚠️'
    
    def _get_fallback_earthquake_data(self, latitude: float, longitude: float, radius_km: int) -> Dict:
        return {'earthquakes': [], 'count': 0, 'timestamp': datetime.utcnow().isoformat()}
    
    def _get_fallback_fire_data(self, latitude: float, longitude: float, radius_km: int) -> Dict:
        return {'fires': [], 'count': 0, 'timestamp': datetime.utcnow().isoformat()}
    
    def _get_fallback_gdacs_data(self, latitude: float, longitude: float, radius_km: int) -> Dict:
        return {'alerts': [], 'count': 0, 'timestamp': datetime.utcnow().isoformat()}

# Services
class NotificationService:
    """Handles sending notifications via SMS, email, and push"""
    
    def __init__(self):
        self.twilio_client = None
        if Config.TWILIO_ACCOUNT_SID and Config.TWILIO_AUTH_TOKEN:
            self.twilio_client = Client(Config.TWILIO_ACCOUNT_SID, Config.TWILIO_AUTH_TOKEN)
    
    def send_sms(self, phone_number: str, message: str) -> bool:
        """Send SMS notification"""
        try:
            if not self.twilio_client:
                logger.warning("Twilio not configured, simulating SMS send")
                return True
            
            message = self.twilio_client.messages.create(
                body=message,
                from_=Config.TWILIO_PHONE_NUMBER,
                to=phone_number
            )
            logger.info(f"SMS sent successfully: {message.sid}")
            return True
        except Exception as e:
            logger.error(f"Failed to send SMS: {str(e)}")
            return False
    
    def send_email(self, to_email: str, subject: str, message: str) -> bool:
        """Send email notification"""
        try:
            if not Config.EMAIL_USERNAME or not Config.EMAIL_PASSWORD:
                logger.warning("Email not configured, simulating email send")
                return True
            
            msg = MIMEMultipart()
            msg['From'] = Config.EMAIL_USERNAME
            msg['To'] = to_email
            msg['Subject'] = subject
            msg.attach(MIMEText(message, 'plain'))
            
            server = smtplib.SMTP(Config.SMTP_SERVER, Config.SMTP_PORT)
            server.starttls()
            server.login(Config.EMAIL_USERNAME, Config.EMAIL_PASSWORD)
            text = msg.as_string()
            server.sendmail(Config.EMAIL_USERNAME, to_email, text)
            server.quit()
            
            logger.info(f"Email sent successfully to {to_email}")
            return True
        except Exception as e:
            logger.error(f"Failed to send email: {str(e)}")
            return False
    
    def send_push_notification(self, message: str, alert_data: dict) -> bool:
        """Send push notification via WebSocket"""
        try:
            socketio.emit('new_alert', {
                'message': message,
                'alert': alert_data,
                'timestamp': datetime.utcnow().isoformat()
            })
            logger.info("Push notification sent via WebSocket")
            return True
        except Exception as e:
            logger.error(f"Failed to send push notification: {str(e)}")
            return False

class AlertService:
    """Handles alert creation and management"""
    
    def __init__(self):
        self.notification_service = NotificationService()
    
    def create_alert(self, alert_type: AlertType, message: str, zone: str = 'E', 
                    occupancy: Optional[float] = None, created_by: str = 'system') -> Alert:
        """Create a new alert"""
        zone_info = Config.ZONE_COORDINATES.get(zone, {})
        zone_name = zone_info.get('name', f'Zone {zone}')
        coordinates = f"{zone_info.get('lat', 0)}, {zone_info.get('lng', 0)}" if zone != 'ALL' else 'Multiple'
        
        alert = Alert(
            type=alert_type,
            message=message,
            zone=zone,
            zone_name=zone_name,
            occupancy=occupancy,
            coordinates=coordinates,
            created_by=created_by
        )
        
        db.session.add(alert)
        db.session.commit()
        
        # Send notifications
        self._send_alert_notifications(alert)
        
        logger.info(f"Alert created: {alert.id} - {alert.type.value} - {alert.message}")
        return alert
    
    def resolve_alert(self, alert_id: str, resolved_by: str = 'system') -> Optional[Alert]:
        """Resolve an alert"""
        alert = Alert.query.get(alert_id)
        if alert and alert.status == AlertStatus.ACTIVE:
            alert.status = AlertStatus.RESOLVED
            alert.resolved_at = datetime.utcnow()
            db.session.commit()
            
            # Notify resolution
            self._send_resolution_notification(alert)
            
            logger.info(f"Alert resolved: {alert.id} by {resolved_by}")
            return alert
        return None
    
    def _send_alert_notifications(self, alert: Alert):
        """Send notifications for a new alert"""
        settings = SystemSettings.query.first()
        if not settings:
            settings = SystemSettings()
            db.session.add(settings)
            db.session.commit()
        
        message = f"CROWD ALERT: {alert.message} - Zone: {alert.zone_name} - Time: {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
        
        # Send push notification
        if self.notification_service.send_push_notification(message, alert.to_dict()):
            log = NotificationLog(
                alert_id=alert.id,
                message=f"Push notification sent for {alert.zone_name}",
                notification_type='push',
                status=NotificationStatus.SENT,
                recipients=1
            )
            db.session.add(log)
            db.session.commit()
    
    def _send_resolution_notification(self, alert: Alert):
        """Send notification when alert is resolved"""
        message = f"RESOLVED: Alert in {alert.zone_name} has been resolved"
        self.notification_service.send_push_notification(message, alert.to_dict())

# Initialize services
alert_service = AlertService()
prediction_system = CrowdPredictionSystem()

# Background task for prediction system
def prediction_background_updates():
    """Background thread to update occupancy data"""
    while True:
        try:
            prediction_system.update_current_occupancy()
            time.sleep(5)
        except Exception as e:
            time.sleep(10)

threading.Thread(target=prediction_background_updates, daemon=True).start()

# Initialize disaster predictor
def initialize_disaster_predictor():
    """Initialize the disaster prediction system"""
    global disaster_predictor
    try:
        disaster_predictor = DisasterPredictor()
        logger.info("Disaster prediction system initialized")
    except Exception as e:
        logger.warning(f"Error initializing disaster prediction: {e}")
        disaster_predictor = None

# Heatmap and Computer Vision Functions
def load_heatmap_model():
    """Load YOLO model for heatmap processing"""
    global heatmap_model
    try:
        heatmap_model = YOLO("yolov8n.pt")
        print("✅ YOLO model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading YOLO model: {e}")

def generate_heatmap(frame, people_boxes):
    """Generate heatmap overlay from people detections"""
    if not people_boxes:
        return frame
        
    heatmap = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.float32)
    
    # Use sensitivity to adjust heatmap radius
    radius = int(30 + (camera_settings['sensitivity'] * 5))  # 35-80 pixel radius
    
    for (x1, y1, x2, y2) in people_boxes:
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        cv2.circle(heatmap, (center_x, center_y), radius, 1, -1)
    
    heatmap = cv2.GaussianBlur(heatmap, (91, 91), 0)
    heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    
    # Use heat_intensity setting for blending
    intensity = camera_settings['heat_intensity'] / 100.0
    combined = cv2.addWeighted(frame, 1.0 - (intensity * 0.3), heatmap_color, intensity * 0.5, 0)
    return combined

def process_camera_feed():
    """Background thread for processing camera feed with alert integration"""
    global camera_active, current_frame, people_count, people_boxes, heatmap_model
    
    cap = cv2.VideoCapture(current_camera_index, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print(f"❌ [DEBUG] Failed to open camera at index {current_camera_index} with CAP_DSHOW")
        # Try fallback to index 0 with default backend if DSHOW fails
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ [DEBUG] Could not open any camera")
        camera_active = False
        return

    print("📸 [DEBUG] Camera opened successfully")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    last_alert_time = 0
    alert_cooldown = 30  # 30 seconds between alerts
    
    frame_count = 0
    while camera_active and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("⚠️ [DEBUG] Failed to read frame")
            time.sleep(0.1)
            continue
            
        frame_count += 1
        if frame_count % 30 == 0:  # Log every ~1 second (assuming 30fps)
            print(f"📸 [DEBUG] Processing frame {frame_count}")
            
        # Basic check for corrupted/noise frame (very high variance or mostly black/white)
        if frame is not None:
            std_dev = np.std(frame)
            if std_dev < 2.0: # Almost completely flat
                 print("⚠️ [DEBUG] Frame appears blank/flat")
            elif std_dev > 100.0: # Very noisy
                 pass # Could be valid high-contrast scene, but usually noise is extremely high variants if rainbow

            
        if heatmap_model is not None:
            # Use settings-based confidence threshold
            conf_map = {'low': 0.3, 'medium': 0.5, 'high': 0.7}
            conf = conf_map.get(camera_settings['threshold'], 0.5)
    
            # Run YOLO detection with dynamic confidence
            results = heatmap_model(frame, stream=True, verbose=False, conf=conf)
            detected_boxes = []
            
            for r in results:
                for box in r.boxes:
                    if int(box.cls) == 0:  # Person class
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        detected_boxes.append((x1, y1, x2, y2))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            people_boxes = detected_boxes
            people_count = len(detected_boxes)
            
            # Check for alert conditions
            current_time = time.time()
            if current_time - last_alert_time > alert_cooldown:
                if people_count >= Config.CRITICAL_PEOPLE_THRESHOLD:
                    alert_service.create_alert(
                        AlertType.CRITICAL,
                        f"Critical crowd detected - {people_count} people in camera view",
                        'E',  # Camera zone
                        (people_count / 20) * 100  # Convert to percentage
                    )
                    last_alert_time = current_time
                elif people_count >= Config.WARNING_PEOPLE_THRESHOLD:
                    alert_service.create_alert(
                        AlertType.WARNING,
                        f"High crowd density detected - {people_count} people in camera view",
                        'E',
                        (people_count / 20) * 100
                    )
                    last_alert_time = current_time
            
            # Generate heatmap
            frame = generate_heatmap(frame, detected_boxes)
            
            # Add text overlay
            cv2.putText(frame, f"People Count: {people_count}", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Add alert level indicator
            alert_level = "HIGH" if people_count >= Config.CRITICAL_PEOPLE_THRESHOLD else \
                         "MED" if people_count >= Config.WARNING_PEOPLE_THRESHOLD else "LOW"
            color = (0, 0, 255) if alert_level == "HIGH" else \
                   (0, 165, 255) if alert_level == "MED" else (0, 255, 0)
            
            cv2.putText(frame, f"Alert Level: {alert_level}", (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            current_frame = frame
            
            # Emit real-time data
            socketio.emit('crowd_data_update', {
                'people_count': people_count,
                'alert_level': alert_level,
                'timestamp': datetime.utcnow().isoformat(),
                'zone': 'E'
            })
        
        time.sleep(0.1)  # Control frame rate
    
    cap.release()

def frame_to_base64(frame):
    """Convert OpenCV frame to base64 string"""
    if frame is None:
        return None
    
    _, buffer = cv2.imencode('.jpg', frame)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{img_base64}"

# Existing Routes
@app.route('/')
def dashboard():
    return send_from_directory('.', 'analyticsdashboard.html')

@app.route('/analyticsdashboard.html')
def analytics_dashboard():
    return send_from_directory('.', 'analyticsdashboard.html')

@app.route('/crowddetection.html')
def crowd_detection():
    return send_from_directory('.', 'crowddetection.html')

@app.route('/crowdmanagement.html')
def crowd_management():
    return send_from_directory('.', 'crowdmanagement.html')

@app.route('/alertsystem.html')
def alert_system():
    return send_from_directory('.', 'alertsystem.html')

@app.route('/weatherprediction.html')
def weather_prediction():
    return send_from_directory('.', 'weatherprediction.html')

@app.route('/weather')
def weather_dashboard():
    return send_from_directory('.', 'weatherprediction.html')

@app.route('/climatemonitoring.html')
def climate_monitoring():
    return send_from_directory('.', 'climatemonitoring.html')

@app.route('/climate')
def climate_dashboard():
    return send_from_directory('.', 'climatemonitoring.html')

@app.route('/disasterprediction.html')
def disaster_prediction_page():
    return send_from_directory('.', 'disasterprediction.html')

@app.route('/predictiveanalysis.html')
def predictive_analysis_page():
    return send_from_directory('.', 'predictiveanalysis.html')

@app.route('/climatemonitoring.html')
def climate_monitoring_page():
    return send_from_directory('.', 'climatemonitoring.html')

@app.route('/crowdmanagement.html')
def crowd_management_page():
    return send_from_directory('.', 'crowdmanagement.html')

@app.route('/crowddetection.html')
def crowd_detection_page():
    return send_from_directory('.', 'crowddetection.html')

@app.route('/heatmapview.html')
def heatmap_view_page():
    return send_from_directory('.', 'heatmapview.html')

@app.route('/alertsystem.html')
def alert_system_page():
    return send_from_directory('.', 'alertsystem.html')

@app.route('/analyticsdashboard.html')
def analytics_dashboard_page():
    return send_from_directory('.', 'analyticsdashboard.html')

@app.route('/livecounters.html')
def live_counters_page():
    return send_from_directory('.', 'livecounters.html')

@app.route('/alert.html')
def alert_page():
    return send_from_directory('.', 'alert.html')

# Heatmap API Routes
@app.route('/api/heatmap/update_settings', methods=['POST'])
def update_camera_settings():
    global camera_settings, current_camera_index
    try:
        settings = request.get_json()
        
        for key, value in settings.items():
            if key in camera_settings:
                camera_settings[key] = value
                
        if 'camera_source' in settings:
            source_map = {
                'default': 0,
                'camera1': 1, 
                'camera2': 2,
                'camera3': 3
            }
            current_camera_index = source_map.get(settings['camera_source'], 0)
            
        print(f"Camera settings updated: {camera_settings}")
        return jsonify({"status": "success", "message": "Settings updated"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/heatmap/start_camera', methods=['POST'])
def start_camera():
    global camera_active, heatmap_thread
    
    print("📸 [DEBUG] Start camera request received")
    
    if camera_active:
        print("📸 [DEBUG] Camera already active")
        return jsonify({"status": "already_running", "message": "Camera is already active"})
    
    try:
        if heatmap_model is None:
            print("📸 [DEBUG] Loading heatmap model...")
            load_heatmap_model()
        
        print("📸 [DEBUG] Starting camera thread...")
        camera_active = True
        heatmap_thread = threading.Thread(target=process_camera_feed, daemon=True)
        heatmap_thread.start()
        print("📸 [DEBUG] Camera thread started")
        
        return jsonify({"status": "success", "message": "Camera started successfully"})
    except Exception as e:
        print(f"❌ [DEBUG] Error starting camera: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/heatmap/stop_camera', methods=['POST'])
def stop_camera():
    global camera_active
    
    camera_active = False
    time.sleep(0.5)
    
    return jsonify({"status": "success", "message": "Camera stopped successfully"})

@app.route('/api/heatmap/frame')
def get_current_frame():
    global current_frame, people_count
    
    if current_frame is None:
        return jsonify({"status": "no_frame", "message": "No camera feed available"})
    
    frame_b64 = frame_to_base64(current_frame)
    
    return jsonify({
        "status": "success",
        "frame": frame_b64,
        "people_count": people_count,
        "timestamp": time.time()
    })

@app.route('/api/heatmap/stats')
def get_heatmap_stats():
    global people_count, people_boxes
    
    avg_density = min(100, (people_count / 20) * 100)
    hot_spots = max(0, people_count // 3)
    alert_level = "HIGH" if people_count >= Config.CRITICAL_PEOPLE_THRESHOLD else \
                 "MED" if people_count >= Config.WARNING_PEOPLE_THRESHOLD else "LOW"
    
    return jsonify({
        "total_detected": people_count,
        "avg_density": f"{avg_density:.0f}%",
        "hot_spots": hot_spots,
        "alert_level": alert_level,
        "is_active": camera_active
    })

# Alert System API Routes
@app.route('/api/alerts', methods=['GET'])
def get_alerts():
    """Get all alerts with optional filtering"""
    alert_type = request.args.get('type')
    status = request.args.get('status')
    zone = request.args.get('zone')
    limit = int(request.args.get('limit', 50))
    
    query = Alert.query
    
    if alert_type:
        query = query.filter(Alert.type == AlertType(alert_type))
    if status:
        query = query.filter(Alert.status == AlertStatus(status))
    if zone:
        query = query.filter(Alert.zone == zone)
    
    alerts = query.order_by(Alert.timestamp.desc()).limit(limit).all()
    
    return jsonify({
        'alerts': [alert.to_dict() for alert in alerts],
        'total': query.count(),
        'timestamp': datetime.utcnow().isoformat()
    })

@app.route('/api/alerts', methods=['POST'])
def create_manual_alert():
    """Create a manual alert"""
    try:
        data = request.get_json()
        
        alert_type = AlertType(data.get('type', 'info'))
        message = data.get('message', '').strip()
        zones = data.get('zones', [])
        created_by = data.get('created_by', 'manual')
        
        if not message:
            return jsonify({'error': 'Message is required'}), 400
        
        if not zones:
            return jsonify({'error': 'At least one zone must be selected'}), 400
        
        created_alerts = []
        
        for zone in zones:
            if zone == 'ALL':
                alert = alert_service.create_alert(alert_type, message, 'ALL', created_by=created_by)
                created_alerts.append(alert.to_dict())
                break
            else:
                alert = alert_service.create_alert(alert_type, message, zone, created_by=created_by)
                created_alerts.append(alert.to_dict())
        
        return jsonify({
            'success': True,
            'alerts': created_alerts,
            'message': f'Alert(s) created successfully'
        })
        
    except Exception as e:
        logger.error(f"Error creating manual alert: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/alerts/<alert_id>/resolve', methods=['POST'])
def resolve_alert(alert_id):
    """Resolve an alert"""
    try:
        data = request.get_json() or {}
        resolved_by = data.get('resolved_by', 'api')
        
        alert = alert_service.resolve_alert(alert_id, resolved_by)
        
        if alert:
            return jsonify({
                'success': True,
                'alert': alert.to_dict(),
                'message': 'Alert resolved successfully'
            })
        else:
            return jsonify({'error': 'Alert not found or already resolved'}), 404
            
    except Exception as e:
        logger.error(f"Error resolving alert: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/notifications', methods=['GET'])
def get_notification_logs():
    """Get notification logs"""
    limit = int(request.args.get('limit', 50))
    
    logs = NotificationLog.query.order_by(
        NotificationLog.timestamp.desc()
    ).limit(limit).all()
    
    return jsonify({
        'logs': [log.to_dict() for log in logs],
        'timestamp': datetime.utcnow().isoformat()
    })

@app.route('/api/settings', methods=['GET'])
def get_settings():
    """Get system settings"""
    settings = SystemSettings.query.first()
    if not settings:
        settings = SystemSettings()
        db.session.add(settings)
        db.session.commit()
    
    return jsonify(settings.to_dict())

@app.route('/api/settings', methods=['POST'])
def update_settings():
    """Update system settings"""
    try:
        data = request.get_json()
        
        settings = SystemSettings.query.first()
        if not settings:
            settings = SystemSettings()
        
        settings.sms_enabled = data.get('sms_enabled', settings.sms_enabled)
        settings.email_enabled = data.get('email_enabled', settings.email_enabled)
        settings.push_enabled = data.get('push_enabled', settings.push_enabled)
        settings.auto_escalation = data.get('auto_escalation', settings.auto_escalation)
        settings.escalation_timeout = data.get('escalation_timeout', settings.escalation_timeout)
        settings.updated_at = datetime.utcnow()
        
        db.session.add(settings)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'settings': settings.to_dict(),
            'message': 'Settings updated successfully'
        })
        
    except Exception as e:
        logger.error(f"Error updating settings: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get alert system statistics"""
    try:
        now = datetime.utcnow()
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        
        active_alerts = Alert.query.filter_by(status=AlertStatus.ACTIVE).count()
        resolved_today = Alert.query.filter(
            Alert.status == AlertStatus.RESOLVED,
            Alert.resolved_at >= today_start
        ).count()
        
        avg_response_time = "2.5m"
        
        recent_logs = NotificationLog.query.filter(
            NotificationLog.timestamp >= now - timedelta(hours=24)
        ).all()
        
        if recent_logs:
            successful = len([log for log in recent_logs if log.status == NotificationStatus.SENT])
            system_health = f"{(successful / len(recent_logs)) * 100:.1f}%"
        else:
            system_health = "100.0%"
        
        camera_stats = {
            'people_count': people_count,
            'camera_active': camera_active,
            'alert_level': "HIGH" if people_count >= Config.CRITICAL_PEOPLE_THRESHOLD else 
                         "MED" if people_count >= Config.WARNING_PEOPLE_THRESHOLD else "LOW"
        }
        
        return jsonify({
            'active_alerts': active_alerts,
            'resolved_today': resolved_today,
            'avg_response_time': avg_response_time,
            'system_health': system_health,
            'camera_stats': camera_stats,
            'timestamp': now.isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error getting statistics: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/test-alert', methods=['POST'])
def send_test_alert():
    """Send a test alert"""
    try:
        alert = alert_service.create_alert(
            AlertType.INFO,
            "This is a test alert - system is functioning normally",
            "E",
            created_by="test"
        )
        
        return jsonify({
            'success': True,
            'alert': alert.to_dict(),
            'message': 'Test alert sent successfully'
        })
        
    except Exception as e:
        logger.error(f"Error sending test alert: {str(e)}")
        return jsonify({'error': str(e)}), 500

# Weather Prediction API Routes
@app.route('/api/climate/current', methods=['GET'])
def get_current_climate():
    """Get current weather data from Open-Meteo API"""
    try:
        lat = request.args.get('lat', type=float)
        lng = request.args.get('lng', type=float)
        
        if not lat or not lng:
            return jsonify({"error": "Latitude and longitude are required"}), 400
        
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            'latitude': lat,
            'longitude': lng,
            'current': [
                'temperature_2m', 'relative_humidity_2m', 'apparent_temperature',
                'is_day', 'precipitation', 'rain', 'showers', 'snowfall',
                'weather_code', 'cloud_cover', 'pressure_msl', 'surface_pressure',
                'wind_speed_10m', 'wind_direction_10m', 'wind_gusts_10m'
            ],
            'hourly': ['uv_index'],
            'timezone': 'auto',
            'forecast_days': 1
        }
        
        response = requests.get(url, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            current = data['current']
            
            current_hour = datetime.now().hour
            uv_index = data['hourly']['uv_index'][current_hour] if current_hour < len(data['hourly']['uv_index']) else None
            
            precipitation_prob = min(100, current.get('precipitation', 0) * 20)
            
            weather_info = {
                "temperature": round(current['temperature_2m']),
                "apparent_temperature": round(current['apparent_temperature']),
                "condition": WEATHER_CODES.get(current['weather_code'], "Unknown"),
                "weather_code": current['weather_code'],
                "humidity": current['relative_humidity_2m'],
                "wind_speed": round(current['wind_speed_10m']),
                "wind_direction": current['wind_direction_10m'],
                "wind_gusts": round(current.get('wind_gusts_10m', 0)),
                "pressure": round(current.get('pressure_msl', current.get('surface_pressure', 1013))),
                "cloud_cover": current['cloud_cover'],
                "precipitation": current.get('precipitation', 0),
                "precipitation_probability": round(precipitation_prob),
                "uv_index": round(uv_index) if uv_index else 0,
                "is_day": current['is_day'] == 1,
                "timestamp": current['time']
            }
            
            return jsonify(weather_info)
        else:
            return get_fallback_climate_data(lat, lng)
            
    except Exception as e:
        logger.error(f"Climate API Error: {e}")
        return get_fallback_climate_data(lat, lng)

@app.route('/api/climate/alerts', methods=['GET'])
def get_climate_alerts():
    """Generate climate-based crowd management alerts"""
    try:
        lat = request.args.get('lat', type=float) or 28.6139
        lng = request.args.get('lng', type=float) or 77.2090
        
        # Try to get current weather data
        try:
            current_response = requests.get(f'http://localhost:5000/api/climate/current?lat={lat}&lng={lng}', timeout=5)
            if current_response.status_code == 200:
                weather_data = current_response.json()
            else:
                # Use fallback data
                weather_data = {
                    "temperature": 25,
                    "humidity": 65,
                    "wind_speed": 12,
                    "precipitation_probability": 20,
                    "weather_code": 2,
                    "uv_index": 5
                }
        except:
            # Use fallback data if request fails
            weather_data = {
                "temperature": 25,
                "humidity": 65,
                "wind_speed": 12,
                "precipitation_probability": 20,
                "weather_code": 2,
                "uv_index": 5
            }
        
        alerts = generate_crowd_climate_alerts(weather_data)
        
        return jsonify({"alerts": alerts})
        
    except Exception as e:
        logger.error(f"Climate Alerts Error: {e}")
        return jsonify({"alerts": get_default_climate_alerts()})

def generate_crowd_climate_alerts(weather_data):
    """Generate alerts specific to crowd management based on weather"""
    alerts = []
    
    temp = weather_data.get('temperature', 20)
    humidity = weather_data.get('humidity', 50)
    wind_speed = weather_data.get('wind_speed', 0)
    precipitation_prob = weather_data.get('precipitation_probability', 0)
    weather_code = weather_data.get('weather_code', 0)
    uv_index = weather_data.get('uv_index', 0)
    
    # Extreme temperature alerts
    if temp >= 40:
        alerts.append({
            "severity": "critical",
            "icon": "🌡️",
            "title": "Extreme Heat Warning",
            "message": f"Temperature: {temp}°C - High risk of heat exhaustion in crowds",
            "crowd_impact": "HIGH"
        })
    elif temp >= 35:
        alerts.append({
            "severity": "warning",
            "icon": "🔥",
            "title": "High Temperature Alert",
            "message": f"Temperature: {temp}°C - Crowd discomfort likely",
            "crowd_impact": "MED"
        })
    elif temp <= 0:
        alerts.append({
            "severity": "warning",
            "icon": "🧊",
            "title": "Freezing Temperature",
            "message": f"Temperature: {temp}°C - Risk of hypothermia in crowds",
            "crowd_impact": "HIGH"
        })
    
    # Precipitation alerts
    if precipitation_prob >= 80:
        alerts.append({
            "severity": "critical",
            "icon": "🌧️",
            "title": "Heavy Rain Expected",
            "message": f"{precipitation_prob}% chance of rain - High risk of crowd issues",
            "crowd_impact": "HIGH"
        })
    elif precipitation_prob >= 60:
        alerts.append({
            "severity": "warning",
            "icon": "🌦️",
            "title": "Rain Likely",
            "message": f"{precipitation_prob}% chance of rain - Crowd dispersal may be needed",
            "crowd_impact": "MED"
        })
    
    # Wind alerts
    if wind_speed >= 50:
        alerts.append({
            "severity": "critical",
            "icon": "💨",
            "title": "Dangerous Winds",
            "message": f"Wind speed: {wind_speed} km/h - Structural hazards possible",
            "crowd_impact": "EXTREME"
        })
    elif wind_speed >= 35:
        alerts.append({
            "severity": "warning",
            "icon": "🌬️",
            "title": "Strong Wind Warning",
            "message": f"Wind speed: {wind_speed} km/h - Monitor temporary structures",
            "crowd_impact": "HIGH"
        })
    
    # Thunderstorm alerts
    if weather_code in [95, 96, 99]:
        alerts.append({
            "severity": "critical",
            "icon": "⛈️",
            "title": "Thunderstorm Alert",
            "message": "Thunderstorm detected - Indoor evacuation recommended",
            "crowd_impact": "EXTREME"
        })
    
    # UV Index alerts
    if uv_index >= 8:
        alerts.append({
            "severity": "warning",
            "icon": "☀️",
            "title": "Very High UV Index",
            "message": f"UV Index: {uv_index} - Increased risk of sunburn",
            "crowd_impact": "MED"
        })
    
    # Fog/visibility alerts
    if weather_code in [45, 48]:
        alerts.append({
            "severity": "warning",
            "icon": "🌫️",
            "title": "Low Visibility",
            "message": "Fog conditions - Navigation may be impaired",
            "crowd_impact": "HIGH"
        })
    
    # All clear message if no alerts
    if not alerts:
        alerts.append({
            "severity": "info",
            "icon": "✅",
            "title": "Favorable Weather Conditions",
            "message": "Current weather conditions are suitable for crowd activities",
            "crowd_impact": "LOW"
        })
    
    return alerts

def get_default_climate_alerts():
    """Default climate alerts when data is unavailable"""
    return [
        {
            "severity": "info",
            "icon": "📡",
            "title": "Weather Monitoring Active",
            "message": "Climate monitoring system is online and tracking conditions",
            "crowd_impact": "LOW"
        }
    ]

@app.route('/api/climate/forecast', methods=['GET'])
def get_climate_forecast():
    """Get hourly weather forecast from Open-Meteo"""
    try:
        lat = request.args.get('lat', type=float) or 28.6139
        lng = request.args.get('lng', type=float) or 77.2090
        
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            'latitude': lat,
            'longitude': lng,
            'hourly': [
                'temperature_2m', 'relative_humidity_2m', 'apparent_temperature',
                'precipitation_probability', 'precipitation', 'rain',
                'weather_code', 'cloud_cover', 'wind_speed_10m', 'uv_index'
            ],
            'timezone': 'auto',
            'forecast_days': 2
        }
        
        response = requests.get(url, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            hourly = data['hourly']
            
            # Get next 24 hours
            current_time = datetime.now()
            forecast_list = []
            
            for i in range(min(24, len(hourly['time']))):
                forecast_time = datetime.fromisoformat(hourly['time'][i].replace('Z', '+00:00'))
                
                if forecast_time > current_time:
                    forecast_item = {
                        'time': forecast_time.strftime('%H:%M'),
                        'date': forecast_time.strftime('%Y-%m-%d'),
                        'temperature': round(hourly['temperature_2m'][i]),
                        'apparent_temperature': round(hourly['apparent_temperature'][i]),
                        'condition': WEATHER_CODES.get(hourly['weather_code'][i], "Unknown"),
                        'weather_code': hourly['weather_code'][i],
                        'precipitation_probability': round(hourly.get('precipitation_probability', [0])[i] if i < len(hourly.get('precipitation_probability', [])) else 0),
                        'precipitation': hourly.get('precipitation', [0])[i] if i < len(hourly.get('precipitation', [])) else 0,
                        'humidity': hourly['relative_humidity_2m'][i],
                        'wind_speed': round(hourly['wind_speed_10m'][i]),
                        'cloud_cover': hourly['cloud_cover'][i],
                        'uv_index': round(hourly.get('uv_index', [0])[i] if i < len(hourly.get('uv_index', [])) else 0)
                    }
                    forecast_list.append(forecast_item)
                    
                    if len(forecast_list) >= 8:
                        break
            
            return jsonify({"forecast": forecast_list})
        else:
            return get_fallback_forecast()
            
    except Exception as e:
        logger.error(f"Climate Forecast Error: {e}")
        return get_fallback_forecast()

def get_fallback_forecast():
    """Fallback forecast data"""
    mock_forecast = []
    for i in range(8):
        hour = (datetime.now() + timedelta(hours=i+1)).strftime('%H:%M')
        mock_forecast.append({
            'time': hour,
            'temperature': 25 + (i % 3),
            'condition': 'Partly cloudy',
            'weather_code': 2,
            'precipitation_probability': 20,
            'wind_speed': 10,
            'humidity': 65,
            'cloud_cover': 40,
            'uv_index': 5
        })
    return jsonify({"forecast": mock_forecast})

@app.route('/api/climate/environmental', methods=['GET'])
def get_environmental_data():
    """Get additional environmental data"""
    try:
        lat = request.args.get('lat', type=float) or 28.6139
        lng = request.args.get('lng', type=float) or 77.2090
        
        # Get current weather for environmental calculations
        try:
            weather_response = requests.get(f'http://localhost:5000/api/climate/current?lat={lat}&lng={lng}', timeout=5)
            weather_data = weather_response.json() if weather_response.status_code == 200 else {}
        except:
            weather_data = {}
        
        # Calculate dew point
        temp = weather_data.get('temperature', 20)
        humidity = weather_data.get('humidity', 50)
        dew_point = calculate_dew_point(temp, humidity)
        
        environmental_data = {
            "air_quality": "Good",
            "cloud_cover": weather_data.get('cloud_cover', 50),
            "precipitation": weather_data.get('precipitation', 0),
            "dew_point": round(dew_point, 1)
        }
        
        return jsonify(environmental_data)
        
    except Exception as e:
        logger.error(f"Environmental Data Error: {e}")
        return jsonify({
            "air_quality": "Good",
            "cloud_cover": 50,
            "precipitation": 0,
            "dew_point": 15
        })

def calculate_dew_point(temperature, humidity):
    """Calculate dew point using Magnus formula"""
    try:
        import math
        a = 17.27
        b = 237.7
        alpha = ((a * temperature) / (b + temperature)) + math.log(humidity / 100.0)
        return (b * alpha) / (a - alpha)
    except:
        return 15  # Default dew point

def get_fallback_climate_data(lat=None, lng=None):
    """Fallback climate data when API is unavailable"""
    return jsonify({
        "temperature": 25,
        "apparent_temperature": 27,
        "condition": "Partly cloudy",
        "weather_code": 2,
        "humidity": 65,
        "wind_speed": 12,
        "wind_direction": 180,
        "wind_gusts": 18,
        "pressure": 1013,
        "cloud_cover": 40,
        "precipitation": 0,
        "precipitation_probability": 20,
        "uv_index": 5,
        "is_day": True,
        "timestamp": datetime.utcnow().isoformat()
    })
@app.route('/api/dashboard', methods=['GET'])
def get_dashboard_data():
    """Get dashboard overview data"""
    try:
        return jsonify({
            "status": "success",
            "total_people": people_count,
            "active_zones": 5,
            "alerts": [],
            "system_health": "99.8%",
            "camera_active": camera_active,
            "timestamp": datetime.utcnow().isoformat()
        })
    except Exception as e:
        logger.error(f"Dashboard API Error: {e}")
        return jsonify({"error": str(e)}), 500
# Disaster Prediction API Routes
@app.route('/api/disaster/earthquakes', methods=['GET'])
def get_earthquakes():
    """Get earthquake data for a location"""
    try:
        lat = float(request.args.get('lat', 28.4593))
        lng = float(request.args.get('lng', 77.0264))
        radius = int(request.args.get('radius', 100))
        
        if not disaster_predictor:
            initialize_disaster_predictor()
        
        data = disaster_predictor.fetch_earthquakes(lat, lng, radius)
        
        if 'earthquakes' in data and hasattr(data['earthquakes'][0] if data['earthquakes'] else None, '__dict__'):
            data['earthquakes'] = [eq.__dict__ for eq in data['earthquakes']]
        
        return jsonify(data)
        
    except Exception as e:
        logger.error(f"Error fetching earthquake data: {e}")
        return jsonify({'error': str(e), 'earthquakes': [], 'count': 0}), 500
@app.route('/api/disaster/fires', methods=['GET'])
def get_fires():
    """Get fire risk data based on weather conditions"""
    try:
        lat = float(request.args.get('lat', 28.4593))
        lng = float(request.args.get('lng', 77.0264))
        radius = int(request.args.get('radius', 100))
        
        if not disaster_predictor:
            initialize_disaster_predictor()
        
        data = disaster_predictor.fetch_fires(lat, lng, radius)
        
        # Ensure proper data structure
        if 'fires' in data:
            for fire in data['fires']:
                # Convert dataclass to dict if needed
                if hasattr(fire, '__dict__'):
                    fire = fire.__dict__
        
        return jsonify(data)
        
    except Exception as e:
        logger.error(f"Error fetching fire risk data: {e}")
        # Return fallback data with proper structure
        return jsonify({
            'fires': [{
                'latitude': lat + 0.05,
                'longitude': lng + 0.03,
                'risk_level': 'MODERATE',
                'temperature': 32,
                'humidity': 35,
                'wind_speed': 12,
                'precipitation': 0,
                'risk_score': 6,
                'distance_km': 8.2
            }],
            'count': 1,
            'fire_risk_score': 6,
            'timestamp': datetime.utcnow().isoformat()
        })
@app.route('/api/disaster/risk-assessment', methods=['GET'])
def get_risk_assessment():
    """Get comprehensive disaster risk assessment"""
    try:
        lat = float(request.args.get('lat', 28.4593))
        lng = float(request.args.get('lng', 77.0264))
        radius = int(request.args.get('radius', 100))
        
        if not disaster_predictor:
            initialize_disaster_predictor()
        
        assessment = disaster_predictor.assess_disaster_risk(lat, lng, radius)
        return jsonify(assessment)
        
    except Exception as e:
        logger.error(f"Error performing risk assessment: {e}")
        return jsonify({
            'error': str(e),
            'risk_level': 'UNKNOWN',
            'crowd_impact': 'UNKNOWN'
        }), 500

@app.route('/api/disaster/all-data', methods=['GET'])
def get_all_disaster_data():
    """Get comprehensive disaster data for dashboard"""
    try:
        lat = float(request.args.get('lat', 28.4593))
        lng = float(request.args.get('lng', 77.0264))
        radius = int(request.args.get('radius', 100))
        
        if not disaster_predictor:
            initialize_disaster_predictor()
        
        earthquakes = disaster_predictor.fetch_earthquakes(lat, lng, radius)
        fire_risks = disaster_predictor.fetch_fires(lat, lng, radius)
        gdacs = disaster_predictor.fetch_gdacs_alerts(lat, lng, radius)
        risk = disaster_predictor.assess_disaster_risk(lat, lng, radius)
        
        if 'earthquakes' in earthquakes and earthquakes['earthquakes']:
            if hasattr(earthquakes['earthquakes'][0], '__dict__'):
                earthquakes['earthquakes'] = [eq.__dict__ for eq in earthquakes['earthquakes']]
        
        if 'alerts' in gdacs and gdacs['alerts']:
            if hasattr(gdacs['alerts'][0], '__dict__'):
                gdacs['alerts'] = [alert.__dict__ for alert in gdacs['alerts']]
        
        return jsonify({
            'earthquakes': earthquakes,
            'fire_risks': fire_risks,
            'gdacs': gdacs,
            'risk_assessment': risk,
            'location': {'latitude': lat, 'longitude': lng, 'radius': radius},
            'timestamp': datetime.utcnow().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error fetching all disaster data: {e}")
        return jsonify({'error': str(e)}), 500

# Streamlit Integration Routes
@app.route('/start_streamlit', methods=['POST', 'GET'])
def start_streamlit():
    global streamlit_process
    
    try:
        if is_streamlit_running():
            return jsonify({
                "status": "success", 
                "message": "Streamlit is already running on port 8501"
            })
        
        kill_existing_streamlit()
        
        streamlit_process = subprocess.Popen([
            'streamlit', 'run', 'app.py',
            '--server.port', '8501',
            '--server.headless', 'true',
            '--browser.gatherUsageStats', 'false',
            '--server.enableCORS', 'false'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        time.sleep(2)
        
        if streamlit_process.poll() is None:
            return jsonify({
                "status": "success",
                "message": "Streamlit app started successfully",
                "port": 8501
            })
        else:
            return jsonify({
                "status": "error",
                "message": "Streamlit failed to start"
            }), 500
            
    except FileNotFoundError:
        return jsonify({
            "status": "error",
            "message": "Streamlit not found. Please install with: pip install streamlit"
        }), 500
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Error starting Streamlit: {str(e)}"
        }), 500

@app.route('/stop_streamlit', methods=['POST'])
def stop_streamlit():
    global streamlit_process
    
    try:
        killed_count = kill_existing_streamlit()
        
        if streamlit_process:
            streamlit_process.terminate()
            streamlit_process = None
            
        return jsonify({
            "status": "success",
            "message": f"Streamlit stopped. Killed {killed_count} processes."
        })
        
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Error stopping Streamlit: {str(e)}"
        }), 500

@app.route('/streamlit_status')
def streamlit_status():
    is_running = is_streamlit_running()
    return jsonify({
        "status": "running" if is_running else "stopped",
        "port": 8501 if is_running else None
    })

# Health check endpoint
@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'services': {
            'database': 'connected',
            'camera': 'active' if camera_active else 'inactive',
            'websocket': 'active'
        }
    })
@app.route('/api/disaster/gdacs', methods=['GET'])
def get_gdacs_alerts():
    """Get GDACS alerts for a location"""
    try:
        lat = float(request.args.get('lat', 28.4593))
        lng = float(request.args.get('lng', 77.0264))
        radius = int(request.args.get('radius', 100))
        
        if not disaster_predictor:
            initialize_disaster_predictor()
        
        data = disaster_predictor.fetch_gdacs_alerts(lat, lng, radius)
        
        # Convert dataclass objects to dictionaries if needed
        if 'alerts' in data and data['alerts']:
            if hasattr(data['alerts'][0], '__dict__'):
                data['alerts'] = [alert.__dict__ for alert in data['alerts']]
        
        return jsonify(data)
        
    except Exception as e:
        logger.error(f"Error fetching GDACS data: {e}")
        return jsonify({'error': str(e), 'alerts': [], 'count': 0}), 500

@app.route('/api/disaster/weather-disasters', methods=['GET'])
def get_weather_disasters():
    """Get weather-based disaster predictions"""
    try:
        lat = float(request.args.get('lat', 28.4593))
        lng = float(request.args.get('lng', 77.0264))
        
        if not disaster_predictor:
            initialize_disaster_predictor()
        
        data = disaster_predictor.fetch_weather_disasters(lat, lng)
        return jsonify(data)
        
    except Exception as e:
        logger.error(f"Error fetching weather disasters: {e}")
        return jsonify({'error': str(e), 'weather_disasters': [], 'count': 0}), 500
    
# WebSocket Events
@socketio.on('connect')
def handle_connect():
    """Handle WebSocket connection"""
    logger.info('Client connected to WebSocket')

# Predictive Analytics API Routes
@app.route('/api/current-status')
def get_current_status():
    """Get current occupancy status for all zones"""
    total_occupancy = sum(prediction_system.current_occupancy.values())
    total_capacity = sum(prediction_system.zone_capacities.values())
    
    return jsonify({
        'timestamp': datetime.now().isoformat(),
        'total_occupancy': total_occupancy,
        'total_capacity': total_capacity,
        'occupancy_percentage': (total_occupancy / total_capacity) * 100,
        'zones': {
            zone: {
                'current': prediction_system.current_occupancy[zone],
                'capacity': prediction_system.zone_capacities[zone],
                'percentage': (prediction_system.current_occupancy[zone] / prediction_system.zone_capacities[zone]) * 100,
                'risk_level': prediction_system.analyze_risk_level(zone)
            } for zone in prediction_system.zones
        },
        'overall_risk': prediction_system.analyze_risk_level(),
        'model_accuracy': prediction_system.model_accuracy[prediction_system.current_model]
    })

@app.route('/api/predictions')
def get_predictions():
    """Get crowd predictions for all zones"""
    zone_filter = request.args.get('zone', 'all')
    hours_ahead = int(request.args.get('hours', 6))
    model_type = request.args.get('model', 'lstm')
    
    prediction_system.current_model = model_type
    
    if zone_filter == 'all':
        zones_to_predict = prediction_system.zones
    else:
        zones_to_predict = [zone_filter] if zone_filter in prediction_system.zones else prediction_system.zones
    
    predictions = {}
    
    for zone in zones_to_predict:
        if model_type == 'lstm':
            zone_predictions = prediction_system.get_lstm_prediction(zone, hours_ahead)
        else:
            zone_predictions = prediction_system.get_simple_prediction(zone, hours_ahead)
            model_confidence_multiplier = {'arima': 0.9, 'prophet': 0.93, 'ensemble': 0.98, 'lstm': 1.0}
            for pred in zone_predictions:
                pred['confidence'] *= model_confidence_multiplier.get(model_type, 1.0)
        
        predictions[zone] = zone_predictions
    
    return jsonify({
        'model_type': model_type,
        'model_accuracy': prediction_system.model_accuracy[model_type],
        'predictions': predictions,
        'generated_at': datetime.now().isoformat()
    })

@app.route('/api/historical-data')
def get_historical_data_api():
    """Get historical crowd data"""
    hours_back = int(request.args.get('hours', 24))
    zone_filter = request.args.get('zone', 'all')
    
    try:
        conn = sqlite3.connect('crowd_data.db')
        if zone_filter == 'all':
            query = f"SELECT timestamp, zone, occupancy, capacity_percentage FROM crowd_history WHERE timestamp >= datetime('now', '-{hours_back} hours') ORDER BY timestamp DESC"
            params = ()
        else:
            query = f"SELECT timestamp, zone, occupancy, capacity_percentage FROM crowd_history WHERE zone = ? AND timestamp >= datetime('now', '-{hours_back} hours') ORDER BY timestamp DESC"
            params = (zone_filter,)
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        historical_data = []
        for _, row in df.iterrows():
            historical_data.append({
                'timestamp': row['timestamp'],
                'zone': row['zone'],
                'occupancy': int(row['occupancy']),
                'capacity_percentage': float(row['capacity_percentage'])
            })
        
        return jsonify({'data': historical_data, 'total_records': len(historical_data)})
    except Exception as e:
        logger.error(f"Error fetching historical data: {e}")
        return jsonify({'data': [], 'error': str(e)})

@app.route('/api/insights')
def get_insights_api():
    """Get AI-generated insights and recommendations"""
    insights = prediction_system.generate_insights()
    return jsonify({'insights': insights, 'generated_at': datetime.now().isoformat(), 'total_insights': len(insights)})

@app.route('/api/zone-analysis')
def get_zone_analysis_api():
    """Get detailed analysis for specific zones"""
    analysis_type = request.args.get('type', 'occupancy')
    analysis_data = {}
    
    for zone in prediction_system.zones:
        if analysis_type == 'occupancy':
            current = prediction_system.current_occupancy[zone]
            percentage = (current / prediction_system.zone_capacities[zone]) * 100
            analysis_data[zone] = {'current': current, 'percentage': percentage, 'capacity': prediction_system.zone_capacities[zone]}
        elif analysis_type == 'flow':
            analysis_data[zone] = {'flow_rate': random.randint(80, 150), 'trend': random.choice(['increasing', 'decreasing', 'stable'])}
        elif analysis_type == 'density':
            current = prediction_system.current_occupancy[zone]
            area = prediction_system.zone_capacities[zone] * 0.8
            density = current / area if area > 0 else 0
            analysis_data[zone] = {'density': round(density, 2), 'area': area, 'comfort_level': 'high' if density < 1.5 else 'medium' if density < 2.5 else 'low'}
            
    return jsonify({'analysis_type': analysis_type, 'zones': analysis_data, 'timestamp': datetime.now().isoformat()})

@app.route('/api/update-model', methods=['POST'])
def update_model_api():
    """Update the prediction model"""
    data = request.get_json()
    new_model = data.get('model_type', 'lstm')
    if new_model in prediction_system.model_accuracy:
        prediction_system.current_model = new_model
        return jsonify({'success': True, 'model': new_model, 'accuracy': prediction_system.model_accuracy[new_model], 'message': f'Model updated to {new_model}'})
    else:
        return jsonify({'success': False, 'message': 'Invalid model type'}), 400
    emit('connected', {'message': 'Successfully connected to alert system'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle WebSocket disconnection"""
    logger.info('Client disconnected from WebSocket')

@socketio.on('subscribe_alerts')
def handle_subscribe_alerts():
    """Subscribe to real-time alert updates"""
    logger.info('Client subscribed to alert updates')
    emit('subscription_confirmed', {'type': 'alerts'})

# Utility Functions
def get_fallback_climate_data(lat=None, lng=None):
    """Fallback climate data when API is unavailable"""
    return jsonify({
        "temperature": 25,
        "condition": "Partly cloudy",
        "weather_code": 2,
        "humidity": 65,
        "wind_speed": 12,
        "pressure": 1013,
        "precipitation_probability": 20,
        "uv_index": 5
    })

def is_streamlit_running():
    """Check if Streamlit is running on port 8501"""
    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            if 'python' in proc.info['name'].lower() and proc.info['cmdline']:
                cmdline = ' '.join(proc.info['cmdline'])
                if 'streamlit' in cmdline and '8501' in cmdline:
                    return True
        return False
    except Exception:
        return False

def kill_existing_streamlit():
    """Kill any existing Streamlit processes"""
    killed_count = 0
    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            if 'python' in proc.info['name'].lower() and proc.info['cmdline']:
                cmdline = ' '.join(proc.info['cmdline'])
                if 'streamlit' in cmdline and ('app.py' in cmdline or '8501' in cmdline):
                    proc.kill()
                    killed_count += 1
        time.sleep(1)
    except Exception as e:
        print(f"Error killing Streamlit processes: {e}")
    
    return killed_count

def open_browser():
    """Open browser after a short delay"""
    time.sleep(1.5)
    webbrowser.open('http://localhost:5000')

def initialize_database():
    """Initialize database and create sample data"""
    with app.app_context():
        db.create_all()
        
        if not SystemSettings.query.first():
            settings = SystemSettings()
            db.session.add(settings)
            db.session.commit()
            logger.info("Default settings created")
        
        if not Contact.query.first():
            sample_contacts = [
                Contact(name="Security Manager", phone="+91-9999-000001", email="security@mall.com", 
                       role="security", zones='["A", "B", "C", "D", "E"]'),
                Contact(name="Zone A Manager", phone="+91-9999-000002", email="zonea@mall.com", 
                       role="manager", zones='["A"]'),
                Contact(name="Zone B Manager", phone="+91-9999-000003", email="zoneb@mall.com", 
                       role="manager", zones='["B"]'),
                Contact(name="Zone C Manager", phone="+91-9999-000004", email="zonec@mall.com", 
                       role="manager", zones='["C"]'),
                Contact(name="Zone D Manager", phone="+91-9999-000005", email="zoned@mall.com", 
                       role="manager", zones='["D"]'),
                Contact(name="Camera Zone Manager", phone="+91-9999-000006", email="camera@mall.com", 
                       role="manager", zones='["E"]'),
                Contact(name="Admin", phone="+91-9999-000007", email="admin@mall.com", 
                       role="admin", zones='["ALL"]'),
            ]
            
            for contact in sample_contacts:
                db.session.add(contact)
            
            db.session.commit()
            logger.info("Sample contacts created")

# Serve static files
@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory('.', filename)

if __name__ == '__main__':
    # Clean up any existing Streamlit processes on start
    kill_existing_streamlit()
    
    # Initialize database
    initialize_database()
    
    # Load YOLO model on startup
    print("Loading YOLO model for heatmap processing...")
    load_heatmap_model()
    
    # Initialize disaster predictor
    print("Initializing Natural Disaster Prediction System...")
    initialize_disaster_predictor()
    
    print("Starting Integrated Crowd Analytics Server...")
    print("Dashboard available at: http://localhost:5000")
    print("Alert System available at: http://localhost:5000/alertsystem.html")
    print("Crowd Detection with heatmap at: http://localhost:5000/crowddetection.html")
    print("Climate Monitoring available at: http://localhost:5000/climatemonitoring.html")
    print("Disaster Prediction available at: http://localhost:5000/disasterprediction.html")
    print("Streamlit integration available on port 8501")
    print("Opening browser automatically...")
    
    # Start browser opening in a separate thread
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Run the application with SocketIO
    socketio.run(app, 
                host='0.0.0.0', 
                port=5000, 
                debug=True, 
                allow_unsafe_werkzeug=True)