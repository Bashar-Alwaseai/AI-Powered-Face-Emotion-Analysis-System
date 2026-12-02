import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'your-super-secret-key-2024'
    SQLALCHEMY_DATABASE_URI = 'sqlite:///facial_analysis.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = 'static/uploads'
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB
    YOLO_MODEL_PATH = 'yolov8n.pt'