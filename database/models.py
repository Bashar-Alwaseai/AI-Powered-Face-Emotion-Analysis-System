from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json

db = SQLAlchemy()

class AnalysisResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    video_path = db.Column(db.String(500), nullable=False, index=True)
    total_faces = db.Column(db.Integer, default=0)
    emotions = db.Column(db.Text)
    acceptance_rate = db.Column(db.Float, default=0.0)
    rejection_rate = db.Column(db.Float, default=0.0)
    results_json = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        data = {
            'id': self.id,
            'video_path': self.video_path,
            'total_faces': self.total_faces,
            'acceptance_rate': float(self.acceptance_rate),
            'rejection_rate': float(self.rejection_rate),
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
        try:
            if self.emotions: data['emotions'] = json.loads(self.emotions)
            if self.results_json: data['results_json'] = json.loads(self.results_json)
        except: pass
        return data