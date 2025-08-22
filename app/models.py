from app import db
from datetime import datetime
import json

class VideoAnalysis(db.Model):
    """Model for storing video analysis sessions"""
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    analysis_status = db.Column(db.String(50), default='pending')  # pending, processing, completed, failed
    analysis_results = db.Column(db.Text)  # JSON string of analysis results
    dominant_hand = db.Column(db.String(20))  # left, right, uncertain, unknown
    dominant_hand_confidence = db.Column(db.Float)  # Confidence score for dominant hand detection
    
    def __repr__(self):
        return f'<VideoAnalysis {self.filename}>'
    
    def get_results(self):
        """Parse and return analysis results as dictionary"""
        if self.analysis_results:
            return json.loads(self.analysis_results)
        return {}

class StrokeAnalysis(db.Model):
    """Model for storing individual stroke analysis"""
    id = db.Column(db.Integer, primary_key=True)
    video_analysis_id = db.Column(db.Integer, db.ForeignKey('video_analysis.id'), nullable=False)
    stroke_type = db.Column(db.String(50), nullable=False)  # forehand, backhand, serve, volley
    confidence_score = db.Column(db.Float)
    frame_start = db.Column(db.Integer)
    frame_end = db.Column(db.Integer)
    analysis_data = db.Column(db.Text)  # JSON string of detailed analysis
    
    video_analysis = db.relationship('VideoAnalysis', backref=db.backref('strokes', lazy=True))
    
    def __repr__(self):
        return f'<StrokeAnalysis {self.stroke_type} - {self.confidence_score}>'
    
    def get_analysis_data(self):
        """Parse and return analysis data as dictionary"""
        if self.analysis_data:
            return json.loads(self.analysis_data)
        return {}

class ProfessionalComparison(db.Model):
    """Model for storing professional player comparison data"""
    id = db.Column(db.Integer, primary_key=True)
    stroke_analysis_id = db.Column(db.Integer, db.ForeignKey('stroke_analysis.id'), nullable=False)
    professional_player = db.Column(db.String(100), nullable=False)
    similarity_score = db.Column(db.Float)
    comparison_data = db.Column(db.Text)  # JSON string of comparison metrics
    
    stroke_analysis = db.relationship('StrokeAnalysis', backref=db.backref('comparisons', lazy=True))
    
    def __repr__(self):
        return f'<ProfessionalComparison {self.professional_player} - {self.similarity_score}>'
    
    def get_comparison_data(self):
        """Parse and return comparison data as dictionary"""
        if self.comparison_data:
            return json.loads(self.comparison_data)
        return {} 