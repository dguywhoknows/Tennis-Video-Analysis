from flask import Flask, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize extensions
db = SQLAlchemy()

def create_app():
    """Application factory pattern"""
    app = Flask(__name__, template_folder='../templates', static_folder='../static')
    
    # Configuration
    app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key')
    app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///tennis_analysis.db')
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    
    # File upload configuration
    app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
    app.config['UPLOAD_FOLDER'] = 'static/uploads'
    app.config['RESULTS_FOLDER'] = 'static/results'
    
    # Ensure upload directories exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
    
    # Initialize extensions
    db.init_app(app)
    CORS(app)
    
    # Register blueprints
    from app.routes import main_bp
    app.register_blueprint(main_bp)
    print("=== BLUEPRINT REGISTERED ===")
    
    # Add a direct route for testing
    @app.route('/direct-test')
    def direct_test():
        print("=== DIRECT TEST ROUTE CALLED ===")
        import sys
        sys.stdout.flush()
        return jsonify({'message': 'Direct route works!', 'status': 'ok'})
    
    # Add another test route
    @app.route('/simple')
    def simple():
        print("=== SIMPLE ROUTE CALLED ===")
        return "Hello World!"
    
    # Create database tables
    with app.app_context():
        db.create_all()
    
    return app 