# Tennis Video Analysis System

An AI-powered tennis video analysis application that provides automatic feedback and comparison to professional players for various tennis strokes including footwork, forehand, serve, backhand, and more.

## Features

- **Video Upload & Processing**: Upload tennis videos and get AI-powered analysis
- **Pose Detection**: Uses MediaPipe for real-time pose estimation and body tracking
- **Stroke Classification**: Automatically identifies and classifies tennis strokes (forehand, backhand, serve, volley)
- **Professional Comparisons**: Compare your technique with professional players
- **Detailed Metrics**: Analyze racket arm angles, shoulder alignment, stance width, knee bend, and more
- **Real-time Feedback**: Get instant feedback on your tennis technique

## Technology Stack

- **Backend**: Flask (Python)
- **Computer Vision**: OpenCV, MediaPipe
- **Machine Learning**: TensorFlow, scikit-learn
- **Database**: SQLite (development), PostgreSQL (production)
- **Frontend**: HTML, CSS, JavaScript, Bootstrap
- **Video Processing**: OpenCV, FFmpeg

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd tennis-analysis
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Create a .env file
   echo "SECRET_KEY=your-secret-key-here" > .env
   echo "DATABASE_URL=sqlite:///tennis_analysis.db" >> .env
   ```

5. **Run the application**
   ```bash
   python run.py
   ```

6. **Access the application**
   Open your browser and go to `http://localhost:5000`

## Usage

### Uploading a Video

1. Click on the upload area or drag and drop a video file
2. Supported formats: MP4, AVI, MOV, MKV, WMV, FLV
3. Maximum file size: 100MB
4. The system will automatically start analyzing your video

### Understanding Results

The analysis provides:

- **Stroke Detection**: Identifies different types of tennis strokes
- **Pose Analysis**: Analyzes body positioning and movement
- **Professional Comparisons**: Compares your technique with professional players
- **Quality Metrics**: Provides scores for various aspects of your technique

### Analysis Metrics

- **Racket Arm Angle**: Measures the angle of your racket arm during strokes
- **Shoulder Alignment**: Analyzes shoulder positioning and rotation
- **Stance Width**: Measures the width of your stance
- **Knee Bend**: Analyzes the degree of knee flexion
- **Balance Stability**: Measures your center of balance throughout the stroke
- **Motion Smoothness**: Evaluates the fluidity of your movement

## API Endpoints

### Video Upload
- `POST /upload` - Upload a tennis video for analysis

### Analysis Status
- `GET /status/<analysis_id>` - Get the status of a video analysis

### Results
- `GET /results/<analysis_id>` - Get detailed analysis results
- `GET /analyses` - List all video analyses

### Professional Comparisons
- `GET /compare/<stroke_id>` - Compare a stroke with professional players

## Project Structure

```
tennis-analysis/
├── app/
│   ├── __init__.py          # Flask app initialization
│   ├── models.py            # Database models
│   ├── pose_detector.py     # MediaPipe pose detection
│   ├── video_processor.py   # Video processing and analysis
│   └── routes.py            # Flask routes and API endpoints
├── templates/
│   └── index.html           # Main web interface
├── static/
│   ├── uploads/             # Uploaded video files
│   └── results/             # Analysis results
├── requirements.txt          # Python dependencies
├── run.py                   # Application entry point
└── README.md               # This file
```

## Development

### Adding New Features

1. **New Stroke Types**: Modify `pose_detector.py` to add new stroke classification
2. **Additional Metrics**: Extend the analysis in `video_processor.py`
3. **UI Improvements**: Update `templates/index.html` and add CSS/JS

### Database Schema

The application uses three main models:

- **VideoAnalysis**: Stores video upload information and overall results
- **StrokeAnalysis**: Stores individual stroke analysis data
- **ProfessionalComparison**: Stores comparison data with professional players

### Testing

```bash
# Run basic tests
python -m pytest tests/

# Run with coverage
python -m pytest --cov=app tests/
```

## Deployment

### Production Setup

1. **Environment Variables**
   ```bash
   export FLASK_ENV=production
   export SECRET_KEY=your-production-secret-key
   export DATABASE_URL=postgresql://user:password@localhost/tennis_analysis
   ```

2. **Using Gunicorn**
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5000 run:app
   ```

3. **Using Docker**
   ```bash
   docker build -t tennis-analysis .
   docker run -p 5000:5000 tennis-analysis
   ```

## Troubleshooting

### Common Issues

1. **MediaPipe Installation**: If you encounter issues with MediaPipe, try:
   ```bash
   pip install mediapipe --upgrade
   ```

2. **OpenCV Issues**: For OpenCV problems:
   ```bash
   pip uninstall opencv-python
   pip install opencv-python-headless
   ```

3. **Memory Issues**: For large video files, consider:
   - Reducing video resolution
   - Processing in smaller chunks
   - Increasing system memory

### Performance Optimization

- **Video Processing**: The system processes every 3rd frame by default
- **Pose Detection**: Uses MediaPipe's optimized pose detection model
- **Database**: Uses SQLite for development, PostgreSQL for production

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- MediaPipe for pose detection capabilities
- OpenCV for video processing
- Flask community for the web framework
- Professional tennis players for technique reference

## Support

For support and questions:
- Create an issue in the repository
- Check the troubleshooting section
- Review the API documentation

---

**Note**: This is a demonstration project. For production use, consider implementing additional security measures, error handling, and performance optimizations. 