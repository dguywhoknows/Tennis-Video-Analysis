#!/usr/bin/env python3
"""
Script to analyze reference videos and create professional comparison data
"""

import os
import json
from app import create_app, db
from app.models import VideoAnalysis
from app.video_processor import TennisVideoProcessor

def analyze_reference_videos():
    """Analyze all reference videos and create database entries"""
    app = create_app()
    app.app_context().push()
    
    reference_dir = os.path.join(os.getcwd(), 'reference_videos')
    upload_dir = os.path.join(os.getcwd(), 'static', 'uploads')
    
    # Create uploads directory if it doesn't exist
    os.makedirs(upload_dir, exist_ok=True)
    
    # Get list of reference videos
    reference_files = [f for f in os.listdir(reference_dir) if f.endswith('.mp4')]
    
    print(f"Found {len(reference_files)} reference videos")
    
    processor = TennisVideoProcessor(upload_dir, os.path.join(os.getcwd(), 'static', 'results'))
    
    for ref_file in reference_files:
        ref_path = os.path.join(reference_dir, ref_file)
        
        # Check if this reference video is already analyzed
        existing = VideoAnalysis.query.filter_by(original_filename=ref_file).first()
        if existing:
            print(f"Reference video {ref_file} already analyzed (ID: {existing.id})")
            continue
        
        print(f"Analyzing reference video: {ref_file}")
        
        try:
            # Copy reference video to uploads folder for processing
            import shutil
            upload_filename = f"ref_{ref_file}"
            upload_path = os.path.join(upload_dir, upload_filename)
            shutil.copy2(ref_path, upload_path)
            
            # Process the video
            results = processor.process_video(upload_path)
            
            # Create database entry
            video_analysis = VideoAnalysis(
                filename=upload_filename,
                original_filename=ref_file,
                analysis_status='completed',
                analysis_results=json.dumps(results)
            )
            
            # Set dominant hand based on filename or analysis
            if 'left' in ref_file.lower():
                video_analysis.dominant_hand = 'left'
                video_analysis.dominant_hand_confidence = 0.9
            else:
                video_analysis.dominant_hand = 'right'
                video_analysis.dominant_hand_confidence = 0.9
            
            db.session.add(video_analysis)
            db.session.commit()
            
            print(f"Created reference analysis ID: {video_analysis.id}")
            
            # Clean up the copied file
            os.remove(upload_path)
            
        except Exception as e:
            print(f"Error analyzing {ref_file}: {e}")
            import traceback
            traceback.print_exc()
    
    print("Reference video analysis complete!")

if __name__ == '__main__':
    analyze_reference_videos()
