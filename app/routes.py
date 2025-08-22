from flask import Blueprint, request, jsonify, render_template, current_app, send_from_directory, send_file
from werkzeug.utils import secure_filename
import os
import json
from datetime import datetime
from app.models import VideoAnalysis, StrokeAnalysis, ProfessionalComparison, db
from app.video_processor import TennisVideoProcessor
import threading
import time
import sys
from app.video_comparator import ForehandVideoComparator
from app.visual_overlay import TennisVisualOverlay

main_bp = Blueprint('main', __name__)

# Allowed video file extensions
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv'}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@main_bp.route('/')
def index():
    """Main page with video upload form"""
    print("=== INDEX ROUTE CALLED ===")
    return render_template('index.html')

@main_bp.route('/test')
def test():
    """Test route to check if Flask is working"""
    print("=== TEST ROUTE CALLED ===")
    sys.stdout.flush()
    return jsonify({'message': 'Flask is working!', 'status': 'ok'})

@main_bp.route('/upload', methods=['POST'])
def upload_video():
    """Handle video upload and start analysis"""
    print("=== UPLOAD ROUTE CALLED ===")
    try:
        # Check if file was uploaded
        if 'video' not in request.files:
            print("No video file in request")
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        
        # Check if file was selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload a video file.'}), 400
        
        # Secure filename and save
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        safe_filename = f"{timestamp}_{filename}"
        
        # Save file
        upload_path = os.path.join(current_app.config['UPLOAD_FOLDER'], safe_filename)
        file.save(upload_path)
        
        print(f"=== UPLOAD SUCCESSFUL ===")
        print(f"File saved to: {upload_path}")
        print(f"File size: {os.path.getsize(upload_path)} bytes")
        
        # Create database record
        video_analysis = VideoAnalysis(
            filename=safe_filename,
            original_filename=filename,
            analysis_status='pending'
        )
        db.session.add(video_analysis)
        db.session.commit()
        print(f"Database record created with ID: {video_analysis.id}")
        
        # Proper background analysis with current app context
        flask_app = current_app._get_current_object()
        analysis_id = video_analysis.id

        def analyze_in_background(app_obj, analysis_id, upload_path, safe_filename, original_filename):
            print("=== BACKGROUND ANALYSIS START ===")
            try:
                with app_obj.app_context():
                    # Re-fetch the analysis row to avoid detached instances
                    va = VideoAnalysis.query.get(analysis_id)
                    if not va:
                        print(f"Analysis {analysis_id} not found")
                        return

                    # Update to processing
                    va.analysis_status = 'processing'
                    db.session.commit()
                    print(f"[#{analysis_id}] Status = processing")

                    # Processor
                    processor = TennisVideoProcessor(
                        app_obj.config['UPLOAD_FOLDER'],
                        app_obj.config['RESULTS_FOLDER']
                    )

                    # Quick sanity check: open video
                    import cv2
                    cap = cv2.VideoCapture(upload_path)
                    if not cap.isOpened():
                        print(f"[#{analysis_id}] ERROR opening video")
                        va.analysis_status = 'failed'
                        db.session.commit()
                        return
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    print(f"[#{analysis_id}] Video OK: {total} frames @ {fps:.2f} fps")
                    cap.release()

                    # Process (limit frames for speed)
                    results = processor.process_video(upload_path)

                    # Save to DB
                    va.analysis_status = 'completed'
                    va.analysis_results = json.dumps(results)
                    
                    # Save dominant hand information if available
                    if 'analysis_summary' in results and 'dominant_hand_detection' in results['analysis_summary']:
                        dominant_hand_data = results['analysis_summary']['dominant_hand_detection']
                        va.dominant_hand = dominant_hand_data.get('dominant_hand', 'unknown')
                        va.dominant_hand_confidence = dominant_hand_data.get('confidence', 0.0)
                    
                    db.session.commit()
                    print(f"[#{analysis_id}] Status = completed & results saved")

                    # Save file result (don't delete the uploaded video - we need it for overlays/comparisons)
                    processor.save_analysis_results(results, safe_filename)
                    print(f"[#{analysis_id}] Results saved, keeping uploaded video for overlays/comparisons")

            except Exception as e:
                print(f"[#{analysis_id}] Background analysis failed: {e}")
                import traceback
                traceback.print_exc()
                try:
                    with app_obj.app_context():
                        va = VideoAnalysis.query.get(analysis_id)
                        if va:
                            va.analysis_status = 'failed'
                            db.session.commit()
                except Exception:
                    pass

        # Kick off thread
        t = threading.Thread(target=analyze_in_background, args=(flask_app, analysis_id, upload_path, safe_filename, filename))
        t.daemon = True
        t.start()
        print(f"Started background thread for analysis #{analysis_id}")

        return jsonify({
            'message': 'Video uploaded successfully',
            'analysis_id': analysis_id,
            'filename': filename,
            'status': 'pending'
        }), 200
        
    except Exception as e:
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@main_bp.route('/status/<int:analysis_id>')
def get_analysis_status(analysis_id):
    """Get the status of a video analysis"""
    print(f"=== STATUS CHECK CALLED for analysis_id: {analysis_id} ===")
    try:
        video_analysis = VideoAnalysis.query.get_or_404(analysis_id)
        print(f"Found video analysis: {video_analysis.filename}, status: {video_analysis.analysis_status}")
        
        response = {
            'id': video_analysis.id,
            'filename': video_analysis.original_filename,
            'status': video_analysis.analysis_status,
            'upload_date': video_analysis.upload_date.isoformat() if video_analysis.upload_date else None,
            'dominant_hand': video_analysis.dominant_hand,
            'dominant_hand_confidence': video_analysis.dominant_hand_confidence
        }
        
        if video_analysis.analysis_status == 'completed':
            results = video_analysis.get_results()
            print(f"Raw results: {results}")
            
            # Extract analysis summary from the new structure
            overall_analysis = results.get('overall_analysis', {})
            dominant_hand_detection = results.get('overall_analysis', {}).get('dominant_hand_detection', {})
            
            print(f"Extracted overall_analysis: {overall_analysis}")
            print(f"Extracted dominant_hand_detection: {dominant_hand_detection}")
            
            # Check for existing comparison videos
            import os
            import glob
            comparison_videos = []
            comparisons_dir = os.path.join(os.getcwd(), 'static', 'comparisons')
            if os.path.exists(comparisons_dir):
                # Look for comparison videos for this analysis
                pattern = os.path.join(comparisons_dir, f'comparison_{analysis_id}_*.mp4')
                comparison_files = glob.glob(pattern)
                for comp_file in comparison_files:
                    comp_filename = os.path.basename(comp_file)
                    comparison_videos.append({
                        'filename': comp_filename,
                        'url': f'/static/comparisons/{comp_filename}'
                    })
            
            # Return the complete results structure that the frontend expects
            response.update({
                'total_strokes_detected': overall_analysis.get('total_strokes_detected', 0),
                'analysis_quality': overall_analysis.get('analysis_quality', 0),
                'pose_detection_rate': overall_analysis.get('pose_detection_rate', 0),
                'stroke_type': overall_analysis.get('dominant_stroke_type', 'unknown'),
                'forehand_comparisons': results.get('forehand_comparisons', []),
                'backhand_comparisons': results.get('backhand_comparisons', []),
                'dominant_hand': dominant_hand_detection.get('dominant_hand', 'unknown'),
                'dominant_hand_confidence': dominant_hand_detection.get('confidence', 0),
                'backhand_type': overall_analysis.get('backhand_type', None),
                'processing_time': f"{results.get('processing_time', 0):.1f}s",
                'existing_comparison_videos': comparison_videos
            })
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': f'Error retrieving status: {str(e)}'}), 500

@main_bp.route('/results/<int:analysis_id>')
def get_analysis_results(analysis_id):
    """Get detailed analysis results"""
    try:
        video_analysis = VideoAnalysis.query.get_or_404(analysis_id)
        
        if video_analysis.analysis_status != 'completed':
            return jsonify({'error': 'Analysis not completed yet'}), 400
        
        results = video_analysis.get_results()
        
        # Get stroke analyses from database
        stroke_analyses = StrokeAnalysis.query.filter_by(video_analysis_id=analysis_id).all()
        
        detailed_results = {
            'video_info': results.get('video_info', {}),
            'analysis_summary': results.get('overall_analysis', {}),
            'stroke_analyses': results.get('stroke_analyses', []),
            'processing_timestamp': results.get('processing_timestamp'),
            'database_strokes': [
                {
                    'id': stroke.id,
                    'stroke_type': stroke.stroke_type,
                    'confidence_score': stroke.confidence_score,
                    'frame_start': stroke.frame_start,
                    'frame_end': stroke.frame_end,
                    'analysis_data': stroke.get_analysis_data()
                }
                for stroke in stroke_analyses
            ]
        }
        
        return jsonify(detailed_results)
        
    except Exception as e:
        return jsonify({'error': f'Error retrieving results: {str(e)}'}), 500

@main_bp.route('/analyses')
def list_analyses():
    """List all video analyses"""
    try:
        analyses = VideoAnalysis.query.order_by(VideoAnalysis.upload_date.desc()).limit(20).all()
        
        analyses_list = []
        for analysis in analyses:
            analyses_list.append({
                'id': analysis.id,
                'filename': analysis.original_filename,
                'status': analysis.analysis_status,
                'upload_date': analysis.upload_date.isoformat() if analysis.upload_date else None,
                'results_summary': analysis.get_results().get('overall_analysis', {})
            })
        
        return jsonify({'analyses': analyses_list})
        
    except Exception as e:
        return jsonify({'error': f'Error retrieving analyses: {str(e)}'}), 500

@main_bp.route('/compare/<int:stroke_id>')
def compare_with_professionals(stroke_id):
    """Compare a stroke with professional players"""
    try:
        stroke_analysis = StrokeAnalysis.query.get_or_404(stroke_id)
        
        # Get existing comparisons
        comparisons = ProfessionalComparison.query.filter_by(stroke_analysis_id=stroke_id).all()
        
        if not comparisons:
            # Generate new comparisons (simplified for demo)
            professional_players = ['Roger Federer', 'Rafael Nadal', 'Novak Djokovic', 'Serena Williams']
            
            for player in professional_players:
                # Simulate comparison data
                similarity_score = 0.7 + (hash(player) % 30) / 100  # Random score between 0.7-1.0
                
                comparison = ProfessionalComparison(
                    stroke_analysis_id=stroke_id,
                    professional_player=player,
                    similarity_score=similarity_score,
                    comparison_data=json.dumps({
                        'racket_arm_angle_diff': (hash(player) % 20) - 10,
                        'shoulder_alignment_diff': (hash(player) % 15) - 7.5,
                        'stance_width_diff': (hash(player) % 10) - 5,
                        'recommendations': [
                            'Keep your racket arm extended',
                            'Maintain shoulder alignment',
                            'Bend your knees more'
                        ]
                    })
                )
                db.session.add(comparison)
            
            db.session.commit()
            comparisons = ProfessionalComparison.query.filter_by(stroke_analysis_id=stroke_id).all()
        
        comparison_data = []
        for comp in comparisons:
            comparison_data.append({
                'player': comp.professional_player,
                'similarity_score': comp.similarity_score,
                'comparison_data': comp.get_comparison_data()
            })
        
        return jsonify({
            'stroke_type': stroke_analysis.stroke_type,
            'confidence_score': stroke_analysis.confidence_score,
            'comparisons': comparison_data
        })
        
    except Exception as e:
        return jsonify({'error': f'Error generating comparison: {str(e)}'}), 500

@main_bp.route('/reference/<filename>')
def get_reference_video(filename):
    """Serve reference videos for comparison"""
    reference_dir = os.path.join(current_app.root_path, '..', 'reference_videos')
    video_path = os.path.join(reference_dir, filename)
    
    if os.path.exists(video_path):
        return send_file(video_path, mimetype='video/mp4')
    else:
        return jsonify({'error': 'Reference video not found'}), 404

@main_bp.route('/forehand-comparisons/<int:analysis_id>')
def get_forehand_comparisons(analysis_id):
    """Get forehand comparisons with reference videos"""
    try:
        video_analysis = VideoAnalysis.query.get_or_404(analysis_id)
        
        if video_analysis.analysis_status != 'completed':
            return jsonify({'error': 'Analysis not completed yet'}), 400
        
        results = video_analysis.get_results()
        forehand_comparisons = results.get('forehand_comparisons', [])
        
        if not forehand_comparisons:
            return jsonify({'message': 'No forehand comparisons available', 'comparisons': []})
        
        return jsonify({
            'analysis_id': analysis_id,
            'filename': video_analysis.original_filename,
            'forehand_comparisons': forehand_comparisons
        })
        
    except Exception as e:
        return jsonify({'error': f'Error retrieving forehand comparisons: {str(e)}'}), 500

@main_bp.route('/generate-overlay/<int:analysis_id>', methods=['POST'])
def generate_overlay(analysis_id):
    """Generate visual overlay video for an analysis"""
    try:
        # Get the analysis from database
        analysis = VideoAnalysis.query.get(analysis_id)
        if not analysis:
            return jsonify({'error': 'Analysis not found'}), 404
        
        # Check if analysis is complete
        if analysis.analysis_status != 'completed':
            return jsonify({'error': 'Analysis not yet completed'}), 400
        
        # Get analysis results
        results = json.loads(analysis.analysis_results)
        frame_analyses = results.get('frame_analyses', [])
        
        if not frame_analyses:
            return jsonify({'error': 'No frame analysis data available'}), 400
        
        # Get dominant hand from overall_analysis (new) or analysis_summary (old)
        overall_analysis = results.get('overall_analysis', {})
        if overall_analysis:
            dominant_hand = overall_analysis.get('dominant_hand_detection', {}).get('dominant_hand', 'right')
        else:
            # Fallback to old structure
            analysis_summary = results.get('analysis_summary', {})
            dominant_hand = analysis_summary.get('dominant_hand', 'right')
        
        # Ensure we have a valid dominant hand
        if not dominant_hand or dominant_hand == 'unknown':
            dominant_hand = 'right'  # Default to right-handed
        
        # Create output directory
        output_dir = os.path.join(os.getcwd(), 'static', 'overlays')
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate overlay video
        overlay_generator = TennisVisualOverlay()
        output_filename = f"overlay_{analysis_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.mp4"
        output_path = os.path.join(output_dir, output_filename)
        
        # Get original video path from uploads folder - use absolute path to avoid path issues
        upload_folder = os.path.join(os.getcwd(), current_app.config['UPLOAD_FOLDER'])
        original_video_path = os.path.join(upload_folder, analysis.filename)
        
        print(f"DEBUG: Looking for video at: {original_video_path}")
        print(f"DEBUG: Current working directory: {os.getcwd()}")
        print(f"DEBUG: Upload folder: {upload_folder}")
        print(f"DEBUG: Analysis filename: {analysis.filename}")
        print(f"DEBUG: File exists: {os.path.exists(original_video_path)}")
        
        if not os.path.exists(original_video_path):
            return jsonify({'error': 'Original video file not found'}), 404
        
        # Generate overlay
        try:
            overlay_path = overlay_generator.create_overlay_video(
                original_video_path, frame_analyses, output_path, dominant_hand
            )
            print(f"Overlay generated successfully: {overlay_path}")
        except Exception as e:
            print(f"Error generating overlay: {e}")
            return jsonify({'error': f'Failed to generate overlay: {str(e)}'}), 500
        
        # Return the overlay video URL
        overlay_url = f"/static/overlays/{output_filename}"
        
        return jsonify({
            'success': True,
            'overlay_url': overlay_url,
            'message': 'Overlay video generated successfully'
        })
        
    except Exception as e:
        print(f"Error generating overlay: {e}")
        return jsonify({'error': str(e)}), 500

@main_bp.route('/generate-comparison/<int:analysis_id>', methods=['POST'])
def generate_comparison(analysis_id):
    """Generate side-by-side comparison video with reference"""
    try:
        # Get the analysis from database
        analysis = VideoAnalysis.query.get(analysis_id)
        if not analysis:
            return jsonify({'error': 'Analysis not found'}), 404
        
        # Check if analysis is complete
        if analysis.analysis_status != 'completed':
            return jsonify({'error': 'Analysis not yet completed'}), 400
        
        # Get analysis results
        results = json.loads(analysis.analysis_results)
        frame_analyses = results.get('frame_analyses', [])
        forehand_comparisons = results.get('forehand_comparisons', [])
        
        if not frame_analyses:
            return jsonify({'error': 'No frame analysis data available'}), 400
        
        if not forehand_comparisons:
            # Try to get from old structure or create a basic comparison
            if 'analysis_summary' in results:
                # Old structure - create basic comparison
                stroke_type = results.get('analysis_summary', {}).get('dominant_stroke_type', 'forehand')
                dominant_hand = results.get('analysis_summary', {}).get('dominant_hand', 'right')
                
                # Create a basic comparison structure
                forehand_comparisons = [{
                    'reference_video': 'default_reference.mp4',  # Placeholder
                    'similarity_score': 0.7,
                    'reference_timestamp': '2025-01-01',
                    'recommendations': ['Focus on proper form', 'Maintain balance'],
                    'metric_similarities': {'racket_arm_angle': 0.8, 'stance_width': 0.6}
                }]
            else:
                # Create a basic comparison for any stroke type
                stroke_type = results.get('overall_analysis', {}).get('dominant_stroke_type', 'forehand')
                if stroke_type == 'backhand':
                    # For backhands, use a backhand reference
                    forehand_comparisons = [{
                        'reference_video': '20250813-1950-52.5426929.mp4',
                        'similarity_score': 0.7,
                        'reference_timestamp': '2025-01-01',
                        'recommendations': ['Focus on proper form', 'Maintain balance'],
                        'metric_similarities': {'racket_arm_angle': 0.8, 'stance_width': 0.6}
                    }]
                else:
                    # For forehands, use a forehand reference
                    forehand_comparisons = [{
                        'reference_video': '20250813-1947-24.7726942.mp4',
                        'similarity_score': 0.7,
                        'reference_timestamp': '2025-01-01',
                        'recommendations': ['Focus on proper form', 'Maintain balance'],
                        'metric_similarities': {'racket_arm_angle': 0.8, 'stance_width': 0.6}
                    }]
        
        # Get best matching reference video
        best_comparison = max(forehand_comparisons, key=lambda x: x.get('similarity_score', 0))
        reference_filename = best_comparison.get('reference_video')
        
        if not reference_filename:
            # Fallback: use an existing reference video
            reference_filename = '20250813-1947-24.7726942.mp4'  # Use an existing file
            print(f"DEBUG: No reference video in comparison, using fallback: {reference_filename}")
        
        print(f"DEBUG: Using reference video: {reference_filename}")
        
        # Get dominant hand from overall_analysis (new) or analysis_summary (old)
        overall_analysis = results.get('overall_analysis', {})
        if overall_analysis:
            user_dominant_hand = overall_analysis.get('dominant_hand_detection', {}).get('dominant_hand', 'right')
        else:
            # Fallback to old structure
            analysis_summary = results.get('analysis_summary', {})
            user_dominant_hand = analysis_summary.get('dominant_hand', 'right')
        
        # Determine reference dominant hand from filename or comparison data
        # This is a simplified approach - you might want to store this in the database
        reference_dominant_hand = 'left' if 'left' in reference_filename.lower() else 'right'
        
        # Create output directory
        output_dir = os.path.join(os.getcwd(), 'static', 'comparisons')
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate comparison video
        overlay_generator = TennisVisualOverlay()
        output_filename = f"comparison_{analysis_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.mp4"
        output_path = os.path.join(output_dir, output_filename)
        
        # Get video paths - use absolute paths to avoid path issues
        upload_folder = os.path.join(os.getcwd(), current_app.config['UPLOAD_FOLDER'])
        user_video_path = os.path.join(upload_folder, analysis.filename)
        reference_video_path = os.path.join(os.getcwd(), 'reference_videos', reference_filename)
        
        print(f"DEBUG: Looking for user video at: {user_video_path}")
        print(f"DEBUG: Looking for reference video at: {reference_video_path}")
        print(f"DEBUG: Current working directory: {os.getcwd()}")
        print(f"DEBUG: Upload folder: {upload_folder}")
        print(f"DEBUG: Analysis filename: {analysis.filename}")
        print(f"DEBUG: User video exists: {os.path.exists(user_video_path)}")
        print(f"DEBUG: Reference video exists: {os.path.exists(reference_video_path)}")
        
        if not os.path.exists(user_video_path):
            return jsonify({'error': 'User video file not found'}), 404
        
        if not os.path.exists(reference_video_path):
            return jsonify({'error': 'Reference video file not found'}), 404
        
        # For now, we'll use the same frame analyses for both videos
        # In a real implementation, you'd analyze the reference video separately
        reference_analyses = frame_analyses  # Placeholder
        
        # Generate comparison
        try:
            comparison_path = overlay_generator.create_comparison_video(
                user_video_path, reference_video_path, frame_analyses, reference_analyses,
                output_path, user_dominant_hand, reference_dominant_hand
            )
            print(f"Comparison video generated successfully: {comparison_path}")
        except Exception as e:
            print(f"Error generating comparison video: {e}")
            return jsonify({'error': f'Failed to generate comparison video: {str(e)}'}), 500
        
        # Return the comparison video URL
        comparison_url = f"/static/comparisons/{output_filename}"
        
        return jsonify({
            'success': True,
            'comparison_url': comparison_url,
            'message': 'Comparison video generated successfully'
        })
        
    except Exception as e:
        print(f"Error generating comparison: {e}")
        return jsonify({'error': str(e)}), 500

@main_bp.route('/frame-articulation/<int:analysis_id>/<int:frame_idx>', methods=['GET'])
def get_frame_articulation(analysis_id, frame_idx):
    """Get detailed articulation text for a specific frame"""
    try:
        # Get the analysis from database
        analysis = VideoAnalysis.query.get(analysis_id)
        if not analysis:
            return jsonify({'error': 'Analysis not found'}), 404
        
        # Check if analysis is complete
        if analysis.analysis_status != 'completed':
            return jsonify({'error': 'Analysis not yet completed'}), 400
        
        # Get analysis results
        results = json.loads(analysis.analysis_results)
        frame_analyses = results.get('frame_analyses', [])
        
        # Find the specific frame
        frame_analysis = None
        for fa in frame_analyses:
            if fa.get('frame_idx') == frame_idx:
                frame_analysis = fa
                break
        
        if not frame_analysis:
            return jsonify({'error': 'Frame not found'}), 404
        
        # Get dominant hand from overall_analysis (new) or analysis_summary (old)
        overall_analysis = results.get('overall_analysis', {})
        if overall_analysis:
            dominant_hand = overall_analysis.get('dominant_hand_detection', {}).get('dominant_hand', 'right')
        else:
            # Fallback to old structure
            analysis_summary = results.get('analysis_summary', {})
            dominant_hand = analysis_summary.get('dominant_hand', 'right')
        
        # Generate articulation text
        overlay_generator = TennisVisualOverlay()
        articulation_text = overlay_generator.generate_articulation_text(frame_analysis, dominant_hand)
        
        return jsonify({
            'success': True,
            'frame_idx': frame_idx,
            'articulation_text': articulation_text,
            'dominant_hand': dominant_hand
        })
        
    except Exception as e:
        print(f"Error getting frame articulation: {e}")
        return jsonify({'error': str(e)}), 500

@main_bp.route('/clean-uploads')
def clean_uploads():
    """Clean up all files in uploads folder"""
    uploads_dir = current_app.config['UPLOAD_FOLDER']
    cleaned_count = 0
    
    try:
        for filename in os.listdir(uploads_dir):
            file_path = os.path.join(uploads_dir, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
                cleaned_count += 1
        return jsonify({'message': f'Cleaned {cleaned_count} files from uploads folder'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@main_bp.route('/static/<path:filename>')
def static_files(filename):
    """Serve static files"""
    return send_from_directory('static', filename)

@main_bp.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({'error': 'File too large. Maximum size is 100MB.'}), 413

@main_bp.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({'error': 'Resource not found'}), 404 