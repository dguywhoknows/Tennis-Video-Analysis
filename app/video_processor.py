import cv2
import os
import numpy as np
from typing import List, Dict, Tuple, Optional
import json
from datetime import datetime
from app.pose_detector import TennisPoseDetector
from app.video_comparator import ForehandVideoComparator
import time

class TennisVideoProcessor:
    """Process tennis videos for pose analysis and stroke detection"""
    
    def __init__(self, upload_folder: str, results_folder: str):
        self.upload_folder = upload_folder
        self.results_folder = results_folder
        self.pose_detector = TennisPoseDetector()
        self.forehand_comparator = ForehandVideoComparator(os.path.join(os.path.dirname(upload_folder), 'reference_videos'))
        
        # Fast analysis mode to avoid heavy processing during setup/troubleshooting
        # Set FAST_ANALYSIS=0 to disable and run full pose detection
        self.fast_mode = os.environ.get('FAST_ANALYSIS', '0') == '1'
        
        # Ensure directories exist
        os.makedirs(upload_folder, exist_ok=True)
        os.makedirs(results_folder, exist_ok=True)
    
    def process_video(self, video_path: str) -> Dict:
        """Process a tennis video and return analysis results"""
        start_time = time.time()
        
        try:
            print(f"Starting video processing: {video_path}")
            
            # Open video file
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {video_path}")
            
            # Get video properties
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = frame_count / fps if fps > 0 else 0
            
            print(f"Video properties: {frame_count} frames, {fps:.2f} fps, {duration:.2f}s duration")
            
            # Process frames
            frame_idx = 0
            pose_sequence = []
            frame_analyses = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every 3rd frame to reduce computation
                if frame_idx % 3 == 0:
                    # Detect pose in frame
                    pose_data = self.pose_detector.detect_pose(frame)
                    
                    if pose_data:
                        print(f"DEBUG: Frame {frame_idx} - Pose detected with {len(pose_data['landmarks'])} landmarks")
                        
                        # Generate basic frame analysis (pose data only, no stroke type yet)
                        basic_analysis = self.pose_detector.analyze_stroke_pose_basic(pose_data)
                        
                        print(f"DEBUG: Frame {frame_idx} - Basic analysis generated: {basic_analysis.keys() if basic_analysis else 'None'}")
                        
                        frame_analysis = {
                            'frame_idx': frame_idx,
                            'timestamp': frame_idx / fps,
                            'pose_data': pose_data,
                            'basic_analysis': basic_analysis
                        }
                        
                        pose_sequence.append(pose_data)
                        frame_analyses.append(frame_analysis)
                        
                        print(f"Processed frame {frame_idx}/{frame_count} - Pose detected")
                    else:
                        print(f"Processed frame {frame_idx}/{frame_count} - No pose detected")
                
                frame_idx += 1
                
                # Progress indicator
                if frame_idx % 100 == 0:
                    print(f"Processed {frame_idx}/{frame_count} frames")
            
            cap.release()
            
            print(f"Completed frame processing. Total frames analyzed: {len(frame_analyses)}")
            
            # Calculate processing time first
            processing_time = time.time() - start_time
            
            # Generate overall analysis
            print(f"DEBUG: Generating overall analysis from {len(frame_analyses)} frame analyses")
            overall_analysis = self._generate_overall_analysis(frame_analyses, processing_time)
            print(f"DEBUG: Overall analysis generated: {overall_analysis}")
            
            # Now that we have the overall dominant hand, analyze stroke types for each frame
            if overall_analysis and 'dominant_hand_detection' in overall_analysis:
                dominant_hand = overall_analysis['dominant_hand_detection']['dominant_hand']
                print(f"DEBUG: Using overall dominant hand '{dominant_hand}' for frame stroke analysis")
                
                for frame_analysis in frame_analyses:
                    if 'pose_data' in frame_analysis:
                        # Analyze stroke type using the determined dominant hand
                        stroke_analysis = self.pose_detector.analyze_stroke_pose_with_hand(
                            frame_analysis['pose_data'], dominant_hand
                        )
                        frame_analysis['stroke_analysis'] = stroke_analysis
                        print(f"DEBUG: Frame {frame_analysis['frame_idx']} stroke analysis: {stroke_analysis.get('stroke_type', 'unknown')}")
            else:
                print(f"DEBUG: No dominant hand detected, skipping frame stroke analysis")
            
            # Perform forehand comparison if not in fast mode
            forehand_comparisons = []
            backhand_comparisons = []
            if not self.fast_mode and frame_analyses:
                try:
                    # Get stroke type from overall analysis
                    stroke_type = overall_analysis.get('dominant_stroke_type', 'unknown')
                    print(f"DEBUG: Using stroke type from overall analysis: {stroke_type}")
                    
                    if stroke_type == 'forehand':
                        forehand_comparisons = self.forehand_comparator.compare_with_references({
                            'forehand_analysis': overall_analysis,
                            'frame_analyses': frame_analyses
                        })
                        print(f"Generated {len(forehand_comparisons)} forehand comparisons")
                    elif stroke_type == 'backhand':
                        # For now, use the same comparator but mark as backhand
                        # In the future, you might want a separate backhand comparator
                        backhand_comparisons = self.forehand_comparator.compare_with_references({
                            'backhand_analysis': overall_analysis,
                            'frame_analyses': frame_analyses
                        })
                        print(f"Generated {len(backhand_comparisons)} backhand comparisons")
                    else:
                        print(f"Unknown stroke type: {stroke_type}")
                        
                except Exception as e:
                    print(f"Error during stroke comparison: {e}")
                    forehand_comparisons = []
                    backhand_comparisons = []
            
            # Prepare results
            results = {
                'video_info': {
                    'filename': os.path.basename(video_path),
                    'frame_count': frame_count,
                    'fps': fps,
                    'duration': duration
                },
                'overall_analysis': overall_analysis,
                'frame_analyses': frame_analyses,
                'stroke_type': overall_analysis.get('dominant_stroke_type', 'unknown'),
                'forehand_comparisons': forehand_comparisons,
                'backhand_comparisons': backhand_comparisons,
                'processing_timestamp': datetime.utcnow().isoformat(),
                'processing_time': processing_time
            }
            
            print(f"Video processing completed successfully in {processing_time:.2f} seconds")
            return results
            
        except Exception as e:
            processing_time = time.time() - start_time
            print(f"Error during video processing after {processing_time:.2f} seconds: {e}")
            raise
    
    def _detect_stroke_segment(self, frame_analyses: List[Dict], current_frame: int) -> Optional[Dict]:
        """Detect if current frame is part of a stroke segment"""
        if len(frame_analyses) < 10:
            return None
        
        # Look for significant pose changes that indicate stroke motion
        recent_analyses = frame_analyses[-10:]
        
        # Calculate motion indicators
        racket_arm_changes = []
        shoulder_alignment_changes = []
        
        for i in range(1, len(recent_analyses)):
            prev_analysis = recent_analyses[i-1]['analysis']
            curr_analysis = recent_analyses[i]['analysis']
            
            if 'racket_arm_angle' in prev_analysis and 'racket_arm_angle' in curr_analysis:
                change = abs(curr_analysis['racket_arm_angle'] - prev_analysis['racket_arm_angle'])
                racket_arm_changes.append(change)
            
            if 'shoulder_alignment' in prev_analysis and 'shoulder_alignment' in curr_analysis:
                change = abs(curr_analysis['shoulder_alignment'] - prev_analysis['shoulder_alignment'])
                shoulder_alignment_changes.append(change)
        
        # Detect stroke if there's significant motion
        avg_racket_change = np.mean(racket_arm_changes) if racket_arm_changes else 0
        avg_shoulder_change = np.mean(shoulder_alignment_changes) if shoulder_alignment_changes else 0
        
        # Threshold for stroke detection
        if avg_racket_change > 5.0 or avg_shoulder_change > 3.0:
            return {
                'start_frame': max(0, current_frame - 30),
                'end_frame': current_frame,
                'motion_intensity': avg_racket_change + avg_shoulder_change
            }
        
        return None
    
    def _analyze_stroke_segment(self, segment: Dict, pose_sequence: List[Dict]) -> Dict:
        """Analyze a detected stroke segment"""
        start_frame = segment['start_frame']
        end_frame = segment['end_frame']
        
        # Extract pose data for this segment
        segment_poses = []
        for pose in pose_sequence:
            # This is a simplified approach - in practice you'd need frame mapping
            segment_poses.append(pose)
        
        # Classify stroke type
        stroke_classification = self.pose_detector.classify_stroke(segment_poses)
        
        # Calculate stroke metrics
        stroke_metrics = self._calculate_stroke_metrics(segment_poses)
        
        return {
            'segment_info': segment,
            'stroke_classification': stroke_classification,
            'stroke_metrics': stroke_metrics,
            'pose_count': len(segment_poses)
        }
    
    def _calculate_stroke_metrics(self, pose_sequence: List[Dict]) -> Dict:
        """Calculate various metrics for a stroke"""
        if not pose_sequence:
            return {}
        
        metrics = {
            'avg_racket_arm_angle': 0.0,
            'avg_shoulder_alignment': 0.0,
            'avg_stance_width': 0.0,
            'avg_knee_bend': 0.0,
            'motion_smoothness': 0.0,
            'balance_stability': 0.0
        }
        
        racket_angles = []
        shoulder_alignments = []
        stance_widths = []
        knee_bends = []
        balance_centers = []
        
        for pose in pose_sequence:
            if pose and 'landmarks' in pose:
                analysis = self.pose_detector.analyze_stroke_pose(pose)
                
                if analysis['racket_arm_angle'] > 0:
                    racket_angles.append(analysis['racket_arm_angle'])
                
                if analysis['shoulder_alignment'] != 0:
                    shoulder_alignments.append(analysis['shoulder_alignment'])
                
                if analysis['stance_width'] > 0:
                    stance_widths.append(analysis['stance_width'])
                
                if analysis['knee_bend'] > 0:
                    knee_bends.append(analysis['knee_bend'])
                
                balance_centers.append(analysis['balance_center'])
        
        # Calculate averages
        if racket_angles:
            metrics['avg_racket_arm_angle'] = np.mean(racket_angles)
        if shoulder_alignments:
            metrics['avg_shoulder_alignment'] = np.mean(shoulder_alignments)
        if stance_widths:
            metrics['avg_stance_width'] = np.mean(stance_widths)
        if knee_bends:
            metrics['avg_knee_bend'] = np.mean(knee_bends)
        
        # Calculate motion smoothness (variance of angles)
        if len(racket_angles) > 1:
            metrics['motion_smoothness'] = 1.0 / (1.0 + np.var(racket_angles))
        
        # Calculate balance stability
        if balance_centers:
            center_xs = [bc['x'] for bc in balance_centers]
            center_ys = [bc['y'] for bc in balance_centers]
            metrics['balance_stability'] = 1.0 / (1.0 + np.var(center_xs) + np.var(center_ys))
        
        return metrics
    
    def _generate_overall_analysis(self, frame_analyses: List[Dict], processing_time: float) -> Dict:
        """Generate overall analysis summary from frame and stroke analyses"""
        if not frame_analyses:
            return {
                'pose_detection_rate': 0.0,
                'total_strokes_detected': 0,
                'stroke_distribution': {},
                'average_metrics': {},
                'analysis_quality': 0.0,
                'dominant_hand_detection': {}
            }
        
        # Calculate pose detection rate
        total_frames = len(frame_analyses)
        frames_with_pose = sum(1 for fa in frame_analyses if fa.get('pose_data'))
        pose_detection_rate = frames_with_pose / total_frames if total_frames > 0 else 0.0
        
        # Calculate average metrics
        metrics = {
            'racket_arm_angle': [],
            'shoulder_alignment': [],
            'stance_width': [],
            'knee_bend': [],
            'motion_smoothness': [],
            'balance_stability': []
        }
        
        # Track dominant hand and stroke types across frames
        dominant_hand_detections = []
        stroke_type_detections = []
        left_handed_count = 0
        right_handed_count = 0
        
        for frame_analysis in frame_analyses:
            # Check for basic_analysis first (new structure)
            if 'basic_analysis' in frame_analysis and frame_analysis['basic_analysis']:
                analysis = frame_analysis['basic_analysis']
                
                # Collect metrics from basic analysis
                if 'shoulder_alignment' in analysis and analysis['shoulder_alignment'] != 0:
                    metrics['shoulder_alignment'].append(analysis['shoulder_alignment'])
                if 'stance_width' in analysis and analysis['stance_width'] > 0:
                    metrics['stance_width'].append(analysis['stance_width'])
                if 'knee_bend' in analysis and analysis['knee_bend'] > 0:
                    metrics['knee_bend'].append(analysis['knee_bend'])
                
                # Collect arm metrics for both hands (will determine dominant hand later)
                if 'left_arm_angle' in analysis and analysis['left_arm_angle'] > 0:
                    metrics['racket_arm_angle'].append(analysis['left_arm_angle'])
                if 'right_arm_angle' in analysis and analysis['right_arm_angle'] > 0:
                    metrics['racket_arm_angle'].append(analysis['right_arm_angle'])
                
                # Track dominant hand
                if 'dominant_hand' in analysis:
                    dominant_hand_data = analysis['dominant_hand']
                    dominant_hand_detections.append(dominant_hand_data)
                    
                    # Handle both string and dict formats for dominant hand
                    if isinstance(dominant_hand_data, dict) and 'dominant_hand' in dominant_hand_data:
                        if dominant_hand_data['dominant_hand'] == 'left':
                            left_handed_count += 1
                        else:
                            right_handed_count += 1
                    elif isinstance(dominant_hand_data, str):
                        # If dominant_hand_data is just a string like 'left' or 'right'
                        if dominant_hand_data == 'left':
                            left_handed_count += 1
                        else:
                            right_handed_count += 1
                
                # No stroke types tracked in basic analysis - will be determined later with dominant hand context
            # Fallback to old structure if basic_analysis not available
            elif 'analysis' in frame_analysis and frame_analysis['analysis']:
                analysis = frame_analysis['analysis']
                
                # Collect metrics from old structure
                if 'racket_arm_angle' in analysis and analysis['racket_arm_angle'] > 0:
                    metrics['racket_arm_angle'].append(analysis['racket_arm_angle'])
                if 'shoulder_alignment' in analysis and analysis['shoulder_alignment'] != 0:
                    metrics['shoulder_alignment'].append(analysis['shoulder_alignment'])
                if 'stance_width' in analysis and analysis['stance_width'] > 0:
                    metrics['stance_width'].append(analysis['stance_width'])
                if 'knee_bend' in analysis and analysis['knee_bend'] > 0:
                    metrics['knee_bend'].append(analysis['knee_bend'])
                
                # Track dominant hand
                if 'dominant_hand' in analysis:
                    dominant_hand_data = analysis['dominant_hand']
                    dominant_hand_detections.append(dominant_hand_data)
                    
                    # Handle both string and dict formats for dominant hand
                    if isinstance(dominant_hand_data, dict) and 'dominant_hand' in dominant_hand_data:
                        if dominant_hand_data['dominant_hand'] == 'left':
                            left_handed_count += 1
                        else:
                            right_handed_count += 1
                    elif isinstance(dominant_hand_data, str):
                        # If dominant_hand_data is just a string like 'left' or 'right'
                        if dominant_hand_data == 'left':
                            left_handed_count += 1
                        else:
                            right_handed_count += 1
        
        # Calculate average metrics
        average_metrics = {}
        for metric_name, values in metrics.items():
            if values:
                average_metrics[metric_name] = np.mean(values)
            else:
                average_metrics[metric_name] = 0.0
        
        # Determine dominant hand
        total_dominant_hand_detections = left_handed_count + right_handed_count
        if total_dominant_hand_detections > 0:
            left_handed_percentage = left_handed_count / total_dominant_hand_detections
            right_handed_percentage = right_handed_count / total_dominant_hand_detections
            
            if left_handed_percentage > 0.6:
                dominant_hand = 'left'
                dominant_hand_confidence = left_handed_percentage
            elif right_handed_percentage > 0.6:
                dominant_hand = 'right'
                dominant_hand_confidence = right_handed_percentage
            else:
                dominant_hand = 'uncertain'
                dominant_hand_confidence = max(left_handed_percentage, right_handed_percentage)
        else:
            dominant_hand = 'unknown'
            dominant_hand_confidence = 0.0
        
        # Calculate average dominant hand confidence
        avg_dominant_hand_confidence = 0.0
        if dominant_hand_detections:
            confidence_values = []
            for h in dominant_hand_detections:
                if isinstance(h, dict) and 'confidence' in h:
                    confidence_values.append(h['confidence'])
                elif isinstance(h, str):
                    # If it's just a string, assume default confidence
                    confidence_values.append(0.8)
            
            if confidence_values:
                avg_dominant_hand_confidence = np.mean(confidence_values)
        
        # No stroke distribution calculated from basic analysis - will be determined later with dominant hand context
        stroke_distribution = {}
        
        # Determine dominant stroke type from frame analyses
        dominant_stroke_type = self._determine_dominant_stroke_type(frame_analyses)
        
        # No fallback from stroke distribution since we don't calculate it in basic analysis
        
        # If still unknown, use reference video comparison for better detection
        if dominant_stroke_type == 'unknown':
            print(f"DEBUG: Stroke type still unknown, using reference video comparison")
            # Get dominant hand from the analysis
            dominant_hand = 'right'  # Default fallback
            if dominant_hand_detections:
                # Count the most common dominant hand
                hand_counts = {}
                for detection in dominant_hand_detections:
                    hand = detection.get('dominant_hand', 'right')
                    hand_counts[hand] = hand_counts.get(hand, 0) + 1
                
                if hand_counts:
                    dominant_hand = max(hand_counts, key=hand_counts.get)
                    print(f"DEBUG: Using dominant hand {dominant_hand} for improved stroke detection")
            
            # Use improved stroke detection with reference videos
            improved_stroke_type = self._improve_stroke_detection_with_references(frame_analyses, dominant_hand)
            if improved_stroke_type != 'unknown':
                dominant_stroke_type = improved_stroke_type
                print(f"DEBUG: Improved stroke detection determined: {dominant_stroke_type}")
        
        # Determine backhand type if it's a backhand
        backhand_type = None
        if dominant_stroke_type == 'backhand':
            # Look for backhand type in frame analyses
            for frame_analysis in frame_analyses:
                if 'basic_analysis' in frame_analysis and frame_analysis['basic_analysis']:
                    analysis = frame_analysis['basic_analysis']
                    # Check in basic_analysis first, then fallback to direct analysis
                    if 'backhand_type' in analysis:
                        backhand_type = analysis['backhand_type']
                        break
                elif 'detailed_analysis' in frame_analysis and frame_analysis['detailed_analysis']:
                    detailed = frame_analysis['detailed_analysis']
                    # Fallback to old structure
                    if 'basic_analysis' in detailed and 'backhand_type' in detailed['basic_analysis']:
                        backhand_type = detailed['basic_analysis']['backhand_type']
                        break
                    elif 'backhand_type' in detailed:
                        backhand_type = detailed['backhand_type']
                        break
        
        # Calculate analysis quality
        analysis_quality = self._calculate_analysis_quality(frame_analyses, [])
        
        # For tennis videos, we typically have 1 main stroke per video
        # Count as 1 stroke if we have a dominant stroke type, otherwise 0
        total_strokes_detected = 1 if dominant_stroke_type != 'unknown' else 0
        
        # No fallback from stroke distribution since we don't calculate it in basic analysis
        
        return {
            'pose_detection_rate': pose_detection_rate,
            'total_strokes_detected': total_strokes_detected,
            'stroke_distribution': {},  # Empty since we don't calculate it in basic analysis
            'average_metrics': average_metrics,
            'analysis_quality': analysis_quality,
            'dominant_hand_detection': {
                'dominant_hand': dominant_hand,
                'confidence': dominant_hand_confidence,
                'average_confidence': avg_dominant_hand_confidence
            },
            'dominant_stroke_type': dominant_stroke_type,
            'backhand_type': backhand_type,
            'processing_time': processing_time
        }
    
    def _calculate_stroke_distribution(self, stroke_analyses: List[Dict]) -> Dict:
        """Calculate the distribution of different stroke types"""
        stroke_types = {}
        total_strokes = len(stroke_analyses)
        
        for stroke in stroke_analyses:
            if 'stroke_classification' in stroke:
                stroke_type = stroke['stroke_classification'].get('stroke_type', 'unknown')
                stroke_types[stroke_type] = stroke_types.get(stroke_type, 0) + 1
        
        # Convert to percentages
        stroke_distribution = {}
        for stroke_type, count in stroke_types.items():
            stroke_distribution[stroke_type] = {
                'count': count,
                'percentage': (count / total_strokes * 100) if total_strokes > 0 else 0
            }
        
        return stroke_distribution
    
    def _calculate_analysis_quality(self, frame_analyses: List[Dict], stroke_analyses: List[Dict]) -> float:
        """Calculate overall quality score of the analysis"""
        quality_score = 0.0
        
        # Pose detection rate contribution
        pose_rate = sum(1 for fa in frame_analyses if fa.get('pose_data')) / len(frame_analyses) if frame_analyses else 0
        quality_score += pose_rate * 0.4
        
        # Stroke detection contribution
        if stroke_analyses:
            try:
                avg_confidence = np.mean([stroke.get('stroke_classification', {}).get('confidence', 0) for stroke in stroke_analyses])
                quality_score += avg_confidence * 0.3
            except (KeyError, TypeError):
                quality_score += 0.0
        
        # Motion smoothness contribution
        if stroke_analyses:
            try:
                avg_smoothness = np.mean([stroke.get('stroke_metrics', {}).get('motion_smoothness', 0) for stroke in stroke_analyses])
                quality_score += avg_smoothness * 0.3
            except (KeyError, TypeError):
                quality_score += 0.0
        
        return min(1.0, quality_score)
    
    def save_analysis_results(self, results: Dict, filename: str) -> str:
        """Save analysis results to JSON file"""
        results_path = os.path.join(self.results_folder, f"{filename}_analysis.json")
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        return results_path
    
    def cleanup_upload(self, video_path: str):
        """Clean up uploaded video file after processing"""
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
                print(f"Cleaned up: {video_path}")
        except Exception as e:
            print(f"Error cleaning up {video_path}: {e}") 

    def _determine_dominant_stroke_type(self, frame_analyses: List[Dict]) -> str:
        """Determine the dominant stroke type from frame analyses"""
        if not frame_analyses:
            print("DEBUG: No frame analyses provided for stroke type determination")
            return 'unknown'
        
        print(f"DEBUG: Determining stroke type from {len(frame_analyses)} frame analyses")
        
        stroke_counts = {'forehand': 0, 'backhand': 0, 'serve': 0, 'volley': 0, 'unknown': 0}
        stroke_confidences = {'forehand': [], 'backhand': [], 'serve': [], 'volley': [], 'unknown': []}
        
        for i, frame_analysis in enumerate(frame_analyses):
            print(f"DEBUG: Analyzing frame {i}: {frame_analysis.keys()}")
            
            # Check for basic_analysis first (new structure)
            if 'basic_analysis' in frame_analysis:
                basic = frame_analysis['basic_analysis']
                print(f"DEBUG: Frame {i} has basic_analysis: {basic.keys() if basic else 'None'}")
                
                # Basic analysis doesn't have stroke type - it's calculated later with dominant hand context
                print(f"DEBUG: Frame {i} basic analysis - no stroke type yet (will be determined later)")
                
            # Fallback to old structure if basic_analysis not available
            elif 'detailed_analysis' in frame_analysis:
                detailed = frame_analysis['detailed_analysis']
                print(f"DEBUG: Frame {i} has detailed_analysis: {detailed.keys() if detailed else 'None'}")
                
                if 'basic_analysis' in detailed:
                    basic = detailed['basic_analysis']
                    stroke_type = basic.get('stroke_type', 'unknown')
                    stroke_confidence = basic.get('stroke_confidence', 0.0)
                    
                    print(f"DEBUG: Frame {i} basic analysis from detailed - stroke_type: {stroke_type}, confidence: {stroke_confidence}")
                    
                    if stroke_type in stroke_counts:
                        stroke_counts[stroke_type] += 1
                        if stroke_confidence > 0.0:
                            stroke_confidences[stroke_type].append(stroke_confidence)
                else:
                    print(f"DEBUG: Frame {i} no basic_analysis in detailed_analysis")
                    # If no basic_analysis, try to get stroke type from pose_data
                    if 'pose_data' in frame_analysis:
                        pose_data = frame_analysis['pose_data']
                        if pose_data and 'landmarks' in pose_data:
                            print(f"DEBUG: Frame {i} analyzing pose_data directly")
                            # Analyze pose to determine stroke type
                            analysis = self.pose_detector.analyze_stroke_pose(pose_data)
                            stroke_type = analysis.get('stroke_type', 'unknown')
                            stroke_confidence = analysis.get('stroke_confidence', 0.0)
                            
                            print(f"DEBUG: Frame {i} direct pose analysis - stroke_type: {stroke_type}, confidence: {stroke_confidence}")
                            
                            if stroke_type in stroke_counts:
                                stroke_counts[stroke_type] += 1
                                if stroke_confidence > 0.0:
                                    stroke_confidences[stroke_type].append(stroke_confidence)
        
        print(f"DEBUG: Final stroke counts: {stroke_counts}")
        print(f"DEBUG: Final stroke confidences: {stroke_confidences}")
        
        # Calculate weighted scores based on both count and confidence
        stroke_scores = {}
        for stroke_type, count in stroke_counts.items():
            if count > 0:
                avg_confidence = np.mean(stroke_confidences[stroke_type]) if stroke_confidences[stroke_type] else 0.0
                # Weight by both count and confidence
                stroke_scores[stroke_type] = count * (0.7 + 0.3 * avg_confidence)
                print(f"DEBUG: Stroke type {stroke_type}: count={count}, avg_confidence={avg_confidence}, score={stroke_scores[stroke_type]}")
            else:
                stroke_scores[stroke_type] = 0.0
                print(f"DEBUG: Stroke type {stroke_type}: count=0, score=0")
        
        print(f"DEBUG: Final stroke scores: {stroke_scores}")
        
        # Return the stroke type with highest weighted score
        if any(score > 0 for score in stroke_scores.values()):
            dominant_stroke = max(stroke_scores, key=stroke_scores.get)
            print(f"DEBUG: Selected dominant stroke: {dominant_stroke}")
            return dominant_stroke
        else:
            # If no stroke scores, this means we're using the new basic analysis structure
            # which doesn't have stroke types yet - they'll be determined later with dominant hand context
            print(f"DEBUG: No valid stroke scores found - using new basic analysis structure")
            print(f"DEBUG: Stroke types will be determined later with dominant hand context")
            return 'unknown'
    
    def _get_analysis_from_frame(self, frame_analysis: Dict) -> Optional[Dict]:
        """Helper method to extract analysis data from frame analysis"""
        if 'detailed_analysis' in frame_analysis and frame_analysis['detailed_analysis']:
            detailed = frame_analysis['detailed_analysis']
            if 'basic_analysis' in detailed:
                return detailed['basic_analysis']
        elif 'analysis' in frame_analysis and frame_analysis['analysis']:
            return frame_analysis['analysis']
        return None
    
    def _improve_stroke_detection_with_references(self, frame_analyses: List[Dict], dominant_hand: str) -> str:
        """Use reference videos to improve stroke type detection, especially for left-handed players"""
        if not frame_analyses:
            return 'unknown'
        
        # Get a sample of frames to analyze
        sample_frames = frame_analyses[:10] if len(frame_analyses) > 10 else frame_analyses
        
        # Analyze the pose patterns to determine stroke type
        forehand_indicators = 0
        backhand_indicators = 0
        
        for frame_analysis in sample_frames:
            if 'pose_data' in frame_analysis and frame_analysis['pose_data']:
                pose_data = frame_analysis['pose_data']
                if 'landmarks' in pose_data:
                    landmarks = pose_data['landmarks']
                    
                    # Use the pose detector's stroke type detection
                    analysis = self.pose_detector.analyze_stroke_pose(pose_data)
                    stroke_type = analysis.get('stroke_type', 'unknown')
                    
                    if stroke_type == 'forehand':
                        forehand_indicators += 1
                    elif stroke_type == 'backhand':
                        backhand_indicators += 1
        
        # If we have clear indicators, use them
        if forehand_indicators > backhand_indicators and forehand_indicators > 0:
            return 'forehand'
        elif backhand_indicators > forehand_indicators and backhand_indicators > 0:
            return 'backhand'
        
        # If still uncertain, use reference video comparison
        try:
            # Get reference videos for comparison
            reference_videos = self.forehand_comparator.get_reference_videos()
            if reference_videos:
                # For now, use a simple heuristic based on dominant hand
                # In a full implementation, you'd compare with actual reference videos
                if dominant_hand == 'left':
                    # Left-handed players often have different stroke patterns
                    # Check if the pose suggests backhand (racket on right side for left-handed)
                    return self._detect_stroke_from_pose_patterns(frame_analyses, 'left')
                else:
                    return self._detect_stroke_from_pose_patterns(frame_analyses, 'right')
        except Exception as e:
            print(f"Error using reference videos for stroke detection: {e}")
        
        return 'unknown'
    
    def _detect_stroke_from_pose_patterns(self, frame_analyses: List[Dict], dominant_hand: str) -> str:
        """Detect stroke type from pose patterns, considering dominant hand"""
        if not frame_analyses:
            return 'unknown'
        
        # Get a sample frame for analysis
        sample_frame = frame_analyses[0]
        if 'pose_data' not in sample_frame or not sample_frame['pose_data']:
            return 'unknown'
        
        landmarks = sample_frame['pose_data']['landmarks']
        
        # Create landmark mapping
        landmark_map = {}
        for i, landmark in enumerate(landmarks):
            if landmark:
                if i == 11: landmark_map['left_shoulder'] = landmark
                elif i == 12: landmark_map['right_shoulder'] = landmark
                elif i == 15: landmark_map['left_wrist'] = landmark
                elif i == 16: landmark_map['right_wrist'] = landmark
        
        if not all(key in landmark_map for key in ['left_shoulder', 'right_shoulder', 'left_wrist', 'right_wrist']):
            return 'unknown'
        
        # Determine which side the racket is on
        if dominant_hand == 'right':
            racket_wrist = landmark_map['right_wrist']
            opposite_shoulder = landmark_map['left_shoulder']
        else:  # left-handed
            racket_wrist = landmark_map['left_wrist']
            opposite_shoulder = landmark_map['right_shoulder']
        
        # Calculate horizontal distance
        horizontal_distance = racket_wrist['x'] - opposite_shoulder['x']
        
        print(f"DEBUG: Pose pattern analysis - dominant_hand: {dominant_hand}, horizontal_distance: {horizontal_distance:.3f}")
        print(f"DEBUG: Racket wrist: ({racket_wrist['x']:.3f}, {racket_wrist['y']:.3f})")
        print(f"DEBUG: Opposite shoulder: ({opposite_shoulder['x']:.3f}, {opposite_shoulder['y']:.3f})")
        
        # For right-handed: positive = forehand (racket on right), negative = backhand (racket on left)
        # For left-handed: negative = forehand (racket on left), positive = backhand (racket on right)
        if dominant_hand == 'right':
            if horizontal_distance > 0.1:
                print(f"DEBUG: Right-handed forehand detected from pose pattern")
                return 'forehand'
            elif horizontal_distance < -0.1:
                print(f"DEBUG: Right-handed backhand detected from pose pattern")
                return 'backhand'
        else:  # left-handed
            if horizontal_distance < -0.1:
                print(f"DEBUG: Left-handed forehand detected from pose pattern")
                return 'forehand'
            elif horizontal_distance > 0.1:
                print(f"DEBUG: Left-handed backhand detected from pose pattern")
                return 'backhand'
        
        print(f"DEBUG: Stroke type uncertain from pose pattern (distance: {horizontal_distance:.3f})")
        return 'unknown' 