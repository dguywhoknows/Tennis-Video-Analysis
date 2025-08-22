import cv2
import os
import numpy as np
from typing import List, Dict, Tuple, Optional
import json
from datetime import datetime
from app.pose_detector import TennisPoseDetector

class ForehandVideoComparator:
    """Compare uploaded forehand videos with reference videos"""
    
    def __init__(self, reference_folder: str):
        self.reference_folder = reference_folder
        self.pose_detector = TennisPoseDetector()
        
        # Ensure reference folder exists
        os.makedirs(reference_folder, exist_ok=True)
    
    def get_reference_videos(self) -> List[Dict]:
        """Get list of reference videos with metadata"""
        reference_videos = []
        
        if not os.path.exists(self.reference_folder):
            return reference_videos
        
        for filename in os.listdir(self.reference_folder):
            if filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                file_path = os.path.join(self.reference_folder, filename)
                
                # Extract timestamp from filename
                timestamp = self._extract_timestamp_from_filename(filename)
                
                # Get video properties
                video_info = self._get_video_info(file_path)
                
                reference_videos.append({
                    'filename': filename,
                    'file_path': file_path,
                    'timestamp': timestamp,
                    'video_info': video_info,
                    'analysis': None  # Will be populated when needed
                })
        
        # Sort by timestamp (earliest first)
        reference_videos.sort(key=lambda x: x['timestamp'] if x['timestamp'] else datetime.min)
        
        return reference_videos
    
    def _extract_timestamp_from_filename(self, filename: str) -> Optional[datetime]:
        """Extract timestamp from filename like 'Screen Recording 2025-08-13 113422.mp4'"""
        try:
            # Look for date pattern YYYY-MM-DD or YYYY_MM_DD
            import re
            
            # Try different date patterns
            patterns = [
                r'(\d{4})-(\d{1,2})-(\d{1,2})',  # 2025-08-13
                r'(\d{4})_(\d{1,2})_(\d{1,2})',  # 2025_08_13
                r'(\d{4})\.(\d{1,2})\.(\d{1,2})',  # 2025.08.13
            ]
            
            for pattern in patterns:
                match = re.search(pattern, filename)
                if match:
                    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
                    
                    # Try to extract time if available
                    time_match = re.search(r'(\d{1,2})(\d{2})(\d{2})', filename)
                    if time_match:
                        hour, minute, second = int(time_match.group(1)), int(time_match.group(2)), int(time_match.group(3))
                        return datetime(year, month, day, hour, minute, second)
                    else:
                        return datetime(year, month, day)
            
            return None
        except Exception:
            return None
    
    def _get_video_info(self, video_path: str) -> Dict:
        """Get basic video information"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return {}
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            
            cap.release()
            
            return {
                'fps': fps,
                'frame_count': frame_count,
                'duration': duration
            }
        except Exception:
            return {}
    
    def analyze_forehand_video(self, video_path: str) -> Dict:
        """Analyze a forehand video and extract key metrics"""
        print(f"Analyzing forehand video: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        
        # Process frames for forehand analysis
        pose_sequence = []
        frame_analyses = []
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every 3rd frame to reduce computation
            if frame_idx % 3 == 0:
                # Detect pose in frame
                pose_data = self.pose_detector.detect_pose(frame)
                
                if pose_data:
                    # Analyze pose for forehand characteristics
                    analysis = self.pose_detector.analyze_stroke_pose(pose_data)
                    
                    frame_analysis = {
                        'frame_idx': frame_idx,
                        'timestamp': frame_idx / fps,
                        'pose_data': pose_data,
                        'analysis': analysis
                    }
                    
                    pose_sequence.append(pose_data)
                    frame_analyses.append(frame_analysis)
            
            frame_idx += 1
            
            # Progress indicator
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx}/{frame_count} frames")
        
        cap.release()
        
        # Generate forehand-specific analysis
        forehand_analysis = self._analyze_forehand_technique(frame_analyses)
        
        return {
            'video_info': {
                'filename': os.path.basename(video_path),
                'frame_count': frame_count,
                'fps': fps,
                'duration': duration
            },
            'forehand_analysis': forehand_analysis,
            'frame_analyses': frame_analyses[:50],  # Limit storage
            'processing_timestamp': datetime.utcnow().isoformat()
        }
    
    def _analyze_forehand_technique(self, frame_analyses: List[Dict]) -> Dict:
        """Analyze forehand-specific technique metrics"""
        if not frame_analyses:
            return {}
        
        # Extract key forehand metrics
        metrics = {
            'racket_arm_angles': [],
            'shoulder_alignments': [],
            'stance_widths': [],
            'knee_bends': [],
            'dominant_hand_detections': [],
            'motion_smoothness': 0.0,
            'balance_stability': 0.0
        }
        
        # Collect metrics from frames
        for frame_analysis in frame_analyses:
            if 'analysis' in frame_analysis and frame_analysis['analysis']:
                analysis = frame_analysis['analysis']
                
                if 'racket_arm_angle' in analysis:
                    metrics['racket_arm_angles'].append(analysis['racket_arm_angle'])
                if 'shoulder_alignment' in analysis:
                    metrics['shoulder_alignments'].append(analysis['shoulder_alignment'])
                if 'stance_width' in analysis:
                    metrics['stance_widths'].append(analysis['stance_width'])
                if 'knee_bend' in analysis:
                    metrics['knee_bends'].append(analysis['knee_bend'])
                if 'dominant_hand' in analysis:
                    metrics['dominant_hand_detections'].append(analysis['dominant_hand'])
        
        # Calculate averages and statistics
        forehand_summary = {
            'avg_racket_arm_angle': np.mean(metrics['racket_arm_angles']) if metrics['racket_arm_angles'] else 0.0,
            'avg_shoulder_alignment': np.mean(metrics['shoulder_alignments']) if metrics['shoulder_alignments'] else 0.0,
            'avg_stance_width': np.mean(metrics['stance_widths']) if metrics['stance_widths'] else 0.0,
            'avg_knee_bend': np.mean(metrics['knee_bends']) if metrics['knee_bends'] else 0.0,
            'dominant_hand': self._determine_dominant_hand(metrics['dominant_hand_detections']),
            'motion_smoothness': self._calculate_motion_smoothness(metrics['racket_arm_angles']),
            'balance_stability': self._calculate_balance_stability(frame_analyses),
            'total_frames_analyzed': len(frame_analyses)
        }
        
        return forehand_summary
    
    def _determine_dominant_hand(self, dominant_hand_detections: List[Dict]) -> str:
        """Determine the dominant hand from frame analysis"""
        if not dominant_hand_detections:
            return 'unknown'
        
        left_count = sum(1 for h in dominant_hand_detections if h.get('dominant_hand') == 'left')
        right_count = sum(1 for h in dominant_hand_detections if h.get('dominant_hand') == 'right')
        
        total = len(dominant_hand_detections)
        if left_count / total > 0.6:
            return 'left'
        elif right_count / total > 0.6:
            return 'right'
        else:
            return 'uncertain'
    
    def _calculate_motion_smoothness(self, angles: List[float]) -> float:
        """Calculate motion smoothness based on angle consistency"""
        if len(angles) < 2:
            return 0.0
        
        # Calculate variance in angles (lower variance = smoother motion)
        variance = np.var(angles)
        smoothness = max(0.0, 1.0 / (1.0 + variance / 100.0))
        return smoothness
    
    def _calculate_balance_stability(self, frame_analyses: List[Dict]) -> float:
        """Calculate balance stability from frame analysis"""
        if len(frame_analyses) < 2:
            return 0.0
        
        # Simplified balance calculation
        balance_changes = []
        for i in range(1, len(frame_analyses)):
            if (frame_analyses[i].get('analysis') and 
                frame_analyses[i-1].get('analysis')):
                prev_analysis = frame_analyses[i-1]['analysis']
                curr_analysis = frame_analyses[i]['analysis']
                
                if ('balance_center' in prev_analysis and 
                    'balance_center' in curr_analysis):
                    prev_center = prev_analysis['balance_center']
                    curr_center = curr_analysis['balance_center']
                    
                    if isinstance(prev_center, dict) and isinstance(curr_center, dict):
                        change = np.sqrt((curr_center['x'] - prev_center['x'])**2 + 
                                       (curr_center['y'] - prev_center['y'])**2)
                        balance_changes.append(change)
        
        if balance_changes:
            avg_change = np.mean(balance_changes)
            stability = max(0.0, 1.0 - (avg_change * 10))
            return stability
        
        return 0.0
    
    def compare_with_references(self, uploaded_analysis: Dict) -> List[Dict]:
        """Compare uploaded forehand with all reference videos"""
        print("Comparing uploaded forehand with reference videos...")
        
        # Get reference videos
        reference_videos = self.get_reference_videos()
        if not reference_videos:
            return []
        
        comparisons = []
        
        for ref_video in reference_videos:
            print(f"Analyzing reference video: {ref_video['filename']}")
            
            # Analyze reference video if not already analyzed
            if ref_video['analysis'] is None:
                try:
                    ref_video['analysis'] = self.analyze_forehand_video(ref_video['file_path'])
                except Exception as e:
                    print(f"Error analyzing reference video {ref_video['filename']}: {e}")
                    continue
            
            # Compare techniques
            comparison = self._compare_forehand_techniques(
                uploaded_analysis, 
                ref_video['analysis'], 
                ref_video
            )
            
            comparisons.append(comparison)
        
        # Sort comparisons by similarity score (highest first)
        comparisons.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return comparisons
    
    def _compare_forehand_techniques(self, uploaded: Dict, reference: Dict, ref_video: Dict) -> Dict:
        """Compare two forehand techniques and calculate similarity"""
        uploaded_metrics = uploaded.get('forehand_analysis', {})
        reference_metrics = reference.get('forehand_analysis', {})
        
        # Calculate similarity scores for each metric
        similarities = {}
        
        # Racket arm angle similarity (closer angles = higher similarity)
        if 'avg_racket_arm_angle' in uploaded_metrics and 'avg_racket_arm_angle' in reference_metrics:
            angle_diff = abs(uploaded_metrics['avg_racket_arm_angle'] - reference_metrics['avg_racket_arm_angle'])
            similarities['racket_arm_angle'] = max(0.0, 1.0 - (angle_diff / 90.0))  # Normalize to 0-1
        
        # Shoulder alignment similarity
        if 'avg_shoulder_alignment' in uploaded_metrics and 'avg_shoulder_alignment' in reference_metrics:
            alignment_diff = abs(uploaded_metrics['avg_shoulder_alignment'] - reference_metrics['avg_shoulder_alignment'])
            similarities['shoulder_alignment'] = max(0.0, 1.0 - (alignment_diff / 45.0))
        
        # Stance width similarity
        if 'avg_stance_width' in uploaded_metrics and 'avg_stance_width' in reference_metrics:
            stance_diff = abs(uploaded_metrics['avg_stance_width'] - reference_metrics['avg_stance_width'])
            similarities['stance_width'] = max(0.0, 1.0 - (stance_diff / 0.5))
        
        # Knee bend similarity
        if 'avg_knee_bend' in uploaded_metrics and 'avg_knee_bend' in reference_metrics:
            knee_diff = abs(uploaded_metrics['avg_knee_bend'] - reference_metrics['avg_knee_bend'])
            similarities['knee_bend'] = max(0.0, 1.0 - (knee_diff / 90.0))
        
        # Motion smoothness similarity
        if 'motion_smoothness' in uploaded_metrics and 'motion_smoothness' in reference_metrics:
            smoothness_diff = abs(uploaded_metrics['motion_smoothness'] - reference_metrics['motion_smoothness'])
            similarities['motion_smoothness'] = max(0.0, 1.0 - smoothness_diff)
        
        # Balance stability similarity
        if 'balance_stability' in uploaded_metrics and 'balance_stability' in reference_metrics:
            balance_diff = abs(uploaded_metrics['balance_stability'] - reference_metrics['balance_stability'])
            similarities['balance_stability'] = max(0.0, 1.0 - balance_diff)
        
        # Dominant hand compatibility
        dominant_hand_compatibility = 1.0
        if ('dominant_hand' in uploaded_metrics and 
            'dominant_hand' in reference_metrics):
            uploaded_hand = uploaded_metrics['dominant_hand']
            reference_hand = reference_metrics['dominant_hand']
            
            if uploaded_hand == reference_hand:
                dominant_hand_compatibility = 1.0
            elif uploaded_hand == 'uncertain' or reference_hand == 'uncertain':
                dominant_hand_compatibility = 0.5
            else:
                dominant_hand_compatibility = 0.0  # Different dominant hand
        
        similarities['dominant_hand_compatibility'] = dominant_hand_compatibility
        
        # Calculate overall similarity score
        if similarities:
            overall_similarity = np.mean(list(similarities.values()))
        else:
            overall_similarity = 0.0
        
        # Generate recommendations based on differences
        recommendations = self._generate_forehand_recommendations(uploaded_metrics, reference_metrics)
        
        return {
            'reference_video': ref_video['filename'],
            'reference_timestamp': ref_video['timestamp'].isoformat() if ref_video['timestamp'] else 'Unknown',
            'similarity_score': overall_similarity,
            'metric_similarities': similarities,
            'recommendations': recommendations,
            'comparison_details': {
                'uploaded_metrics': uploaded_metrics,
                'reference_metrics': reference_metrics
            }
        }
    
    def _generate_forehand_recommendations(self, uploaded: Dict, reference: Dict) -> List[str]:
        """Generate specific recommendations based on technique differences"""
        recommendations = []
        
        # Racket arm angle recommendations
        if 'avg_racket_arm_angle' in uploaded and 'avg_racket_arm_angle' in reference:
            uploaded_angle = uploaded['avg_racket_arm_angle']
            reference_angle = reference['avg_racket_arm_angle']
            
            if uploaded_angle < reference_angle - 15:
                recommendations.append("Extend your racket arm more during the forehand")
            elif uploaded_angle > reference_angle + 15:
                recommendations.append("Keep your racket arm closer to your body")
        
        # Shoulder alignment recommendations
        if 'avg_shoulder_alignment' in uploaded and 'avg_shoulder_alignment' in reference:
            uploaded_align = uploaded['avg_shoulder_alignment']
            reference_align = reference['avg_shoulder_alignment']
            
            if abs(uploaded_align) < abs(reference_align) - 10:
                recommendations.append("Rotate your shoulders more during the stroke")
            elif abs(uploaded_align) > abs(reference_align) + 10:
                recommendations.append("Reduce excessive shoulder rotation")
        
        # Stance width recommendations
        if 'avg_stance_width' in uploaded and 'avg_stance_width' in reference:
            uploaded_stance = uploaded['avg_stance_width']
            reference_stance = reference['avg_stance_width']
            
            if uploaded_stance < reference_stance - 0.1:
                recommendations.append("Widen your stance for better balance")
            elif uploaded_stance > reference_stance + 0.1:
                recommendations.append("Narrow your stance slightly")
        
        # Knee bend recommendations
        if 'avg_knee_bend' in uploaded and 'avg_knee_bend' in reference:
            uploaded_knee = uploaded['avg_knee_bend']
            reference_knee = reference['avg_knee_bend']
            
            if uploaded_knee > reference_knee + 15:
                recommendations.append("Bend your knees more for better power")
            elif uploaded_knee < reference_knee - 15:
                recommendations.append("Reduce excessive knee bend")
        
        # Motion smoothness recommendations
        if 'motion_smoothness' in uploaded and 'motion_smoothness' in reference:
            uploaded_smooth = uploaded['motion_smoothness']
            reference_smooth = reference['motion_smoothness']
            
            if uploaded_smooth < reference_smooth - 0.2:
                recommendations.append("Focus on smoother, more fluid motion")
        
        # Balance stability recommendations
        if 'balance_stability' in uploaded and 'balance_stability' in reference:
            uploaded_balance = uploaded['balance_stability']
            reference_balance = reference['balance_stability']
            
            if uploaded_balance < reference_balance - 0.2:
                recommendations.append("Work on maintaining better balance throughout the stroke")
        
        # Default recommendations if none specific
        if not recommendations:
            recommendations.append("Your technique is very similar to the reference")
            recommendations.append("Focus on maintaining consistency")
        
        return recommendations
