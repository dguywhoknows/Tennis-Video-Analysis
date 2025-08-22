import cv2
import numpy as np
import os
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import json

class TennisVisualOverlay:
    """Generate visual overlays for tennis video analysis"""
    
    def __init__(self):
        self.colors = {
            'red': (0, 0, 255),      # BGR format
            'green': (0, 255, 0),
            'yellow': (0, 255, 255),
            'blue': (255, 0, 0),
            'white': (255, 255, 255),
            'black': (0, 0, 0)
        }
        
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.font_thickness = 2
        self.line_thickness = 2
    
    def create_overlay_video(self, video_path: str, frame_analyses: List[Dict], 
                           output_path: str, dominant_hand: str = 'right') -> str:
        """Create a video with visual overlays showing analysis markers"""
        print(f"Creating overlay video: {video_path}")
        
        # Open source video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Create frame analysis lookup
        frame_analysis_lookup = {fa['frame_idx']: fa for fa in frame_analyses}
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Add overlays if frame has analysis
            if frame_idx in frame_analysis_lookup:
                frame_analysis = frame_analysis_lookup[frame_idx]
                frame = self._add_frame_overlays(frame, frame_analysis, dominant_hand)
            
            # Write frame
            out.write(frame)
            frame_idx += 1
            
            # Progress indicator
            if frame_idx % 100 == 0:
                print(f"Processed overlay frame {frame_idx}/{frame_count}")
        
        # Cleanup
        cap.release()
        out.release()
        
        print(f"Overlay video created: {output_path}")
        return output_path
    
    def _add_frame_overlays(self, frame: np.ndarray, frame_analysis: Dict, 
                           dominant_hand: str) -> np.ndarray:
        """Add visual overlays to a single frame"""
        if 'detailed_analysis' not in frame_analysis:
            return frame
        
        detailed = frame_analysis['detailed_analysis']
        visual_markers = detailed.get('visual_markers', {})
        
        # Add body part markers
        frame = self._add_body_markers(frame, visual_markers, dominant_hand)
        
        # Add swing phase indicator
        frame = self._add_swing_phase_indicator(frame, detailed.get('swing_phase', 'unknown'))
        
        # Add timestamp
        frame = self._add_timestamp(frame, frame_analysis.get('timestamp', 0))
        
        return frame
    
    def _add_body_markers(self, frame: np.ndarray, visual_markers: Dict, 
                          dominant_hand: str) -> np.ndarray:
        """Add colored dots and labels for body parts"""
        height, width = frame.shape[:2]
        
        for body_part, marker_data in visual_markers.items():
            if not marker_data or 'color' not in marker_data:
                continue
            
            color_name = marker_data['color']
            position = marker_data.get('position')
            reason = marker_data.get('reason', '')
            
            if not position:
                continue
            
            # Convert normalized coordinates to pixel coordinates
            if isinstance(position, dict):
                x = int(position['x'] * width)
                y = int(position['y'] * height)
            else:
                # Handle single coordinate (like center_y)
                x = int(0.5 * width)  # Center horizontally
                y = int(position * height)
            
            # Draw colored circle
            color = self.colors.get(color_name, self.colors['white'])
            cv2.circle(frame, (x, y), 8, color, -1)
            
            # Draw white border
            cv2.circle(frame, (x, y), 8, self.colors['white'], 2)
            
            # Add body part label
            label = body_part.replace('_', ' ').title()
            label_x = x + 15
            label_y = y - 15
            
            # Ensure label is within frame bounds
            label_x = max(10, min(label_x, width - 100))
            label_y = max(20, min(label_y, height - 10))
            
            # Draw label background
            (label_width, label_height), _ = cv2.getTextSize(label, self.font, self.font_scale, self.font_thickness)
            cv2.rectangle(frame, 
                         (label_x - 5, label_y - label_height - 5),
                         (label_x + label_width + 5, label_y + 5),
                         self.colors['black'], -1)
            
            # Draw label text
            cv2.putText(frame, label, (label_x, label_y), 
                       self.font, self.font_scale, self.colors['white'], 
                       self.font_thickness)
        
        return frame
    
    def _add_swing_phase_indicator(self, frame: np.ndarray, swing_phase: str) -> np.ndarray:
        """Add swing phase indicator to the top of the frame"""
        height, width = frame.shape[:2]
        
        # Create phase indicator background
        phase_text = f"Phase: {swing_phase.replace('_', ' ').title()}"
        (text_width, text_height), _ = cv2.getTextSize(phase_text, self.font, self.font_scale, self.font_thickness)
        
        # Background rectangle
        cv2.rectangle(frame, 
                     (10, 10),
                     (text_width + 20, text_height + 20),
                     self.colors['black'], -1)
        
        # Phase text
        cv2.putText(frame, phase_text, (15, 15 + text_height), 
                   self.font, self.font_scale, self.colors['white'], 
                   self.font_thickness)
        
        return frame
    
    def _add_timestamp(self, frame: np.ndarray, timestamp: float) -> np.ndarray:
        """Add timestamp to the bottom of the frame"""
        height, width = frame.shape[:2]
        
        # Format timestamp
        minutes = int(timestamp // 60)
        seconds = int(timestamp % 60)
        time_text = f"{minutes:02d}:{seconds:02d}"
        
        (text_width, text_height), _ = cv2.getTextSize(time_text, self.font, self.font_scale, self.font_thickness)
        
        # Position at bottom right
        x = width - text_width - 20
        y = height - 20
        
        # Background rectangle
        cv2.rectangle(frame, 
                     (x - 10, y - text_height - 10),
                     (x + text_width + 10, y + 10),
                     self.colors['black'], -1)
        
        # Timestamp text
        cv2.putText(frame, time_text, (x, y), 
                   self.font, self.font_scale, self.colors['white'], 
                   self.font_thickness)
        
        return frame
    
    def generate_articulation_text(self, frame_analysis: Dict, dominant_hand: str) -> str:
        """Generate detailed textual articulation of body movements for a frame"""
        if 'detailed_analysis' not in frame_analysis:
            return "No detailed analysis available for this frame."
        
        detailed = frame_analysis['detailed_analysis']
        body_articulation = detailed.get('body_articulation', {})
        swing_phase = detailed.get('swing_phase', 'unknown')
        
        articulation_text = f"Frame Analysis - {swing_phase.replace('_', ' ').title()} Phase\n"
        articulation_text += "=" * 50 + "\n\n"
        
        # Head position
        head = body_articulation.get('head_position', {})
        if head:
            articulation_text += f"HEAD POSITION:\n"
            articulation_text += f"  Status: {head.get('status', 'unknown').replace('_', ' ').title()}\n"
            articulation_text += f"  Details: {head.get('details', 'No details available')}\n"
            if 'tilt_angle' in head:
                articulation_text += f"  Tilt Angle: {head['tilt_angle']:.3f}\n"
            articulation_text += "\n"
        
        # Shoulder rotation
        shoulders = body_articulation.get('shoulder_rotation', {})
        if shoulders:
            articulation_text += f"SHOULDER ROTATION:\n"
            articulation_text += f"  Status: {shoulders.get('status', 'unknown').replace('_', ' ').title()}\n"
            articulation_text += f"  Details: {shoulders.get('details', 'No details available')}\n"
            if 'rotation_angle' in shoulders:
                articulation_text += f"  Rotation Angle: {shoulders['rotation_angle']:.3f}\n"
            articulation_text += "\n"
        
        # Arm movements
        arms = body_articulation.get('arm_movements', {})
        if arms:
            articulation_text += f"ARM MOVEMENTS ({dominant_hand.upper()} ARM):\n"
            articulation_text += f"  Status: {arms.get('status', 'unknown').replace('_', ' ').title()}\n"
            articulation_text += f"  Details: {arms.get('details', 'No details available')}\n"
            if 'extension' in arms:
                articulation_text += f"  Current Extension: {arms['extension']:.3f}\n"
            if 'ideal_extension' in arms:
                articulation_text += f"  Ideal Extension: {arms['ideal_extension']:.3f}\n"
            articulation_text += "\n"
        
        # Torso position
        torso = body_articulation.get('torso_position', {})
        if torso:
            articulation_text += f"TORSO POSITION:\n"
            articulation_text += f"  Status: {torso.get('status', 'unknown').replace('_', ' ').title()}\n"
            articulation_text += f"  Details: {torso.get('details', 'No details available')}\n"
            if 'lean_angle' in torso:
                articulation_text += f"  Lean Angle: {torso['lean_angle']:.3f}\n"
            articulation_text += "\n"
        
        # Hip movement
        hips = body_articulation.get('hip_movement', {})
        if hips:
            articulation_text += f"HIP POSITIONING:\n"
            articulation_text += f"  Status: {hips.get('status', 'unknown').replace('_', ' ').title()}\n"
            articulation_text += f"  Details: {hips.get('details', 'No details available')}\n"
            if 'hip_width' in hips:
                articulation_text += f"  Current Width: {hips['hip_width']:.3f}\n"
            if 'ideal_width' in hips:
                articulation_text += f"  Ideal Width: {hips['ideal_width']:.3f}\n"
            articulation_text += "\n"
        
        # Leg positioning
        legs = body_articulation.get('leg_positioning', {})
        if legs:
            articulation_text += f"LEG POSITIONING:\n"
            articulation_text += f"  Status: {legs.get('status', 'unknown').replace('_', ' ').title()}\n"
            articulation_text += f"  Details: {legs.get('details', 'No details available')}\n"
            if 'knee_bend' in legs:
                articulation_text += f"  Current Knee Bend: {legs['knee_bend']:.3f}\n"
            if 'ideal_bend' in legs:
                articulation_text += f"  Ideal Knee Bend: {legs['ideal_bend']:.3f}\n"
            articulation_text += "\n"
        
        # Foot placement
        feet = body_articulation.get('foot_placement', {})
        if feet:
            articulation_text += f"FOOT PLACEMENT:\n"
            articulation_text += f"  Status: {feet.get('status', 'unknown').replace('_', ' ').title()}\n"
            articulation_text += f"  Details: {feet.get('details', 'No details available')}\n"
            if 'stance_width' in feet:
                articulation_text += f"  Current Stance: {feet['stance_width']:.3f}\n"
            if 'ideal_width' in feet:
                articulation_text += f"  Ideal Stance: {feet['ideal_width']:.3f}\n"
            articulation_text += "\n"
        
        # Overall balance
        balance = body_articulation.get('overall_balance', {})
        if balance:
            articulation_text += f"OVERALL BALANCE:\n"
            articulation_text += f"  Status: {balance.get('status', 'unknown').replace('_', ' ').title()}\n"
            articulation_text += f"  Details: {balance.get('details', 'No details available')}\n"
            if 'distance_from_stable' in balance:
                articulation_text += f"  Distance from Stable: {balance['distance_from_stable']:.3f}\n"
            articulation_text += "\n"
        
        # Visual markers explanation
        visual_markers = detailed.get('visual_markers', {})
        if visual_markers:
            articulation_text += "VISUAL MARKERS EXPLANATION:\n"
            articulation_text += "=" * 30 + "\n"
            
            for body_part, marker in visual_markers.items():
                if marker and 'color' in marker and 'reason' in marker:
                    color_name = marker['color'].upper()
                    reason = marker['reason']
                    articulation_text += f"  {body_part.replace('_', ' ').title()} ({color_name} dot): {reason}\n"
        
        return articulation_text
    
    def create_comparison_video(self, user_video_path: str, reference_video_path: str,
                              user_analyses: List[Dict], reference_analyses: List[Dict],
                              output_path: str, user_dominant_hand: str, reference_dominant_hand: str) -> str:
        """Create a side-by-side comparison video with overlays"""
        print(f"Creating comparison video: {user_video_path} vs {reference_video_path}")
        
        # Open both videos
        user_cap = cv2.VideoCapture(user_video_path)
        ref_cap = cv2.VideoCapture(reference_video_path)
        
        if not user_cap.isOpened() or not ref_cap.isOpened():
            raise ValueError("Could not open one or both video files")
        
        # Get video properties
        user_fps = user_cap.get(cv2.CAP_PROP_FPS)
        ref_fps = ref_cap.get(cv2.CAP_PROP_FPS)
        user_frame_count = int(user_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ref_frame_count = int(ref_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate durations
        user_duration = user_frame_count / user_fps if user_fps > 0 else 0
        ref_duration = ref_frame_count / ref_fps if ref_fps > 0 else 0
        
        print(f"User video: {user_fps} fps, {user_frame_count} frames, {user_duration:.2f}s")
        print(f"Reference video: {ref_fps} fps, {ref_frame_count} frames, {ref_duration:.2f}s")
        
        # Use the reference video's FPS as the target to maintain original speed
        target_fps = ref_fps
        print(f"Using target FPS: {target_fps} (reference video speed)")
        
        # Get dimensions
        user_width = int(user_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        user_height = int(user_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ref_width = int(ref_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ref_height = int(ref_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create side-by-side frame
        side_by_side_width = user_width + ref_width
        side_by_side_height = max(user_height, ref_height)
        
        # Create video writer with reference video's FPS
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, target_fps, (side_by_side_width, side_by_side_height))
        
        # Create frame analysis lookups
        user_analysis_lookup = {fa['frame_idx']: fa for fa in user_analyses}
        ref_analysis_lookup = {fa['frame_idx']: fa for fa in reference_analyses}
        
        # Calculate frame timing to synchronize videos
        # We'll play the user video at the same speed as the reference video
        user_frame_interval = 1.0 / user_fps if user_fps > 0 else 1.0 / 30.0
        ref_frame_interval = 1.0 / ref_fps if ref_fps > 0 else 1.0 / 30.0
        
        # Determine how many frames to process to maintain synchronization
        if user_duration > ref_duration:
            # User video is longer - we'll need to skip some frames to match reference duration
            frames_to_process = ref_frame_count
            user_frame_skip = user_frame_count / ref_frame_count
            print(f"User video longer - processing {frames_to_process} frames with frame skip: {user_frame_skip:.2f}")
        else:
            # Reference video is longer or same length - process all user frames
            frames_to_process = user_frame_count
            user_frame_skip = 1.0
            print(f"Processing {frames_to_process} frames with no frame skip")
        
        frame_idx = 0
        user_frame_idx = 0
        
        while frame_idx < frames_to_process:
            # Read frames from both videos
            user_ret, user_frame = user_cap.read()
            ref_ret, ref_frame = ref_cap.read()
            
            if not user_ret or not ref_ret:
                break
            
            # Add overlays to user frame
            if user_frame_idx in user_analysis_lookup:
                user_frame = self._add_frame_overlays(user_frame, user_analysis_lookup[user_frame_idx], user_dominant_hand)
            
            # Add overlays to reference frame
            if frame_idx in ref_analysis_lookup:
                ref_frame = self._add_frame_overlays(ref_frame, ref_analysis_lookup[frame_idx], reference_dominant_hand)
            
            # Create side-by-side frame
            side_by_side = np.zeros((side_by_side_height, side_by_side_width, 3), dtype=np.uint8)
            
            # Place user video on left
            side_by_side[:user_height, :user_width] = user_frame
            
            # Place reference video on right
            side_by_side[:ref_height, user_width:] = ref_frame
            
            # Add labels
            cv2.putText(side_by_side, f"YOUR STROKE ({user_dominant_hand.upper()})", 
                       (10, 30), self.font, 1.0, self.colors['white'], 2)
            
            # Determine professional player label based on reference video filename
            professional_label = self._get_professional_label(reference_video_path, reference_dominant_hand)
            cv2.putText(side_by_side, professional_label, 
                       (user_width + 10, 30), self.font, 1.0, self.colors['white'], 2)
            
            # Add synchronized timestamp
            timestamp = frame_idx / target_fps
            self._add_synchronized_timestamp(side_by_side, timestamp)
            
            # Write frame
            out.write(side_by_side)
            frame_idx += 1
            user_frame_idx += int(user_frame_skip)
            
            # Progress indicator
            if frame_idx % 100 == 0:
                print(f"Processed comparison frame {frame_idx}/{frames_to_process}")
        
        # Cleanup
        user_cap.release()
        ref_cap.release()
        out.release()
        
        print(f"Comparison video created: {output_path}")
        print(f"Output video: {target_fps} fps, {frames_to_process} frames")
        return output_path
    
    def _add_synchronized_timestamp(self, frame: np.ndarray, timestamp: float) -> np.ndarray:
        """Add synchronized timestamp to the comparison frame"""
        height, width = frame.shape[:2]
        
        # Format timestamp
        minutes = int(timestamp // 60)
        seconds = int(timestamp % 60)
        time_text = f"Time: {minutes:02d}:{seconds:02d}"
        
        (text_width, text_height), _ = cv2.getTextSize(time_text, self.font, self.font_scale, self.font_thickness)
        
        # Position at top center
        x = (width - text_width) // 2
        y = 60  # Below the player labels
        
        # Background rectangle
        cv2.rectangle(frame, 
                     (x - 10, y - text_height - 10),
                     (x + text_width + 10, y + 10),
                     self.colors['black'], -1)
        
        # Timestamp text
        cv2.putText(frame, time_text, (x, y), 
                   self.font, self.font_scale, self.colors['white'], 
                   self.font_thickness)
        
        return frame
    
    def _get_professional_label(self, reference_video_path: str, reference_dominant_hand: str) -> str:
        """Get the appropriate professional player label based on reference video filename"""
        filename = os.path.basename(reference_video_path).lower()
        
        # Check for backhand players first
        if 'left' in filename and 'one' in filename:
            return "DENIS SHAPOVALOV'S BACKHAND"
        elif 'left' in filename and 'two' in filename:
            return "RAFAEL NADAL'S BACKHAND"
        elif 'right' in filename and 'one' in filename:
            return "DOMINIC THIEM'S BACKHAND"
        elif 'right' in filename and 'two' in filename:
            return "CARLOS ALCARAZ' BACKHAND"
        # Check for forehand players
        elif 'left' in filename:
            return "BEN SHELTON'S FOREHAND"
        elif 'right' in filename:
            return "CARLOS ALCARAZ' FOREHAND"
        else:
            return f"PROFESSIONAL ({reference_dominant_hand.upper()})"
