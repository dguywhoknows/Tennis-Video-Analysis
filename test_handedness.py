#!/usr/bin/env python3
"""
Test script for handedness detection in tennis pose analysis
"""

import cv2
import numpy as np
import sys
import os

# Add the app directory to the path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from pose_detector import TennisPoseDetector

def test_handedness_detection():
    """Test the handedness detection with a sample image or video frame"""
    
    # Initialize the pose detector
    detector = TennisPoseDetector()
    
    # Create a simple test frame (you can replace this with actual video/image loading)
    print("Testing handedness detection...")
    
    # Create a dummy pose data structure for testing
    # This simulates what would come from MediaPipe pose detection
    test_pose_data = {
        'landmarks': [None] * 33,  # MediaPipe has 33 pose landmarks
        'frame_shape': (480, 640, 3)
    }
    
    # Set up some test landmarks (simulating a right-handed player)
    # Left side landmarks (indices 11, 13, 15)
    test_pose_data['landmarks'][11] = {'x': 0.4, 'y': 0.3, 'z': 0.0, 'visibility': 0.9}  # Left shoulder
    test_pose_data['landmarks'][13] = {'x': 0.35, 'y': 0.4, 'z': 0.0, 'visibility': 0.8}  # Left elbow
    test_pose_data['landmarks'][15] = {'x': 0.3, 'y': 0.5, 'z': 0.0, 'visibility': 0.7}   # Left wrist
    
    # Right side landmarks (indices 12, 14, 16) - extended like holding racket
    test_pose_data['landmarks'][12] = {'x': 0.6, 'y': 0.3, 'z': 0.0, 'visibility': 0.9}  # Right shoulder
    test_pose_data['landmarks'][14] = {'x': 0.7, 'y': 0.4, 'z': 0.0, 'visibility': 0.8}  # Right elbow
    test_pose_data['landmarks'][16] = {'x': 0.8, 'y': 0.5, 'z': 0.0, 'visibility': 0.9}  # Right wrist
    
    # Hip landmarks (indices 23, 24)
    test_pose_data['landmarks'][23] = {'x': 0.45, 'y': 0.6, 'z': 0.0, 'visibility': 0.9}  # Left hip
    test_pose_data['landmarks'][24] = {'x': 0.55, 'y': 0.6, 'z': 0.0, 'visibility': 0.9}  # Right hip
    
    # Test handedness detection
    try:
        handedness_result = detector.detect_handedness(test_pose_data)
        
        print("\n=== Handedness Detection Results ===")
        print(f"Racket Hand: {handedness_result['racket_hand']}")
        print(f"Handedness: {handedness_result['handedness']}")
        print(f"Confidence: {handedness_result['confidence']:.2f}")
        print(f"Left Hand Score: {handedness_result['left_hand_score']:.2f}")
        print(f"Right Hand Score: {handedness_result['right_hand_score']:.2f}")
        
        print("\n=== Detailed Analysis ===")
        print("Left Hand Analysis:")
        left_details = handedness_result['analysis_details']['left_hand']
        print(f"  - Racket Likelihood: {left_details['racket_likelihood']:.2f}")
        print(f"  - Arm Extension: {left_details['arm_extension']:.2f}")
        print(f"  - Arm Angle: {left_details['arm_angle']:.1f}°")
        print(f"  - Wrist Position: {left_details['wrist_position']:.2f}")
        
        print("Right Hand Analysis:")
        right_details = handedness_result['analysis_details']['right_hand']
        print(f"  - Racket Likelihood: {right_details['racket_likelihood']:.2f}")
        print(f"  - Arm Extension: {right_details['arm_extension']:.2f}")
        print(f"  - Arm Angle: {right_details['arm_angle']:.1f}°")
        print(f"  - Wrist Position: {right_details['wrist_position']:.2f}")
        
        # Test full pose analysis
        print("\n=== Full Pose Analysis ===")
        full_analysis = detector.analyze_stroke_pose(test_pose_data)
        print(f"Racket Arm Angle: {full_analysis['racket_arm_angle']:.1f}°")
        print(f"Shoulder Alignment: {full_analysis['shoulder_alignment']:.1f}°")
        print(f"Stance Width: {full_analysis['stance_width']:.2f}")
        
    except Exception as e:
        print(f"Error during handedness detection: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_handedness_detection()
