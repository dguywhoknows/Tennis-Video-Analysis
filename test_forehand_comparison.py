#!/usr/bin/env python3
"""
Test script for forehand video comparison system
"""

import sys
import os

# Add the app directory to the path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from video_comparator import ForehandVideoComparator

def test_forehand_comparison():
    """Test the forehand comparison system"""
    
    print("Testing Forehand Video Comparison System...")
    
    # Initialize the comparator
    reference_folder = os.path.join(os.path.dirname(__file__), 'reference_videos')
    comparator = ForehandVideoComparator(reference_folder)
    
    # Test getting reference videos
    print("\n=== Getting Reference Videos ===")
    reference_videos = comparator.get_reference_videos()
    
    if not reference_videos:
        print("No reference videos found in reference_videos folder")
        print("Please add some reference videos to test the system")
        return
    
    print(f"Found {len(reference_videos)} reference videos:")
    for ref_video in reference_videos:
        timestamp_str = ref_video['timestamp'].isoformat() if ref_video['timestamp'] else 'Unknown'
        print(f"  - {ref_video['filename']} (Recorded: {timestamp_str})")
        print(f"    Duration: {ref_video['video_info'].get('duration', 0):.2f}s")
        print(f"    Frames: {ref_video['video_info'].get('frame_count', 0)}")
    
    # Test timestamp extraction
    print("\n=== Testing Timestamp Extraction ===")
    test_filenames = [
        "Screen Recording 2025-08-13 113422.mp4",
        "tennis_2025_08_15_143022.mp4",
        "forehand_2025.08.20_090000.avi"
    ]
    
    for filename in test_filenames:
        timestamp = comparator._extract_timestamp_from_filename(filename)
        if timestamp:
            print(f"  {filename} -> {timestamp.isoformat()}")
        else:
            print(f"  {filename} -> No timestamp found")
    
    # Test forehand analysis (with dummy data)
    print("\n=== Testing Forehand Analysis ===")
    
    # Create dummy frame analysis data
    dummy_frame_analyses = [
        {
            'analysis': {
                'racket_arm_angle': 120.0,
                'shoulder_alignment': 25.0,
                'stance_width': 0.4,
                'knee_bend': 135.0,
                'handedness': {'handedness': 'right', 'confidence': 0.9}
            }
        },
        {
            'analysis': {
                'racket_arm_angle': 125.0,
                'shoulder_alignment': 30.0,
                'stance_width': 0.42,
                'knee_bend': 130.0,
                'handedness': {'handedness': 'right', 'confidence': 0.85}
            }
        }
    ]
    
    # Test forehand technique analysis
    forehand_analysis = comparator._analyze_forehand_technique(dummy_frame_analyses)
    print("Forehand Analysis Results:")
    for key, value in forehand_analysis.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    # Test similarity calculation
    print("\n=== Testing Similarity Calculation ===")
    
    # Create dummy uploaded and reference metrics
    uploaded_metrics = {
        'avg_racket_arm_angle': 120.0,
        'avg_shoulder_alignment': 25.0,
        'avg_stance_width': 0.4,
        'avg_knee_bend': 135.0,
        'dominant_handedness': 'right'
    }
    
    reference_metrics = {
        'avg_racket_arm_angle': 125.0,
        'avg_shoulder_alignment': 30.0,
        'avg_stance_width': 0.42,
        'avg_knee_bend': 130.0,
        'dominant_handedness': 'right'
    }
    
    # Test technique comparison
    comparison = comparator._compare_forehand_techniques(
        {'forehand_analysis': uploaded_metrics},
        {'forehand_analysis': reference_metrics},
        {'filename': 'test_reference.mp4', 'timestamp': None}
    )
    
    print("Comparison Results:")
    print(f"  Overall Similarity: {comparison['similarity_score']:.2f}")
    print(f"  Reference Video: {comparison['reference_video']}")
    print("  Metric Similarities:")
    for metric, score in comparison['metric_similarities'].items():
        print(f"    {metric}: {score:.2f}")
    print("  Recommendations:")
    for rec in comparison['recommendations']:
        print(f"    - {rec}")
    
    print("\n=== Forehand Comparison System Test Complete ===")
    print("The system is ready to compare uploaded forehand videos with reference videos!")

if __name__ == "__main__":
    test_forehand_comparison()
