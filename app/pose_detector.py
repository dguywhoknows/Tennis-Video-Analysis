import cv2
import mediapipe as mp
import numpy as np
from typing import List, Dict, Tuple, Optional
import json

class TennisPoseDetector:
    """MediaPipe-based pose detector for tennis analysis"""
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize pose detection
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            smooth_segmentation=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Tennis-specific pose landmarks
        self.tennis_landmarks = {
            'shoulders': [11, 12],  # Left and right shoulders
            'elbows': [13, 14],     # Left and right elbows
            'wrists': [15, 16],     # Left and right wrists
            'hips': [23, 24],       # Left and right hips
            'knees': [25, 26],      # Left and right knees
            'ankles': [27, 28],     # Left and right ankles
            'feet': [29, 30, 31, 32]  # Feet landmarks
        }
        
        # Handedness detection thresholds
        self.racket_hand_confidence_threshold = 0.6
        self.dominant_hand_consistency_threshold = 0.7
    
    def detect_pose(self, frame: np.ndarray) -> Optional[Dict]:
        """Detect pose in a single frame"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame
        results = self.pose.process(rgb_frame)
        
        if results.pose_landmarks:
            # Extract landmark coordinates
            landmarks = []
            for landmark in results.pose_landmarks.landmark:
                landmarks.append({
                    'x': landmark.x,
                    'y': landmark.y,
                    'z': landmark.z,
                    'visibility': landmark.visibility
                })
            
            return {
                'landmarks': landmarks,
                'frame_shape': frame.shape
            }
        
        return None
    
    def _create_landmark_mapping(self, landmarks: List[Dict]) -> Dict:
        """Create a mapping of landmark names to their data for easier access"""
        # MediaPipe pose landmarks mapping
        landmark_names = {
            0: 'nose',
            1: 'left_eye_inner', 2: 'left_eye', 3: 'left_eye_outer',
            4: 'right_eye_inner', 5: 'right_eye', 6: 'right_eye_outer',
            7: 'left_ear', 8: 'right_ear',
            9: 'mouth_left', 10: 'mouth_right',
            11: 'left_shoulder', 12: 'right_shoulder',
            13: 'left_elbow', 14: 'right_elbow',
            15: 'left_wrist', 16: 'right_wrist',
            17: 'left_pinky', 18: 'right_pinky',
            19: 'left_index', 20: 'right_index',
            21: 'left_thumb', 22: 'right_thumb',
            23: 'left_hip', 24: 'right_hip',
            25: 'left_knee', 26: 'right_knee',
            27: 'left_ankle', 28: 'right_ankle',
            29: 'left_heel', 30: 'right_heel',
            31: 'left_foot_index', 32: 'right_foot_index'
        }
        
        landmark_map = {}
        for i, landmark in enumerate(landmarks):
            if i < len(landmark_names):
                name = landmark_names[i]
                landmark_map[name] = landmark
        
        return landmark_map
    
    def detect_dominant_hand(self, pose_data: Dict) -> Dict:
        """Detect which hand is holding the racket and determine dominant hand"""
        landmarks = pose_data['landmarks']
        
        # Analyze both hands for racket-like characteristics
        left_hand_analysis = self._analyze_hand_for_racket(landmarks, 'left')
        right_hand_analysis = self._analyze_hand_for_racket(landmarks, 'right')
        
        # Determine which hand is more likely holding the racket
        racket_hand = self._determine_racket_hand(left_hand_analysis, right_hand_analysis)
        
        # Calculate dominant hand confidence
        dominant_hand_confidence = self._calculate_dominant_hand_confidence(
            left_hand_analysis, right_hand_analysis, racket_hand
        )
        
        # Determine dominant hand more intelligently
        if racket_hand == 'uncertain':
            # If uncertain, analyze the scores more carefully
            left_score = left_hand_analysis['racket_likelihood']
            right_score = right_hand_analysis['racket_likelihood']
            
            # If one hand has a significantly higher score, use that
            if abs(left_score - right_score) > 0.1:
                dominant_hand = 'left' if left_score > right_score else 'right'
            else:
                # If scores are very close, look at additional factors
                left_extension = left_hand_analysis['arm_extension']
                right_extension = right_hand_analysis['arm_extension']
                
                if abs(left_extension - right_extension) > 0.02:
                    dominant_hand = 'left' if left_extension > right_extension else 'right'
                else:
                    # Last resort: use the hand with better visibility
                    left_visibility = left_hand_analysis['visibility_score']
                    right_visibility = right_hand_analysis['visibility_score']
                    dominant_hand = 'left' if left_visibility > right_visibility else 'right'
        else:
            dominant_hand = racket_hand
        
        print(f"DEBUG: Dominant hand detection - left_score: {left_hand_analysis['racket_likelihood']:.3f}, right_score: {right_hand_analysis['racket_likelihood']:.3f}")
        print(f"DEBUG: Racket hand: {racket_hand}, determined dominant hand: {dominant_hand}")
        
        return {
            'racket_hand': racket_hand,
            'dominant_hand': dominant_hand,
            'confidence': dominant_hand_confidence,
            'left_hand_score': left_hand_analysis['racket_likelihood'],
            'right_hand_score': right_hand_analysis['racket_likelihood'],
            'analysis_details': {
                'left_hand': left_hand_analysis,
                'right_hand': right_hand_analysis
            }
        }
    
    def _analyze_hand_for_racket(self, landmarks: List[Dict], hand: str) -> Dict:
        """Analyze a specific hand to determine if it's holding a racket"""
        if hand == 'left':
            shoulder_idx, elbow_idx, wrist_idx = 11, 13, 15  # Left side
        else:
            shoulder_idx, elbow_idx, wrist_idx = 12, 14, 16  # Right side
        
        shoulder = landmarks[shoulder_idx]
        elbow = landmarks[elbow_idx]
        wrist = landmarks[wrist_idx]
        
        analysis = {
            'hand': hand,
            'racket_likelihood': 0.0,
            'arm_extension': 0.0,
            'arm_angle': 0.0,
            'wrist_position': 0.0,
            'visibility_score': 0.0
        }
        
        # Check visibility of all landmarks
        if (shoulder['visibility'] > 0.5 and elbow['visibility'] > 0.5 and 
            wrist['visibility'] > 0.5):
            
            analysis['visibility_score'] = 1.0
            
            # Calculate arm extension (distance from shoulder to wrist)
            arm_length = np.sqrt((wrist['x'] - shoulder['x'])**2 + 
                               (wrist['y'] - shoulder['y'])**2)
            analysis['arm_extension'] = arm_length
            
            # Calculate arm angle (shoulder-elbow-wrist)
            upper_arm = np.array([elbow['x'] - shoulder['x'], elbow['y'] - shoulder['y']])
            forearm = np.array([wrist['x'] - elbow['x'], wrist['y'] - elbow['y']])
            
            if np.linalg.norm(upper_arm) > 0 and np.linalg.norm(forearm) > 0:
                dot_product = np.dot(upper_arm, forearm)
                norms = np.linalg.norm(upper_arm) * np.linalg.norm(forearm)
                cos_angle = dot_product / norms
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle) * 180 / np.pi
                analysis['arm_angle'] = angle
            
            # Calculate wrist position relative to body center
            body_center_x = (landmarks[23]['x'] + landmarks[24]['x']) / 2  # Hip center
            wrist_offset = abs(wrist['x'] - body_center_x)
            analysis['wrist_position'] = wrist_offset
            
            # Calculate racket likelihood based on multiple factors
            racket_score = 0.0
            
            # Extended arm suggests racket holding
            if arm_length > 0.25:  # Arm is extended
                racket_score += 0.3
            
            # Wrist position away from body suggests racket
            if wrist_offset > 0.15:
                racket_score += 0.2
            
            # Arm angle in typical racket position (not too bent)
            if 60 < analysis['arm_angle'] < 160:
                racket_score += 0.2
            
            # Wrist visibility and position
            if wrist['visibility'] > 0.7:
                racket_score += 0.1
            
            # Additional factors for better left-handed detection
            # Check if the hand is positioned for a backhand (away from body center)
            body_center_x = (landmarks[23]['x'] + landmarks[24]['x']) / 2  # Hip center
            
            if hand == 'left':
                # For left hand, being on the left side of body suggests backhand
                if wrist['x'] < body_center_x - 0.1:
                    racket_score += 0.15  # Bonus for left hand in backhand position
                # For left-handed forehand, being on right side suggests forehand
                elif wrist['x'] > body_center_x + 0.1:
                    racket_score += 0.15  # Bonus for left hand in forehand position
            else:  # right hand
                # For right hand, being on the right side of body suggests forehand
                if wrist['x'] > body_center_x + 0.1:
                    racket_score += 0.15  # Bonus for right hand in forehand position
                # For right-handed backhand, being on left side suggests backhand
                elif wrist['x'] < body_center_x - 0.1:
                    racket_score += 0.15  # Bonus for right hand in backhand position
            
            analysis['racket_likelihood'] = min(1.0, racket_score)
        
        return analysis
    
    def _determine_racket_hand(self, left_analysis: Dict, right_analysis: Dict) -> str:
        """Determine which hand is holding the racket based on analysis scores"""
        left_score = left_analysis['racket_likelihood']
        right_score = right_analysis['racket_likelihood']
        
        # If one hand clearly has a higher score
        if abs(left_score - right_score) > 0.2:
            return 'left' if left_score > right_score else 'right'
        
        # If scores are close, consider additional factors
        if left_score > 0.3 or right_score > 0.3:
            # Consider arm extension and wrist position as tiebreakers
            left_extension = left_analysis['arm_extension']
            right_extension = right_analysis['arm_extension']
            
            if abs(left_extension - right_extension) > 0.05:
                return 'left' if left_extension > right_extension else 'right'
        
        # If we can't determine, return uncertain instead of defaulting to right-handed
        return 'uncertain'
    
    def _calculate_dominant_hand_confidence(self, left_analysis: Dict, right_analysis: Dict, racket_hand: str) -> float:
        """Calculate confidence in the dominant hand determination"""
        if racket_hand == 'left':
            primary_score = left_analysis['racket_likelihood']
            secondary_score = right_analysis['racket_likelihood']
        else:
            primary_score = right_analysis['racket_likelihood']
            secondary_score = left_analysis['racket_likelihood']
        
        # Base confidence on primary hand score
        confidence = primary_score
        
        # Boost confidence if there's clear difference between hands
        if abs(primary_score - secondary_score) > 0.3:
            confidence += 0.2
        
        # Boost confidence if both hands have good visibility
        if (left_analysis['visibility_score'] > 0.8 and 
            right_analysis['visibility_score'] > 0.8):
            confidence += 0.1
        
        return min(1.0, confidence)
    
    def analyze_stroke_pose(self, pose_data: Dict) -> Dict:
        """Analyze pose for tennis stroke characteristics"""
        if not pose_data or 'landmarks' not in pose_data:
            print("DEBUG: No pose_data or landmarks found")
            return {}
        
        landmarks = pose_data['landmarks']
        print(f"DEBUG: Analyzing pose with {len(landmarks)} landmarks")
        
        # Create landmark mapping for easier access
        landmark_map = self._create_landmark_mapping(landmarks)
        print(f"DEBUG: Created landmark map with keys: {list(landmark_map.keys())}")
        
        # Detect dominant hand first
        dominant_hand_info = self.detect_dominant_hand(pose_data)
        racket_hand = dominant_hand_info.get('racket_hand', 'right')
        print(f"DEBUG: Detected racket_hand: {racket_hand}, dominant_hand: {dominant_hand_info.get('dominant_hand')}")
        print(f"DEBUG: Full dominant_hand_info: {dominant_hand_info}")
        
        # For individual frame analysis, we'll provide a more comprehensive analysis
        # that includes both pose metrics and stroke type hints
        analysis = {
            'racket_hand': racket_hand,
            'dominant_hand': dominant_hand_info.get('dominant_hand', 'unknown'),
            'dominant_hand_confidence': dominant_hand_info.get('confidence', 0.0)
        }
        
        # Calculate basic pose metrics
        try:
            # Convert landmark map back to list format for compatibility with calculation methods
            landmarks_list = [None] * 33  # MediaPipe has 33 landmarks
            for name, landmark in landmark_map.items():
                if name == 'left_shoulder': landmarks_list[11] = landmark
                elif name == 'right_shoulder': landmarks_list[12] = landmark
                elif name == 'left_elbow': landmarks_list[13] = landmark
                elif name == 'right_elbow': landmarks_list[14] = landmark
                elif name == 'left_wrist': landmarks_list[15] = landmark
                elif name == 'right_wrist': landmarks_list[16] = landmark
                elif name == 'left_hip': landmarks_list[23] = landmark
                elif name == 'right_hip': landmarks_list[24] = landmark
                elif name == 'left_knee': landmarks_list[25] = landmark
                elif name == 'right_knee': landmarks_list[26] = landmark
                elif name == 'left_ankle': landmarks_list[27] = landmark
                elif name == 'right_ankle': landmarks_list[28] = landmark
            
            # Calculate pose metrics
            analysis['shoulder_alignment'] = self._calculate_shoulder_alignment(landmarks_list)
            analysis['stance_width'] = self._calculate_stance_width(landmarks_list)
            analysis['knee_bend'] = self._calculate_knee_bend(landmarks_list)
            analysis['balance_center'] = self._calculate_balance_center(landmarks_list)
            
            print(f"DEBUG: Calculated metrics - shoulder_alignment: {analysis['shoulder_alignment']}, stance_width: {analysis['stance_width']}, knee_bend: {analysis['knee_bend']}")
            
            # Calculate racket arm metrics
            if racket_hand == 'right':
                racket_shoulder = landmark_map.get('right_shoulder')
                racket_elbow = landmark_map.get('right_elbow')
                racket_wrist = landmark_map.get('right_wrist')
            else:
                racket_shoulder = landmark_map.get('left_shoulder')
                racket_elbow = landmark_map.get('left_elbow')
                racket_wrist = landmark_map.get('left_wrist')
            
            if all([racket_shoulder, racket_elbow, racket_wrist]):
                # Create mini-landmark structure for calculations
                arm_landmarks = {
                    'shoulder': racket_shoulder,
                    'elbow': racket_elbow,
                    'wrist': racket_wrist
                }
                analysis['racket_arm_angle'] = self._calculate_racket_arm_angle(arm_landmarks, racket_hand)
                analysis['racket_arm_extension'] = self._calculate_arm_extension(racket_shoulder, racket_wrist)
                print(f"DEBUG: Racket arm metrics - angle: {analysis['racket_arm_angle']}, extension: {analysis['racket_arm_extension']}")
            else:
                analysis['racket_arm_angle'] = 0.0
                analysis['racket_arm_extension'] = 0.0
                print(f"DEBUG: Missing racket arm landmarks for {racket_hand} hand")
            
            # Provide stroke type hints based on current pose
            stroke_hint = self._get_stroke_type_hint(landmark_map, racket_hand)
            analysis['stroke_type'] = stroke_hint['stroke_type']
            analysis['stroke_confidence'] = stroke_hint['confidence']
            print(f"DEBUG: Stroke type hint - type: {analysis['stroke_type']}, confidence: {analysis['stroke_confidence']}")
            
        except Exception as e:
            print(f"Error in pose analysis: {e}")
            # Fallback values
            analysis['shoulder_alignment'] = 0.0
            analysis['stance_width'] = 0.0
            analysis['knee_bend'] = 0.0
            analysis['balance_center'] = {'x': 0.5, 'y': 0.5}
            analysis['racket_arm_angle'] = 0.0
            analysis['racket_arm_extension'] = 0.0
            analysis['stroke_type'] = 'unknown'
            analysis['stroke_confidence'] = 0.0
        
        print(f"DEBUG: Final analysis result: {analysis}")
        return analysis
    
    def _get_stroke_type_hint(self, landmarks: Dict, racket_hand: str) -> Dict:
        """Get stroke type hint based on current pose position"""
        if not landmarks:
            return {'stroke_type': 'unknown', 'confidence': 0.0}
        
        # Get hand positions
        left_wrist = landmarks.get('left_wrist')
        right_wrist = landmarks.get('right_wrist')
        left_shoulder = landmarks.get('left_shoulder')
        right_shoulder = landmarks.get('right_shoulder')
        
        if not all([left_wrist, right_wrist, left_shoulder, right_shoulder]):
            return {'stroke_type': 'unknown', 'confidence': 0.0}
        
        # Calculate which side of the body the racket is on
        if racket_hand == 'right':
            racket_wrist = right_wrist
            opposite_shoulder = left_shoulder
        else:
            racket_wrist = left_wrist
            opposite_shoulder = right_shoulder
        
        # Calculate horizontal distance from racket to opposite shoulder
        horizontal_distance = racket_wrist['x'] - opposite_shoulder['x']
        
        # For right-handed players:
        # - Forehand: racket is on the right side (positive distance)
        # - Backhand: racket is on the left side (negative distance)
        # For left-handed players, it's the opposite
        
        confidence = 0.5  # Base confidence
        
        if racket_hand == 'right':
            if horizontal_distance > 0.1:  # Racket on right side
                stroke_type = 'forehand'
                confidence += 0.2
            elif horizontal_distance < -0.1:  # Racket on left side
                stroke_type = 'backhand'
                confidence += 0.2
            else:
                stroke_type = 'unknown'
                confidence = 0.3
        else:  # Left-handed
            if horizontal_distance < -0.1:  # Racket on left side
                stroke_type = 'forehand'
                confidence += 0.2
            elif horizontal_distance > 0.1:  # Racket on right side
                stroke_type = 'backhand'
                confidence += 0.2
            else:
                stroke_type = 'unknown'
                confidence = 0.3
        
        # Additional confidence based on racket arm angle
        racket_shoulder = landmarks.get(f'{racket_hand}_shoulder')
        racket_elbow = landmarks.get(f'{racket_hand}_elbow')
        racket_wrist = landmarks.get(f'{racket_hand}_wrist')
        
        if all([racket_shoulder, racket_elbow, racket_wrist]):
            arm_landmarks = {
                'shoulder': racket_shoulder,
                'elbow': racket_elbow,
                'wrist': racket_wrist
            }
            arm_angle = self._calculate_racket_arm_angle(arm_landmarks, racket_hand)
            
            if stroke_type == 'forehand' and arm_angle > 90:
                confidence += 0.1
            elif stroke_type == 'backhand' and arm_angle < 90:
                confidence += 0.1
        
        return {
            'stroke_type': stroke_type,
            'confidence': min(1.0, confidence)
        }
    
    def _detect_stroke_type(self, landmarks: Dict, racket_hand: str) -> str:
        """Detect whether the player is hitting a forehand or backhand"""
        if not landmarks:
            return 'unknown'
        
        # Get hand positions
        left_wrist = landmarks.get('left_wrist')
        right_wrist = landmarks.get('right_wrist')
        left_shoulder = landmarks.get('left_shoulder')
        right_shoulder = landmarks.get('right_shoulder')
        
        if not all([left_wrist, right_wrist, left_shoulder, right_shoulder]):
            return 'unknown'
        
        # Calculate which side of the body the racket is on
        if racket_hand == 'right':
            racket_wrist = right_wrist
            opposite_shoulder = left_shoulder
        else:
            racket_wrist = left_wrist
            opposite_shoulder = right_shoulder
        
        # Calculate horizontal distance from racket to opposite shoulder
        horizontal_distance = racket_wrist['x'] - opposite_shoulder['x']
        
        print(f"DEBUG: Stroke detection - racket_hand: {racket_hand}, horizontal_distance: {horizontal_distance:.3f}")
        print(f"DEBUG: Racket wrist: ({racket_wrist['x']:.3f}, {racket_wrist['y']:.3f})")
        print(f"DEBUG: Opposite shoulder: ({opposite_shoulder['x']:.3f}, {opposite_shoulder['y']:.3f})")
        
        # For right-handed players:
        # - Forehand: racket is on the right side (positive distance)
        # - Backhand: racket is on the left side (negative distance)
        # For left-handed players, it's the opposite
        
        if racket_hand == 'right':
            if horizontal_distance > 0.1:  # Racket on right side
                print(f"DEBUG: Right-handed forehand detected (distance: {horizontal_distance:.3f})")
                return 'forehand'
            elif horizontal_distance < -0.1:  # Racket on left side
                print(f"DEBUG: Right-handed backhand detected (distance: {horizontal_distance:.3f})")
                return 'backhand'
        else:  # Left-handed
            if horizontal_distance < -0.1:  # Racket on left side
                print(f"DEBUG: Left-handed forehand detected (distance: {horizontal_distance:.3f})")
                return 'forehand'
            elif horizontal_distance > 0.1:  # Racket on right side
                print(f"DEBUG: Left-handed backhand detected (distance: {horizontal_distance:.3f})")
                return 'backhand'
        
        print(f"DEBUG: Stroke type uncertain (distance: {horizontal_distance:.3f})")
        return 'unknown'
    
    def _calculate_stroke_confidence(self, landmarks: Dict, racket_hand: str) -> float:
        """Calculate confidence in stroke type detection"""
        if not landmarks:
            return 0.0
        
        # Get hand positions
        left_wrist = landmarks.get('left_wrist')
        right_wrist = landmarks.get('right_wrist')
        left_shoulder = landmarks.get('left_shoulder')
        right_shoulder = landmarks.get('right_shoulder')
        
        if not all([left_wrist, right_wrist, left_shoulder, right_shoulder]):
            return 0.0
        
        # Calculate which side of the body the racket is on
        if racket_hand == 'right':
            racket_wrist = right_wrist
            opposite_shoulder = left_shoulder
        else:
            racket_wrist = left_wrist
            opposite_shoulder = right_shoulder
        
        # Calculate horizontal distance from racket to opposite shoulder
        horizontal_distance = racket_wrist['x'] - opposite_shoulder['x']
        
        # Calculate confidence based on how clear the positioning is
        confidence = 0.5  # Base confidence
        
        # Boost confidence if the positioning is very clear
        if abs(horizontal_distance) > 0.2:
            confidence += 0.3
        elif abs(horizontal_distance) > 0.1:
            confidence += 0.2
        
        # Boost confidence if wrist visibility is good
        if racket_wrist['visibility'] > 0.8:
            confidence += 0.2
        
        return min(1.0, confidence)
    
    def _analyze_backhand_pose(self, landmarks: Dict, racket_hand: str, handedness_info: Dict) -> Dict:
        """Analyze backhand-specific pose characteristics"""
        if not landmarks:
            return {}
        
        # Detect backhand type (one-handed vs two-handed)
        backhand_type = self._detect_backhand_type(landmarks, racket_hand)
        
        # Get key body positions for backhand analysis
        if racket_hand == 'right':
            racket_shoulder = landmarks.get('right_shoulder')
            racket_elbow = landmarks.get('right_elbow')
            racket_wrist = landmarks.get('right_wrist')
            support_hand = landmarks.get('left_wrist')
        else:
            racket_shoulder = landmarks.get('left_shoulder')
            racket_elbow = landmarks.get('left_elbow')
            racket_wrist = landmarks.get('left_wrist')
            support_hand = landmarks.get('right_wrist')
        
        analysis = {
            'stroke_type': 'backhand',
            'backhand_type': backhand_type,
            'racket_hand': racket_hand,
            'dominant_hand': handedness_info.get('dominant_hand', 'unknown'),
            'dominant_hand_confidence': handedness_info.get('confidence', 0.0)
        }
        
        # Analyze racket arm positioning
        if all([racket_shoulder, racket_elbow, racket_wrist]):
            # Create a mini-landmark structure for the calculation methods
            arm_landmarks = {
                'shoulder': racket_shoulder,
                'elbow': racket_elbow,
                'wrist': racket_wrist
            }
            analysis['racket_arm_angle'] = self._calculate_racket_arm_angle(
                arm_landmarks, racket_hand
            )
            analysis['racket_arm_extension'] = self._calculate_arm_extension(
                racket_shoulder, racket_wrist
            )
        
        # Analyze support hand positioning (for two-handed backhand)
        if backhand_type == 'two_handed' and support_hand:
            analysis['support_hand_position'] = self._analyze_support_hand_position(
                landmarks, racket_hand, support_hand
            )
        
        # Analyze body positioning
        analysis['shoulder_alignment'] = self._calculate_shoulder_alignment(landmarks)
        analysis['stance_width'] = self._calculate_stance_width(landmarks)
        analysis['knee_bend'] = self._calculate_knee_bend(landmarks)
        analysis['balance_center'] = self._calculate_balance_center(landmarks)
        
        # Analyze backhand-specific technique
        analysis['backhand_technique'] = self._analyze_backhand_technique(
            landmarks, racket_hand, backhand_type
        )
        
        return analysis
    
    def _detect_backhand_type(self, landmarks: Dict, racket_hand: str) -> str:
        """Detect whether it's a one-handed or two-handed backhand"""
        if not landmarks:
            return 'unknown'
        
        # Get hand positions
        left_wrist = landmarks.get('left_wrist')
        right_wrist = landmarks.get('right_wrist')
        
        if not all([left_wrist, right_wrist]):
            return 'unknown'
        
        # Calculate distance between hands
        hand_distance = self._calculate_distance(left_wrist, right_wrist)
        
        # For videos taken from behind, we need to consider the perspective
        # If the player is facing away from the camera, the hands might appear closer
        # We'll use a more lenient threshold for backhand detection
        
        # If hands are close together, it's likely a two-handed backhand
        if hand_distance < 0.4:  # Increased threshold for videos from behind
            return 'two_handed'
        else:
            return 'one_handed'
    
    def _analyze_support_hand_position(self, landmarks: Dict, racket_hand: str, support_hand: Dict) -> Dict:
        """Analyze the position of the support hand in two-handed backhand"""
        if not landmarks:
            return {}
        
        # Get racket hand position
        if racket_hand == 'right':
            racket_wrist = landmarks.get('right_wrist')
        else:
            racket_wrist = landmarks.get('left_wrist')
        
        if not racket_wrist:
            return {}
        
        # Calculate relative positioning
        hand_separation = self._calculate_distance(racket_wrist, support_hand)
        
        # Analyze grip positioning
        grip_analysis = {
            'hand_separation': hand_separation,
            'grip_quality': 'good' if hand_separation < 0.2 else 'needs_improvement',
            'support_hand_contribution': 'optimal' if hand_separation < 0.15 else 'suboptimal'
        }
        
        return grip_analysis
    
    def _analyze_backhand_technique(self, landmarks: Dict, racket_hand: str, backhand_type: str) -> Dict:
        """Analyze backhand-specific technique elements"""
        if not landmarks:
            return {}
        
        technique_analysis = {
            'backhand_type': backhand_type,
            'grip_analysis': {},
            'swing_path': 'unknown',
            'contact_point': 'unknown'
        }
        
        # Analyze grip based on backhand type
        if backhand_type == 'one_handed':
            technique_analysis['grip_analysis'] = self._analyze_one_handed_grip(landmarks, racket_hand)
        else:  # Two-handed
            technique_analysis['grip_analysis'] = self._analyze_two_handed_grip(landmarks, racket_hand)
        
        # Analyze swing path
        technique_analysis['swing_path'] = self._analyze_backhand_swing_path(landmarks, racket_hand)
        
        # Analyze contact point
        technique_analysis['contact_point'] = self._analyze_backhand_contact_point(landmarks, racket_hand)
        
        return technique_analysis
    
    def _analyze_one_handed_grip(self, landmarks: Dict, racket_hand: str) -> Dict:
        """Analyze grip for one-handed backhand"""
        if not landmarks:
            return {}
        
        # Get wrist and forearm positions
        if racket_hand == 'right':
            wrist = landmarks.get('right_wrist')
            elbow = landmarks.get('right_elbow')
        else:
            wrist = landmarks.get('left_wrist')
            elbow = landmarks.get('left_elbow')
        
        if not all([wrist, elbow]):
            return {}
        
        # Calculate wrist angle relative to forearm
        wrist_angle = self._calculate_wrist_angle(wrist, elbow)
        
        grip_analysis = {
            'wrist_angle': wrist_angle,
            'grip_type': 'continental' if abs(wrist_angle) < 30 else 'eastern',
            'wrist_stability': 'stable' if abs(wrist_angle) < 45 else 'unstable'
        }
        
        return grip_analysis
    
    def _analyze_two_handed_grip(self, landmarks: Dict, racket_hand: str) -> Dict:
        """Analyze grip for two-handed backhand"""
        if not landmarks:
            return {}
        
        # Get both hand positions
        left_wrist = landmarks.get('left_wrist')
        right_wrist = landmarks.get('right_wrist')
        
        if not all([left_wrist, right_wrist]):
            return {}
        
        # Calculate hand positioning and grip quality
        hand_separation = self._calculate_distance(left_wrist, right_wrist)
        hand_alignment = abs(left_wrist['y'] - right_wrist['y'])
        
        grip_analysis = {
            'hand_separation': hand_separation,
            'hand_alignment': hand_alignment,
            'grip_quality': 'excellent' if hand_separation < 0.15 and hand_alignment < 0.05 else 'good' if hand_separation < 0.25 else 'needs_improvement',
            'grip_type': 'continental_dominant' if hand_separation < 0.2 else 'eastern_dominant'
        }
        
        return grip_analysis
    
    def _analyze_backhand_swing_path(self, landmarks: Dict, racket_hand: str) -> str:
        """Analyze the swing path for backhand"""
        if not landmarks:
            return 'unknown'
        
        # Get racket hand positions
        if racket_hand == 'right':
            wrist = landmarks.get('right_wrist')
        else:
            wrist = landmarks.get('left_wrist')
        
        if not wrist:
            return 'unknown'
        
        # This is a simplified analysis - in a real implementation you'd track multiple frames
        # to determine the actual swing path
        return 'low_to_high'  # Default assumption for backhand
    
    def _analyze_backhand_contact_point(self, landmarks: Dict, racket_hand: str) -> str:
        """Analyze the contact point for backhand"""
        if not landmarks:
            return 'unknown'
        
        # Get racket hand and body positions
        if racket_hand == 'right':
            wrist = landmarks.get('right_wrist')
            shoulder = landmarks.get('right_shoulder')
        else:
            wrist = landmarks.get('left_wrist')
            shoulder = landmarks.get('left_shoulder')
        
        if not all([wrist, shoulder]):
            return 'unknown'
        
        # Calculate contact point relative to body
        contact_distance = abs(wrist['x'] - shoulder['x'])
        
        if contact_distance < 0.2:
            return 'close_to_body'
        elif contact_distance < 0.4:
            return 'optimal_distance'
        else:
            return 'too_far_from_body'
    
    def _analyze_forehand_pose(self, landmarks: Dict, racket_hand: str, handedness_info: Dict) -> Dict:
        """Analyze forehand-specific pose characteristics"""
        if not landmarks:
            return {}
        
        # Get key body positions for forehand analysis
        if racket_hand == 'right':
            racket_shoulder = landmarks.get('right_shoulder')
            racket_elbow = landmarks.get('right_elbow')
            racket_wrist = landmarks.get('right_wrist')
        else:
            racket_shoulder = landmarks.get('left_shoulder')
            racket_elbow = landmarks.get('left_elbow')
            racket_wrist = landmarks.get('left_wrist')
        
        analysis = {
            'stroke_type': 'forehand',
            'racket_hand': racket_hand,
            'dominant_hand': handedness_info.get('dominant_hand', 'unknown'),
            'dominant_hand_confidence': handedness_info.get('confidence', 0.0)
        }
        
        # Analyze racket arm positioning
        if all([racket_shoulder, racket_elbow, racket_wrist]):
            # Create a mini-landmark structure for the calculation methods
            arm_landmarks = {
                'shoulder': racket_shoulder,
                'elbow': racket_elbow,
                'wrist': racket_wrist
            }
            analysis['racket_arm_angle'] = self._calculate_racket_arm_angle(
                arm_landmarks, racket_hand
            )
            analysis['racket_arm_extension'] = self._calculate_arm_extension(
                racket_shoulder, racket_wrist
            )
        
        # Analyze body positioning
        analysis['shoulder_alignment'] = self._calculate_shoulder_alignment(landmarks)
        analysis['stance_width'] = self._calculate_stance_width(landmarks)
        analysis['knee_bend'] = self._calculate_knee_bend(landmarks)
        analysis['balance_center'] = self._calculate_balance_center(landmarks)
        
        # Analyze forehand-specific technique
        analysis['forehand_technique'] = self._analyze_forehand_technique(
            landmarks, racket_hand
        )
        
        return analysis
    
    def analyze_stroke_pose_basic(self, pose_data: Dict) -> Dict:
        """Analyze pose for basic metrics only, without stroke type detection"""
        if not pose_data or 'landmarks' not in pose_data:
            print("DEBUG: No pose_data or landmarks found")
            return {}
        
        landmarks = pose_data['landmarks']
        print(f"DEBUG: Analyzing pose with {len(landmarks)} landmarks (basic analysis)")
        
        # Create landmark mapping for easier access
        landmark_map = self._create_landmark_mapping(landmarks)
        print(f"DEBUG: Created landmark map with keys: {list(landmark_map.keys())}")
        
        # For basic analysis, we'll only provide pose metrics, no stroke type
        analysis = {}
        
        # Calculate basic pose metrics
        try:
            # Convert landmark map back to list format for compatibility with calculation methods
            landmarks_list = [None] * 33  # MediaPipe has 33 landmarks
            for name, landmark in landmark_map.items():
                if name == 'left_shoulder': landmarks_list[11] = landmark
                elif name == 'right_shoulder': landmarks_list[12] = landmark
                elif name == 'left_elbow': landmarks_list[13] = landmark
                elif name == 'right_elbow': landmarks_list[14] = landmark
                elif name == 'left_wrist': landmarks_list[15] = landmark
                elif name == 'right_wrist': landmarks_list[16] = landmark
                elif name == 'left_hip': landmarks_list[23] = landmark
                elif name == 'right_hip': landmarks_list[24] = landmark
                elif name == 'left_knee': landmarks_list[25] = landmark
                elif name == 'right_knee': landmarks_list[26] = landmark
                elif name == 'left_ankle': landmarks_list[27] = landmark
                elif name == 'right_ankle': landmarks_list[28] = landmark
            
            # Calculate pose metrics
            analysis['shoulder_alignment'] = self._calculate_shoulder_alignment(landmarks_list)
            analysis['stance_width'] = self._calculate_stance_width(landmarks_list)
            analysis['knee_bend'] = self._calculate_knee_bend(landmarks_list)
            analysis['balance_center'] = self._calculate_balance_center(landmarks_list)
            
            print(f"DEBUG: Calculated basic metrics - shoulder_alignment: {analysis['shoulder_alignment']}, stance_width: {analysis['stance_width']}, knee_bend: {analysis['knee_bend']}")
            
            # Calculate racket arm metrics for both hands (we don't know which is dominant yet)
            left_shoulder = landmark_map.get('left_shoulder')
            left_elbow = landmark_map.get('left_elbow')
            left_wrist = landmark_map.get('left_wrist')
            right_shoulder = landmark_map.get('right_shoulder')
            right_elbow = landmark_map.get('right_elbow')
            right_wrist = landmark_map.get('right_wrist')
            
            if all([left_shoulder, left_elbow, left_wrist]):
                left_arm_landmarks = {
                    'shoulder': left_shoulder,
                    'elbow': left_elbow,
                    'wrist': left_wrist
                }
                analysis['left_arm_angle'] = self._calculate_racket_arm_angle(left_arm_landmarks, 'left')
                analysis['left_arm_extension'] = self._calculate_arm_extension(left_shoulder, left_wrist)
            
            if all([right_shoulder, right_elbow, right_wrist]):
                right_arm_landmarks = {
                    'shoulder': right_shoulder,
                    'elbow': right_elbow,
                    'wrist': right_wrist
                }
                analysis['right_arm_angle'] = self._calculate_racket_arm_angle(right_arm_landmarks, 'right')
                analysis['right_arm_extension'] = self._calculate_arm_extension(right_shoulder, right_wrist)
            
            print(f"DEBUG: Calculated arm metrics for both hands")
            
        except Exception as e:
            print(f"DEBUG: Error calculating basic pose metrics: {e}")
            import traceback
            traceback.print_exc()
        
        return analysis
    
    def analyze_stroke_pose_with_hand(self, pose_data: Dict, dominant_hand: str) -> Dict:
        """Analyze pose for tennis stroke characteristics using a known dominant hand"""
        if not pose_data or 'landmarks' not in pose_data:
            print("DEBUG: No pose_data or landmarks found")
            return {}
        
        landmarks = pose_data['landmarks']
        print(f"DEBUG: Analyzing pose with {len(landmarks)} landmarks, dominant_hand: {dominant_hand}")
        
        # Create landmark mapping for easier access
        landmark_map = self._create_landmark_mapping(landmarks)
        print(f"DEBUG: Created landmark map with keys: {list(landmark_map.keys())}")
        
        # Use the provided dominant hand instead of detecting it
        racket_hand = dominant_hand
        print(f"DEBUG: Using provided dominant hand: {racket_hand}")
        
        # For individual frame analysis, we'll provide a more comprehensive analysis
        # that includes both pose metrics and stroke type hints
        analysis = {
            'racket_hand': racket_hand,
            'dominant_hand': dominant_hand,
            'dominant_hand_confidence': 1.0  # High confidence since we know the dominant hand
        }
        
        # Calculate basic pose metrics
        try:
            # Convert landmark map back to list format for compatibility with calculation methods
            landmarks_list = [None] * 33  # MediaPipe has 33 landmarks
            for name, landmark in landmark_map.items():
                if name == 'left_shoulder': landmarks_list[11] = landmark
                elif name == 'right_shoulder': landmarks_list[12] = landmark
                elif name == 'left_elbow': landmarks_list[13] = landmark
                elif name == 'right_elbow': landmarks_list[14] = landmark
                elif name == 'left_wrist': landmarks_list[15] = landmark
                elif name == 'right_wrist': landmarks_list[16] = landmark
                elif name == 'left_hip': landmarks_list[23] = landmark
                elif name == 'right_hip': landmarks_list[24] = landmark
                elif name == 'left_knee': landmarks_list[25] = landmark
                elif name == 'right_knee': landmarks_list[26] = landmark
                elif name == 'left_ankle': landmarks_list[27] = landmark
                elif name == 'right_ankle': landmarks_list[28] = landmark
            
            # Calculate pose metrics
            analysis['shoulder_alignment'] = self._calculate_shoulder_alignment(landmarks_list)
            analysis['stance_width'] = self._calculate_stance_width(landmarks_list)
            analysis['knee_bend'] = self._calculate_knee_bend(landmarks_list)
            analysis['balance_center'] = self._calculate_balance_center(landmarks_list)
            
            print(f"DEBUG: Calculated metrics - shoulder_alignment: {analysis['shoulder_alignment']}, stance_width: {analysis['stance_width']}, knee_bend: {analysis['knee_bend']}")
            
            # Calculate racket arm metrics
            if racket_hand == 'right':
                racket_shoulder = landmark_map.get('right_shoulder')
                racket_elbow = landmark_map.get('right_elbow')
                racket_wrist = landmark_map.get('right_wrist')
            else:
                racket_shoulder = landmark_map.get('left_shoulder')
                racket_elbow = landmark_map.get('left_elbow')
                racket_wrist = landmark_map.get('left_wrist')
            
            if all([racket_shoulder, racket_elbow, racket_wrist]):
                # Create a mini-landmark structure for the calculation methods
                arm_landmarks = {
                    'shoulder': racket_shoulder,
                    'elbow': racket_elbow,
                    'wrist': racket_wrist
                }
                analysis['racket_arm_angle'] = self._calculate_racket_arm_angle(arm_landmarks, racket_hand)
                analysis['racket_arm_extension'] = self._calculate_arm_extension(racket_shoulder, racket_wrist)
                
                print(f"DEBUG: Racket arm metrics - angle: {analysis['racket_arm_angle']}, extension: {analysis['racket_arm_extension']}")
            
            # Now determine stroke type using the known dominant hand
            analysis['stroke_type'] = self._detect_stroke_type(landmark_map, racket_hand)
            print(f"DEBUG: Determined stroke type: {analysis['stroke_type']}")
            
            # Calculate stroke confidence
            analysis['stroke_confidence'] = self._calculate_stroke_confidence(landmark_map, racket_hand)
            print(f"DEBUG: Stroke confidence: {analysis['stroke_confidence']}")
            
        except Exception as e:
            print(f"DEBUG: Error calculating pose metrics: {e}")
            import traceback
            traceback.print_exc()
        
        return analysis
    
    def _analyze_forehand_technique(self, landmarks: Dict, racket_hand: str) -> Dict:
        """Analyze forehand-specific technique elements"""
        if not landmarks:
            return {}
        
        technique_analysis = {
            'grip_analysis': {},
            'swing_path': 'unknown',
            'contact_point': 'unknown'
        }
        
        # Analyze grip
        technique_analysis['grip_analysis'] = self._analyze_forehand_grip(landmarks, racket_hand)
        
        # Analyze swing path
        technique_analysis['swing_path'] = self._analyze_forehand_swing_path(landmarks, racket_hand)
        
        # Analyze contact point
        technique_analysis['contact_point'] = self._analyze_forehand_contact_point(landmarks, racket_hand)
        
        return technique_analysis
    
    def _analyze_forehand_grip(self, landmarks: Dict, racket_hand: str) -> Dict:
        """Analyze grip for forehand"""
        if not landmarks:
            return {}
        
        # Get wrist and forearm positions
        if racket_hand == 'right':
            wrist = landmarks.get('right_wrist')
            elbow = landmarks.get('right_elbow')
        else:
            wrist = landmarks.get('left_wrist')
            elbow = landmarks.get('left_elbow')
        
        if not all([wrist, elbow]):
            return {}
        
        # Calculate wrist angle relative to forearm
        wrist_angle = self._calculate_wrist_angle(wrist, elbow)
        
        grip_analysis = {
            'wrist_angle': wrist_angle,
            'grip_type': 'semi_western' if abs(wrist_angle) < 30 else 'western' if abs(wrist_angle) < 60 else 'eastern',
            'wrist_stability': 'stable' if abs(wrist_angle) < 45 else 'unstable'
        }
        
        return grip_analysis
    
    def _analyze_forehand_swing_path(self, landmarks: Dict, racket_hand: str) -> str:
        """Analyze the swing path for forehand"""
        if not landmarks:
            return 'unknown'
        
        # Get racket hand positions
        if racket_hand == 'right':
            wrist = landmarks.get('right_wrist')
        else:
            wrist = landmarks.get('left_wrist')
        
        if not wrist:
            return 'unknown'
        
        # This is a simplified analysis - in a real implementation you'd track multiple frames
        # to determine the actual swing path
        return 'low_to_high'  # Default assumption for forehand
    
    def _analyze_forehand_contact_point(self, landmarks: Dict, racket_hand: str) -> str:
        """Analyze the contact point for forehand"""
        if not landmarks:
            return 'unknown'
        
        # Get racket hand and body positions
        if racket_hand == 'right':
            wrist = landmarks.get('right_wrist')
            shoulder = landmarks.get('right_shoulder')
        else:
            wrist = landmarks.get('left_wrist')
            shoulder = landmarks.get('left_shoulder')
        
        if not all([wrist, shoulder]):
            return 'unknown'
        
        # Calculate contact point relative to body
        contact_distance = abs(wrist['x'] - shoulder['x'])
        
        if contact_distance < 0.2:
            return 'close_to_body'
        elif contact_distance < 0.4:
            return 'optimal_distance'
        else:
            return 'too_far_from_body'
    
    def _analyze_general_pose(self, landmarks: Dict, racket_hand: str, handedness_info: Dict) -> Dict:
        """Analyze general pose when stroke type is unknown"""
        if not landmarks:
            return {}
        
        analysis = {
            'stroke_type': 'unknown',
            'racket_hand': racket_hand,
            'dominant_hand': handedness_info.get('dominant_hand', 'unknown'),
            'dominant_hand_confidence': handedness_info.get('confidence', 0.0)
        }
        
        # Try to calculate basic metrics with fallbacks
        try:
            # Try to get landmarks as list (original format)
            if isinstance(landmarks, list):
                landmarks_list = landmarks
            else:
                # Convert landmark map back to list format for compatibility
                landmarks_list = [None] * 33  # MediaPipe has 33 landmarks
                for name, landmark in landmarks.items():
                    if name == 'left_shoulder': landmarks_list[11] = landmark
                    elif name == 'right_shoulder': landmarks_list[12] = landmark
                    elif name == 'left_elbow': landmarks_list[13] = landmark
                    elif name == 'right_elbow': landmarks_list[14] = landmark
                    elif name == 'left_wrist': landmarks_list[15] = landmark
                    elif name == 'right_wrist': landmarks_list[16] = landmark
                    elif name == 'left_hip': landmarks_list[23] = landmark
                    elif name == 'right_hip': landmarks_list[24] = landmark
                    elif name == 'left_knee': landmarks_list[25] = landmark
                    elif name == 'right_knee': landmarks_list[26] = landmark
                    elif name == 'left_ankle': landmarks_list[27] = landmark
                    elif name == 'right_ankle': landmarks_list[28] = landmark
            
            analysis['shoulder_alignment'] = self._calculate_shoulder_alignment(landmarks_list)
            analysis['stance_width'] = self._calculate_stance_width(landmarks_list)
            analysis['knee_bend'] = self._calculate_knee_bend(landmarks_list)
            analysis['balance_center'] = self._calculate_balance_center(landmarks_list)
            
        except Exception as e:
            print(f"Error in general pose analysis: {e}")
            # Fallback values
            analysis['shoulder_alignment'] = 0.0
            analysis['stance_width'] = 0.0
            analysis['knee_bend'] = 0.0
            analysis['balance_center'] = {'x': 0.5, 'y': 0.5}
        
        # Add missing required fields
        analysis['racket_arm_angle'] = 0.0
        analysis['racket_arm_extension'] = 0.0
        
        return analysis
    
    def _calculate_wrist_angle(self, wrist: Dict, elbow: Dict) -> float:
        """Calculate wrist angle relative to forearm"""
        if not wrist or not elbow:
            return 0.0
        
        # Calculate angle between wrist and elbow
        dx = wrist['x'] - elbow['x']
        dy = wrist['y'] - elbow['y']
        angle = np.arctan2(dy, dx) * 180 / np.pi
        
        return angle
    
    def _calculate_arm_extension(self, shoulder, wrist) -> float:
        """Calculate arm extension distance"""
        if not shoulder or not wrist:
            return 0.0
        
        return self._calculate_distance(shoulder, wrist)
    
    def _calculate_shoulder_alignment(self, landmarks) -> float:
        """Calculate shoulder alignment angle"""
        # Handle both list and dict formats
        if isinstance(landmarks, dict):
            left_shoulder = landmarks.get('left_shoulder')
            right_shoulder = landmarks.get('right_shoulder')
        else:
            # List format (fallback)
            left_shoulder = landmarks[11] if len(landmarks) > 11 else None
            right_shoulder = landmarks[12] if len(landmarks) > 12 else None
        
        if not all([left_shoulder, right_shoulder]):
            return 0.0
            
        if left_shoulder['visibility'] > 0.5 and right_shoulder['visibility'] > 0.5:
            dx = right_shoulder['x'] - left_shoulder['x']
            dy = right_shoulder['y'] - left_shoulder['y']
            angle = np.arctan2(dy, dx) * 180 / np.pi
            return angle
        return 0.0
    
    def _calculate_racket_arm_angle(self, landmarks, racket_hand: str) -> float:
        """Calculate the angle of the racket arm (now considers handedness)"""
        # Handle different landmark formats
        if isinstance(landmarks, dict):
            if 'shoulder' in landmarks and 'elbow' in landmarks and 'wrist' in landmarks:
                # Mini-landmark structure from individual pose analysis
                shoulder = landmarks['shoulder']
                elbow = landmarks['elbow']
                wrist = landmarks['wrist']
            elif 'left_shoulder' in landmarks or 'right_shoulder' in landmarks:
                # Full landmark map format
                if racket_hand == 'left':
                    shoulder = landmarks.get('left_shoulder')
                    elbow = landmarks.get('left_elbow')
                    wrist = landmarks.get('left_wrist')
                else:
                    shoulder = landmarks.get('right_shoulder')
                    elbow = landmarks.get('right_elbow')
                    wrist = landmarks.get('right_wrist')
            else:
                return 0.0
        else:
            # List format (fallback)
            if racket_hand == 'left':
                shoulder = landmarks[11] if len(landmarks) > 11 else None  # Left shoulder
                elbow = landmarks[13] if len(landmarks) > 13 else None     # Left elbow
                wrist = landmarks[15] if len(landmarks) > 15 else None     # Left wrist
            else:
                shoulder = landmarks[12] if len(landmarks) > 12 else None  # Right shoulder
                elbow = landmarks[14] if len(landmarks) > 14 else None     # Right elbow
                wrist = landmarks[16] if len(landmarks) > 16 else None     # Right wrist
        
        if not all([shoulder, elbow, wrist]):
            return 0.0
            
        if (shoulder['visibility'] > 0.5 and elbow['visibility'] > 0.5 and 
            wrist['visibility'] > 0.5):
            
            # Calculate vectors
            upper_arm = np.array([elbow['x'] - shoulder['x'], elbow['y'] - shoulder['y']])
            forearm = np.array([wrist['x'] - elbow['x'], wrist['y'] - elbow['y']])
            
            # Calculate angle
            dot_product = np.dot(upper_arm, forearm)
            norms = np.linalg.norm(upper_arm) * np.linalg.norm(forearm)
            
            if norms > 0:
                cos_angle = dot_product / norms
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle) * 180 / np.pi
                return angle
        
        return 0.0
    
    def _calculate_stance_width(self, landmarks) -> float:
        """Calculate the width of the player's stance"""
        # Handle both list and dict formats
        if isinstance(landmarks, dict):
            left_hip = landmarks.get('left_hip')
            right_hip = landmarks.get('right_hip')
        else:
            # List format (fallback)
            left_hip = landmarks[23] if len(landmarks) > 23 else None
            right_hip = landmarks[24] if len(landmarks) > 24 else None
        
        if not all([left_hip, right_hip]):
            return 0.0
            
        if left_hip['visibility'] > 0.5 and right_hip['visibility'] > 0.5:
            width = abs(right_hip['x'] - left_hip['x'])
            return width
        return 0.0
    
    def _calculate_knee_bend(self, landmarks) -> float:
        """Calculate the degree of knee bend"""
        # Handle both list and dict formats
        if isinstance(landmarks, dict):
            left_hip = landmarks.get('left_hip')
            left_knee = landmarks.get('left_knee')
            left_ankle = landmarks.get('left_ankle')
        else:
            # List format (fallback)
            left_hip = landmarks[23] if len(landmarks) > 23 else None
            left_knee = landmarks[25] if len(landmarks) > 25 else None
            left_ankle = landmarks[27] if len(landmarks) > 27 else None
        
        if not all([left_hip, left_knee, left_ankle]):
            return 0.0
            
        if (left_hip['visibility'] > 0.5 and left_knee['visibility'] > 0.5 and 
            left_ankle['visibility'] > 0.5):
            
            # Calculate knee angle
            thigh = np.array([left_knee['x'] - left_hip['x'], left_knee['y'] - left_hip['y']])
            shin = np.array([left_ankle['x'] - left_knee['x'], left_ankle['y'] - left_knee['y']])
            
            dot_product = np.dot(thigh, shin)
            norms = np.linalg.norm(thigh) * np.linalg.norm(shin)
            
            if norms > 0:
                cos_angle = dot_product / norms
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle) * 180 / np.pi
                return angle
        
        return 0.0
    
    def _calculate_balance_center(self, landmarks) -> Dict:
        """Calculate the player's center of balance"""
        # Handle both list and dict formats
        if isinstance(landmarks, dict):
            left_hip = landmarks.get('left_hip')
            right_hip = landmarks.get('right_hip')
        else:
            # List format (fallback)
            left_hip = landmarks[23] if len(landmarks) > 23 else None
            right_hip = landmarks[24] if len(landmarks) > 24 else None
        
        if not all([left_hip, right_hip]):
            return {'x': 0.5, 'y': 0.5}
            
        if left_hip['visibility'] > 0.5 and right_hip['visibility'] > 0.5:
            center_x = (left_hip['x'] + right_hip['x']) / 2
            center_y = (left_hip['y'] + right_hip['y']) / 2
            return {'x': center_x, 'y': center_y}
        
        return {'x': 0.5, 'y': 0.5}
    
    def _analyze_stroke_preparation(self, landmarks: List[Dict], racket_hand: str) -> Dict:
        """Analyze stroke preparation position"""
        # Analyze racket arm position and body rotation
        if racket_hand == 'left':
            right_shoulder = landmarks[11]
            right_elbow = landmarks[13]
            right_wrist = landmarks[15]
        else:
            right_shoulder = landmarks[12]
            right_elbow = landmarks[14]
            right_wrist = landmarks[16]
        
        preparation_analysis = {
            'racket_arm_extended': False,
            'body_rotation': 0.0,
            'preparation_quality': 0.0
        }
        
        if (right_shoulder['visibility'] > 0.5 and right_elbow['visibility'] > 0.5 and 
            right_wrist['visibility'] > 0.5):
            
            # Check if racket arm is extended
            arm_length = np.sqrt((right_wrist['x'] - right_shoulder['x'])**2 + 
                               (right_wrist['y'] - right_shoulder['y'])**2)
            preparation_analysis['racket_arm_extended'] = arm_length > 0.3
            
            # Calculate body rotation (simplified)
            shoulder_alignment = self._calculate_shoulder_alignment(landmarks)
            preparation_analysis['body_rotation'] = abs(shoulder_alignment)
            
            # Overall preparation quality score
            preparation_analysis['preparation_quality'] = min(1.0, 
                (arm_length * 2 + abs(shoulder_alignment) / 90) / 3)
        
        return preparation_analysis
    
    def classify_stroke(self, pose_sequence: List[Dict]) -> Dict:
        """Classify the type of tennis stroke based on pose sequence"""
        if len(pose_sequence) < 5:
            return {'stroke_type': 'unknown', 'confidence': 0.0}
        
        # Analyze pose changes over time to classify stroke
        stroke_characteristics = {
            'forehand': self._analyze_forehand_characteristics(pose_sequence),
            'backhand': self._analyze_backhand_characteristics(pose_sequence),
            'serve': self._analyze_serve_characteristics(pose_sequence),
            'volley': self._analyze_volley_characteristics(pose_sequence)
        }
        
        # Find the stroke type with highest confidence
        best_stroke = max(stroke_characteristics.items(), key=lambda x: x[1]['confidence'])
        
        return {
            'stroke_type': best_stroke[0],
            'confidence': best_stroke[1]['confidence'],
            'characteristics': stroke_characteristics
        }
    
    def _analyze_forehand_characteristics(self, pose_sequence: List[Dict]) -> Dict:
        """Analyze characteristics specific to forehand strokes"""
        # Simplified forehand detection
        confidence = 0.5  # Base confidence
        
        # Check for typical forehand patterns
        for pose in pose_sequence:
            if pose and 'landmarks' in pose:
                analysis = self.analyze_stroke_pose(pose)
                if analysis['racket_arm_angle'] > 90:
                    confidence += 0.1
                if analysis['shoulder_alignment'] > 0:
                    confidence += 0.1
        
        return {'confidence': min(1.0, confidence)}
    
    def _analyze_backhand_characteristics(self, pose_sequence: List[Dict]) -> Dict:
        """Analyze characteristics specific to backhand strokes"""
        confidence = 0.5
        
        for pose in pose_sequence:
            if pose and 'landmarks' in pose:
                analysis = self.analyze_stroke_pose(pose)
                if analysis['racket_arm_angle'] < 90:
                    confidence += 0.1
                if analysis['shoulder_alignment'] < 0:
                    confidence += 0.1
        
        return {'confidence': min(1.0, confidence)}
    
    def _analyze_serve_characteristics(self, pose_sequence: List[Dict]) -> Dict:
        """Analyze characteristics specific to serve strokes"""
        confidence = 0.5
        
        # Check for upward motion and extended arm
        for pose in pose_sequence:
            if pose and 'landmarks' in pose:
                analysis = self.analyze_stroke_pose(pose)
                if analysis['racket_arm_angle'] > 150:
                    confidence += 0.2
                if analysis['balance_center']['y'] < 0.5:
                    confidence += 0.1
        
        return {'confidence': min(1.0, confidence)}
    
    def _analyze_volley_characteristics(self, pose_sequence: List[Dict]) -> Dict:
        """Analyze characteristics specific to volley strokes"""
        confidence = 0.5
        
        # Check for compact motion and forward position
        for pose in pose_sequence:
            if pose and 'landmarks' in pose:
                analysis = self.analyze_stroke_pose(pose)
                if analysis['racket_arm_angle'] < 120:
                    confidence += 0.1
                if analysis['stance_width'] > 0.3:
                    confidence += 0.1
        
        return {'confidence': min(1.0, confidence)}
    
    def __del__(self):
        """Clean up MediaPipe resources"""
        if hasattr(self, 'pose'):
            self.pose.close() 

    def generate_detailed_frame_analysis(self, pose_data: Dict, frame_idx: int, timestamp: float) -> Dict:
        """Generate detailed frame-by-frame analysis for visual comparison"""
        if not pose_data or 'landmarks' not in pose_data:
            return {}
        
        landmarks = pose_data['landmarks']
        
        # Basic pose detection
        analysis = self.analyze_stroke_pose(pose_data)
        
        # Create landmark mapping for compatibility
        landmark_map = self._create_landmark_mapping(landmarks)
        
        # Enhanced frame analysis
        frame_analysis = {
            'frame_idx': frame_idx,
            'timestamp': timestamp,
            'basic_analysis': analysis,
            'detailed_movements': {},
            'swing_phase': self._determine_swing_phase(landmark_map, analysis),
            'body_articulation': self._articulate_body_movements(landmark_map, analysis),
            'visual_markers': self._generate_visual_markers(landmark_map, analysis)
        }
        
        return frame_analysis
    
    def _determine_swing_phase(self, landmarks: Dict, analysis: Dict) -> str:
        """Determine the current phase of the tennis swing"""
        if not landmarks or not analysis:
            return 'unknown'
        
        # Get key body positions - handle both dict and list formats
        if isinstance(landmarks, dict):
            left_shoulder = landmarks.get('left_shoulder')
            right_shoulder = landmarks.get('right_shoulder')
            left_wrist = landmarks.get('left_wrist')
            right_wrist = landmarks.get('right_wrist')
        else:
            # Fallback to list format
            left_shoulder = landmarks[11] if len(landmarks) > 11 else None
            right_shoulder = landmarks[12] if len(landmarks) > 12 else None
            left_wrist = landmarks[15] if len(landmarks) > 15 else None
            right_wrist = landmarks[16] if len(landmarks) > 16 else None
        
        if not all([left_shoulder, right_shoulder, left_wrist, right_wrist]):
            return 'unknown'
        
        # Calculate racket position relative to body
        racket_hand = analysis.get('racket_hand', 'right')
        
        if racket_hand == 'right':
            racket_wrist = right_wrist
            opposite_shoulder = left_shoulder
        else:
            racket_wrist = left_wrist
            opposite_shoulder = right_shoulder
        
        # Determine swing phase based on racket position
        if racket_wrist and opposite_shoulder:
            # Calculate horizontal distance from racket to opposite shoulder
            horizontal_distance = abs(racket_wrist['x'] - opposite_shoulder['x'])
            
            if horizontal_distance < 0.1:  # Racket close to body
                return 'preparation'
            elif horizontal_distance < 0.3:  # Racket moving back
                return 'backswing'
            elif horizontal_distance < 0.5:  # Racket at contact point
                return 'contact'
            elif horizontal_distance < 0.7:  # Racket following through
                return 'follow_through'
            else:  # Racket extended
                return 'finish'
        
        return 'unknown'
    
    def _articulate_body_movements(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Generate detailed articulation of body movements"""
        if not landmarks:
            return {}
        
        articulation = {
            'head_position': self._analyze_head_position(landmarks),
            'shoulder_rotation': self._analyze_shoulder_rotation(landmarks),
            'arm_movements': self._analyze_arm_movements(landmarks, analysis),
            'torso_position': self._analyze_torso_position(landmarks),
            'hip_movement': self._analyze_hip_movement(landmarks),
            'leg_positioning': self._analyze_leg_positioning(landmarks),
            'foot_placement': self._analyze_foot_placement(landmarks),
            'overall_balance': self._analyze_overall_balance(landmarks)
        }
        
        return articulation
    
    def _analyze_head_position(self, landmarks: Dict) -> Dict:
        """Analyze head position and movement"""
        nose = landmarks.get('nose')
        left_ear = landmarks.get('left_ear')
        right_ear = landmarks.get('right_ear')
        
        if not all([nose, left_ear, right_ear]):
            return {'status': 'unknown', 'details': 'Head landmarks not detected'}
        
        # Calculate head tilt
        ear_center_x = (left_ear['x'] + right_ear['x']) / 2
        head_tilt = abs(nose['x'] - ear_center_x)
        
        if head_tilt < 0.05:
            status = 'neutral'
            details = 'Head is held straight and level'
        elif head_tilt < 0.1:
            status = 'slight_tilt'
            details = 'Head has slight tilt, acceptable for tennis'
        else:
            status = 'excessive_tilt'
            details = 'Head tilt is excessive, may affect balance'
        
        return {
            'status': status,
            'details': details,
            'tilt_angle': head_tilt,
            'position': {'x': nose['x'], 'y': nose['y']}
        }
    
    def _analyze_shoulder_rotation(self, landmarks: Dict) -> Dict:
        """Analyze shoulder rotation and alignment"""
        left_shoulder = landmarks.get('left_shoulder')
        right_shoulder = landmarks.get('right_shoulder')
        
        if not all([left_shoulder, right_shoulder]):
            return {'status': 'unknown', 'details': 'Shoulder landmarks not detected'}
        
        # Calculate shoulder angle relative to horizontal
        shoulder_angle = abs(left_shoulder['y'] - right_shoulder['y'])
        
        if shoulder_angle < 0.05:
            status = 'level'
            details = 'Shoulders are level and properly aligned'
        elif shoulder_angle < 0.1:
            status = 'slight_rotation'
            details = 'Shoulders have slight rotation, good for power generation'
        else:
            status = 'excessive_rotation'
            details = 'Shoulder rotation is excessive, may cause imbalance'
        
        return {
            'status': status,
            'details': details,
            'rotation_angle': shoulder_angle,
            'left_position': left_shoulder,
            'right_position': right_shoulder
        }
    
    def _analyze_arm_movements(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Analyze arm movements and positioning"""
        racket_hand = analysis.get('racket_hand', 'right')
        
        if racket_hand == 'right':
            shoulder = landmarks.get('right_shoulder')
            elbow = landmarks.get('right_elbow')
            wrist = landmarks.get('right_wrist')
        else:
            shoulder = landmarks.get('left_shoulder')
            elbow = landmarks.get('left_elbow')
            wrist = landmarks.get('left_wrist')
        
        if not all([shoulder, elbow, wrist]):
            return {'status': 'unknown', 'details': f'{racket_hand} arm landmarks not detected'}
        
        # Calculate arm extension
        arm_extension = self._calculate_distance(shoulder, wrist)
        ideal_extension = 0.4  # Normalized distance
        
        if abs(arm_extension - ideal_extension) < 0.05:
            status = 'optimal'
            details = f'{racket_hand.capitalize()} arm is at optimal extension'
        elif arm_extension < ideal_extension:
            status = 'too_close'
            details = f'{racket_hand.capitalize()} arm is too close to body, extend more'
        else:
            status = 'too_extended'
            details = f'{racket_hand.capitalize()} arm is over-extended, bring closer'
        
        return {
            'status': status,
            'details': details,
            'extension': arm_extension,
            'ideal_extension': ideal_extension,
            'shoulder_pos': shoulder,
            'elbow_pos': elbow,
            'wrist_pos': wrist
        }
    
    def _analyze_torso_position(self, landmarks: Dict) -> Dict:
        """Analyze torso position and stability"""
        left_shoulder = landmarks.get('left_shoulder')
        right_shoulder = landmarks.get('right_shoulder')
        left_hip = landmarks.get('left_hip')
        right_hip = landmarks.get('right_hip')
        
        if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
            return {'status': 'unknown', 'details': 'Torso landmarks not detected'}
        
        # Calculate torso alignment
        shoulder_center = {
            'x': (left_shoulder['x'] + right_shoulder['x']) / 2,
            'y': (left_shoulder['y'] + right_shoulder['y']) / 2
        }
        
        hip_center = {
            'x': (left_hip['x'] + right_hip['x']) / 2,
            'y': (left_hip['y'] + right_hip['y']) / 2
        }
        
        # Torso should be relatively straight
        torso_angle = abs(shoulder_center['x'] - hip_center['x'])
        
        if torso_angle < 0.05:
            status = 'straight'
            details = 'Torso is straight and well-aligned'
        elif torso_angle < 0.1:
            status = 'slight_lean'
            details = 'Torso has slight lean, acceptable for tennis'
        else:
            status = 'excessive_lean'
            details = 'Torso lean is excessive, may affect balance'
        
        return {
            'status': status,
            'details': details,
            'lean_angle': torso_angle,
            'shoulder_center': shoulder_center,
            'hip_center': hip_center
        }
    
    def _analyze_hip_movement(self, landmarks: Dict) -> Dict:
        """Analyze hip movement and positioning"""
        left_hip = landmarks.get('left_hip')
        right_hip = landmarks.get('right_hip')
        
        if not all([left_hip, right_hip]):
            return {'status': 'unknown', 'details': 'Hip landmarks not detected'}
        
        # Calculate hip width and stability
        hip_width = abs(left_hip['x'] - right_hip['x'])
        hip_center_y = (left_hip['y'] + right_hip['y']) / 2
        
        # Ideal hip width for tennis stance
        ideal_hip_width = 0.3
        
        if abs(hip_width - ideal_hip_width) < 0.05:
            status = 'optimal'
            details = 'Hip positioning is optimal for tennis stance'
        elif hip_width < ideal_hip_width:
            status = 'too_narrow'
            details = 'Hip stance is too narrow, widen for better balance'
        else:
            status = 'too_wide'
            details = 'Hip stance is too wide, narrow slightly'
        
        return {
            'status': status,
            'details': details,
            'hip_width': hip_width,
            'ideal_width': ideal_hip_width,
            'center_y': hip_center_y,
            'left_pos': left_hip,
            'right_pos': right_hip
        }
    
    def _analyze_leg_positioning(self, landmarks: Dict) -> Dict:
        """Analyze leg positioning and knee bend"""
        left_knee = landmarks.get('left_knee')
        right_knee = landmarks.get('right_knee')
        left_ankle = landmarks.get('left_ankle')
        right_ankle = landmarks.get('right_ankle')
        
        if not all([left_knee, right_knee, left_ankle, right_ankle]):
            return {'status': 'unknown', 'details': 'Leg landmarks not detected'}
        
        # Calculate knee bend (simplified)
        left_knee_bend = abs(left_knee['y'] - left_ankle['y'])
        right_knee_bend = abs(right_knee['y'] - right_ankle['y'])
        avg_knee_bend = (left_knee_bend + right_knee_bend) / 2
        
        # Ideal knee bend for tennis
        ideal_knee_bend = 0.15
        
        if abs(avg_knee_bend - ideal_knee_bend) < 0.03:
            status = 'optimal'
            details = 'Knee bend is optimal for tennis stance'
        elif avg_knee_bend < ideal_knee_bend:
            status = 'too_straight'
            details = 'Knees are too straight, bend more for power'
        else:
            status = 'too_bent'
            details = 'Knees are too bent, straighten slightly'
        
        return {
            'status': status,
            'details': details,
            'knee_bend': avg_knee_bend,
            'ideal_bend': ideal_knee_bend,
            'left_knee_pos': left_knee,
            'right_knee_pos': right_knee,
            'left_ankle_pos': left_ankle,
            'right_ankle_pos': right_ankle
        }
    
    def _analyze_foot_placement(self, landmarks: Dict) -> Dict:
        """Analyze foot placement and stance"""
        left_ankle = landmarks.get('left_ankle')
        right_ankle = landmarks.get('right_ankle')
        
        if not all([left_ankle, right_ankle]):
            return {'status': 'unknown', 'details': 'Foot landmarks not detected'}
        
        # Calculate stance width
        stance_width = abs(left_ankle['x'] - right_ankle['x'])
        
        # Ideal stance width for tennis
        ideal_stance_width = 0.4
        
        if abs(stance_width - ideal_stance_width) < 0.05:
            status = 'optimal'
            details = 'Foot stance is optimal for tennis'
        elif stance_width < ideal_stance_width:
            status = 'too_narrow'
            details = 'Foot stance is too narrow, widen for stability'
        else:
            status = 'too_wide'
            details = 'Foot stance is too wide, narrow slightly'
        
        return {
            'status': status,
            'details': details,
            'stance_width': stance_width,
            'ideal_width': ideal_stance_width,
            'left_foot': left_ankle,
            'right_foot': right_ankle
        }
    
    def _analyze_overall_balance(self, landmarks: Dict) -> Dict:
        """Analyze overall body balance and stability"""
        # Calculate center of mass (simplified)
        key_points = ['nose', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']
        valid_points = [landmarks.get(point) for point in key_points if landmarks.get(point)]
        
        if len(valid_points) < 3:
            return {'status': 'unknown', 'details': 'Insufficient landmarks for balance analysis'}
        
        # Calculate center of mass
        center_x = sum(point['x'] for point in valid_points) / len(valid_points)
        center_y = sum(point['y'] for point in valid_points) / len(valid_points)
        
        # Check if center is within stable range
        stable_center_x = 0.5  # Center of frame
        stable_center_y = 0.6  # Lower center for tennis stance
        
        distance_from_stable = ((center_x - stable_center_x) ** 2 + 
                               (center_y - stable_center_y) ** 2) ** 0.5
        
        if distance_from_stable < 0.1:
            status = 'stable'
            details = 'Body is well-balanced and centered'
        elif distance_from_stable < 0.2:
            status = 'slightly_unstable'
            details = 'Body is slightly off-center but manageable'
        else:
            status = 'unstable'
            details = 'Body is significantly off-balance'
        
        return {
            'status': status,
            'details': details,
            'center_of_mass': {'x': center_x, 'y': center_y},
            'stable_center': {'x': stable_center_x, 'y': stable_center_y},
            'distance_from_stable': distance_from_stable
        }
    
    def _generate_visual_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Generate visual markers (red/green dots) for video overlay"""
        markers = {
            'head': self._evaluate_head_markers(landmarks, analysis),
            'shoulders': self._evaluate_shoulder_markers(landmarks, analysis),
            'arms': self._evaluate_arm_markers(landmarks, analysis),
            'torso': self._evaluate_torso_markers(landmarks, analysis),
            'hips': self._evaluate_hip_markers(landmarks, analysis),
            'legs': self._evaluate_leg_markers(landmarks, analysis),
            'feet': self._evaluate_foot_markers(landmarks, analysis),
            'overall': self._evaluate_overall_markers(landmarks, analysis)
        }
        
        return markers
    
    def _evaluate_head_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Evaluate head position for visual markers"""
        head_analysis = analysis.get('detailed_movements', {}).get('head_position', {})
        
        if head_analysis.get('status') == 'optimal':
            return {'color': 'green', 'position': head_analysis.get('position'), 'reason': 'Head position is optimal'}
        elif head_analysis.get('status') == 'slight_tilt':
            return {'color': 'yellow', 'position': head_analysis.get('position'), 'reason': 'Head has acceptable slight tilt'}
        else:
            return {'color': 'red', 'position': head_analysis.get('position'), 'reason': 'Head position needs improvement'}
    
    def _evaluate_shoulder_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Evaluate shoulder position for visual markers"""
        shoulder_analysis = analysis.get('detailed_movements', {}).get('shoulder_rotation', {})
        
        if shoulder_analysis.get('status') in ['level', 'slight_rotation']:
            return {'color': 'green', 'position': shoulder_analysis.get('left_position'), 'reason': 'Shoulder alignment is good'}
        else:
            return {'color': 'red', 'position': shoulder_analysis.get('left_position'), 'reason': 'Shoulder rotation needs adjustment'}
    
    def _evaluate_arm_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Evaluate arm position for visual markers"""
        arm_analysis = analysis.get('detailed_movements', {}).get('arm_movements', {})
        
        if arm_analysis.get('status') == 'optimal':
            return {'color': 'green', 'position': arm_analysis.get('wrist_pos'), 'reason': 'Arm extension is optimal'}
        else:
            return {'color': 'red', 'position': arm_analysis.get('wrist_pos'), 'reason': 'Arm position needs adjustment'}
    
    def _evaluate_torso_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Evaluate torso position for visual markers"""
        torso_analysis = analysis.get('detailed_movements', {}).get('torso_position', {})
        
        if torso_analysis.get('status') == 'straight':
            return {'color': 'green', 'position': torso_analysis.get('shoulder_center'), 'reason': 'Torso is well-aligned'}
        else:
            return {'color': 'red', 'position': torso_analysis.get('shoulder_center'), 'reason': 'Torso alignment needs improvement'}
    
    def _evaluate_hip_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Evaluate hip position for visual markers"""
        hip_analysis = analysis.get('detailed_movements', {}).get('hip_movement', {})
        
        if hip_analysis.get('status') == 'optimal':
            return {'color': 'green', 'position': hip_analysis.get('center_y'), 'reason': 'Hip positioning is optimal'}
        else:
            return {'color': 'red', 'position': hip_analysis.get('center_y'), 'reason': 'Hip stance needs adjustment'}
    
    def _evaluate_leg_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Evaluate leg position for visual markers"""
        leg_analysis = analysis.get('detailed_movements', {}).get('leg_positioning', {})
        
        if leg_analysis.get('status') == 'optimal':
            return {'color': 'green', 'position': leg_analysis.get('left_knee_pos'), 'reason': 'Knee bend is optimal'}
        else:
            return {'color': 'red', 'position': leg_analysis.get('left_knee_pos'), 'reason': 'Knee positioning needs adjustment'}
    
    def _evaluate_foot_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Evaluate foot position for visual markers"""
        foot_analysis = analysis.get('detailed_movements', {}).get('foot_placement', {})
        
        if foot_analysis.get('status') == 'optimal':
            return {'color': 'green', 'position': foot_analysis.get('left_foot'), 'reason': 'Foot stance is optimal'}
        else:
            return {'color': 'red', 'position': foot_analysis.get('left_foot'), 'reason': 'Foot placement needs adjustment'}
    
    def _evaluate_overall_markers(self, landmarks: Dict, analysis: Dict) -> Dict:
        """Evaluate overall body position for visual markers"""
        balance_analysis = analysis.get('detailed_movements', {}).get('overall_balance', {})
        
        if balance_analysis.get('status') == 'stable':
            return {'color': 'green', 'position': balance_analysis.get('center_of_mass'), 'reason': 'Overall balance is excellent'}
        elif balance_analysis.get('status') == 'slightly_unstable':
            return {'color': 'yellow', 'position': balance_analysis.get('center_of_mass'), 'reason': 'Balance is acceptable but could improve'}
        else:
            return {'color': 'red', 'position': balance_analysis.get('center_of_mass'), 'reason': 'Balance needs significant improvement'}
    
    def _calculate_distance(self, point1: Dict, point2: Dict) -> float:
        """Calculate Euclidean distance between two points"""
        if not point1 or not point2:
            return 0.0
        
        return ((point1['x'] - point2['x']) ** 2 + (point1['y'] - point2['y']) ** 2) ** 0.5 