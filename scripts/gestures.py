"""
Gesture Recognition Module
Contains gesture definitions and recognition logic.
"""

import numpy as np
import math

class GestureRecognizer:
    def __init__(self):
        self.gesture_buffer = []
        self.buffer_size = 5  # Number of frames to average for stability

    def recognize(self, landmarks):
        """
        Recognize gesture from hand landmarks
        landmarks: numpy array of shape (21, 2) containing x, y coordinates
        """
        if landmarks is None or len(landmarks) != 21:
            return None

        # Calculate finger states with improved algorithm
        finger_states = self.get_finger_states_improved(landmarks)

        # Recognize gesture based on finger states
        gesture = self.classify_gesture(finger_states, landmarks)

        # Add to buffer for stability
        self.gesture_buffer.append(gesture)
        if len(self.gesture_buffer) > self.buffer_size:
            self.gesture_buffer.pop(0)

        # Return most common gesture in buffer
        if self.gesture_buffer:
            return max(set(self.gesture_buffer), key=self.gesture_buffer.count)

        return None

    def get_finger_states_improved(self, landmarks):
        """
        Improved finger state detection using multiple joint analysis
        Returns: [thumb, index, middle, ring, pinky] - True if extended
        """

        # Landmark indices for each finger
        # Each finger: [MCP, PIP, DIP, TIP]
        finger_landmarks = [
            [1, 2, 3, 4],    # Thumb (special case)
            [5, 6, 7, 8],    # Index
            [9, 10, 11, 12], # Middle
            [13, 14, 15, 16], # Ring
            [17, 18, 19, 20] # Pinky
        ]

        fingers = []

        # Get hand orientation
        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        hand_vector = np.array(middle_mcp) - np.array(wrist)
        hand_angle = math.atan2(hand_vector[1], hand_vector[0])

        # Thumb detection (special case due to different joint structure)
        thumb_extended = self.is_thumb_extended(landmarks, hand_angle)
        fingers.append(thumb_extended)

        # Other fingers detection
        for i in range(1, 5):  # Index to Pinky
            finger_extended = self.is_finger_extended(landmarks, finger_landmarks[i], hand_angle)
            fingers.append(finger_extended)

        return fingers

    def is_thumb_extended(self, landmarks, hand_angle):
        """
        Improved thumb detection considering hand orientation
        """
        # Thumb landmarks: CMC(1), MCP(2), IP(3), TIP(4)
        cmc = landmarks[1]
        mcp = landmarks[2]
        ip = landmarks[3]
        tip = landmarks[4]

        # Calculate thumb extension using multiple criteria

        # 1. Distance-based check: tip should be far from palm center
        palm_center = np.mean([landmarks[0], landmarks[5], landmarks[17]], axis=0)
        tip_distance = self.calculate_distance(tip, palm_center)
        mcp_distance = self.calculate_distance(mcp, palm_center)

        # 2. Angle-based check: thumb should form reasonable angle
        thumb_angle = self.calculate_angle(cmc, mcp, tip)

        # 3. Position relative to index finger
        index_mcp = landmarks[5]
        thumb_index_distance = self.calculate_distance(tip, index_mcp)

        # Combine criteria for robust detection
        distance_extended = tip_distance > mcp_distance * 1.2
        angle_extended = thumb_angle > 30  # Minimum angle for extension
        position_extended = thumb_index_distance > self.calculate_distance(mcp, index_mcp) * 0.8

        return distance_extended and angle_extended and position_extended

    def is_finger_extended(self, landmarks, finger_indices, hand_angle):
        """
        Improved finger extension detection using joint angles and positions
        """
        mcp, pip, dip, tip = [landmarks[i] for i in finger_indices]

        # 1. Traditional tip vs pip comparison (adjusted for hand orientation)
        if abs(hand_angle) < math.pi/4:  # Hand roughly horizontal
            tip_above_pip = tip[1] < pip[1] - 5  # Y coordinate (lower is higher on screen)
        else:  # Hand at angle, use distance from wrist
            wrist = landmarks[0]
            tip_distance = self.calculate_distance(tip, wrist)
            pip_distance = self.calculate_distance(pip, wrist)
            tip_above_pip = tip_distance > pip_distance * 1.1

        # 2. Joint angle analysis
        mcp_pip_angle = self.calculate_angle(mcp, pip, dip)
        pip_dip_angle = self.calculate_angle(pip, dip, tip)

        # Extended finger should have straighter joints
        joints_straight = mcp_pip_angle > 140 and pip_dip_angle > 140

        # 3. Tip position relative to MCP
        tip_mcp_distance = self.calculate_distance(tip, mcp)
        pip_mcp_distance = self.calculate_distance(pip, mcp)

        # Extended finger tip should be significantly farther from MCP than PIP
        distance_extended = tip_mcp_distance > pip_mcp_distance * 1.3

        # Combine criteria (at least 2 out of 3 should be true)
        criteria_met = sum([tip_above_pip, joints_straight, distance_extended])

        return criteria_met >= 2

    def get_finger_states(self, landmarks):
        """
        Legacy method - kept for compatibility
        """
        return self.get_finger_states_improved(landmarks)

    def classify_gesture(self, finger_states, landmarks):
        """
        Enhanced gesture classification with better logic
        """

        thumb, index, middle, ring, pinky = finger_states
        extended_count = sum(finger_states)

        # More specific gesture classification
        if extended_count == 0:
            return "Fist"
        elif extended_count == 5:
            return "Open Palm"
        elif extended_count == 1:
            if thumb and not any([index, middle, ring, pinky]):
                return "Thumbs Up"
            elif index and not any([thumb, middle, ring, pinky]):
                return "Pointing"
            else:
                return "One"
        elif extended_count == 2:
            if index and middle and not any([thumb, ring, pinky]):
                # Additional check for peace sign vs pointing
                if self.is_peace_sign(landmarks):
                    return "Peace Sign"
                else:
                    return "Two"
            elif thumb and index and not any([middle, ring, pinky]):
                return "Gun"
            elif thumb and pinky and not any([index, middle, ring]):
                return "Call Me"
            else:
                return "Two"
        elif extended_count == 3:
            if thumb and index and middle and not any([ring, pinky]):
                return "Three"
            elif index and middle and ring and not any([thumb, pinky]):
                return "Three"
            else:
                return "Three"
        elif extended_count == 4:
            if not thumb and all([index, middle, ring, pinky]):
                return "Four"
            elif thumb and index and middle and ring and not pinky:
                return "Four"
            else:
                return "Four"

        return "Unknown"

    def is_peace_sign(self, landmarks):
        """
        Specific detection for peace sign vs regular two fingers
        """
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]

        # Peace sign: index and middle should be separated
        index_middle_distance = self.calculate_distance(index_tip, middle_tip)

        # Compare with ring finger distance for reference
        middle_ring_distance = self.calculate_distance(middle_tip, ring_tip)

        # Peace sign typically has wider separation between index and middle
        return index_middle_distance > middle_ring_distance * 1.2

    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

    def calculate_angle(self, point1, point2, point3):
        """Calculate angle between three points"""
        vector1 = np.array(point1) - np.array(point2)
        vector2 = np.array(point3) - np.array(point2)

        # Handle zero vectors
        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)

        if norm1 == 0 or norm2 == 0:
            return 0

        cos_angle = np.dot(vector1, vector2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)

        return np.degrees(angle)

class AdvancedGestureRecognizer(GestureRecognizer):
    """
    Extended gesture recognizer with more complex gestures
    """

    def __init__(self):
        super().__init__()
        self.movement_history = []
        self.movement_buffer_size = 10
        self.calibration_frames = 0
        self.hand_size_reference = None

    def calibrate_hand_size(self, landmarks):
        """
        Calibrate detection based on hand size for better accuracy
        """
        if landmarks is None:
            return

        # Use distance between wrist and middle finger tip as reference
        wrist = landmarks[0]
        middle_tip = landmarks[12]
        hand_size = self.calculate_distance(wrist, middle_tip)

        if self.hand_size_reference is None:
            self.hand_size_reference = hand_size
        else:
            # Running average for stability
            self.hand_size_reference = (self.hand_size_reference * 0.9 + hand_size * 0.1)

    def recognize(self, landmarks):
        """
        Enhanced recognition with calibration
        """
        if landmarks is not None:
            self.calibrate_hand_size(landmarks)

        return super().recognize(landmarks)

    def recognize_dynamic_gesture(self, landmarks):
        """
        Recognize dynamic gestures based on movement patterns
        """
        if landmarks is None:
            return None

        # Store movement history
        if len(landmarks) > 0:
            wrist_position = landmarks[0]  # Wrist landmark
            self.movement_history.append(wrist_position)

            if len(self.movement_history) > self.movement_buffer_size:
                self.movement_history.pop(0)

        # Analyze movement patterns
        if len(self.movement_history) >= 5:
            return self.analyze_movement_pattern()

        return None

    def analyze_movement_pattern(self):
        """
        Analyze movement patterns for dynamic gestures
        """
        if len(self.movement_history) < 5:
            return None

        # Calculate movement vectors
        movements = []
        for i in range(1, len(self.movement_history)):
            dx = self.movement_history[i][0] - self.movement_history[i-1][0]
            dy = self.movement_history[i][1] - self.movement_history[i-1][1]
            movements.append([dx, dy])

        # Detect circular motion
        if self.is_circular_motion(movements):
            return "Circle"

        # Detect wave motion
        if self.is_wave_motion(movements):
            return "Wave"

        return None

    def is_circular_motion(self, movements):
        """Detect circular hand motion"""
        if len(movements) < 8:
            return False

        direction_changes = 0
        prev_direction = None
        total_movement = 0

        for dx, dy in movements:
            movement_magnitude = math.sqrt(dx*dx + dy*dy)
            total_movement += movement_magnitude

            if movement_magnitude > 3:  # Minimum movement threshold
                current_direction = math.atan2(dy, dx)
                if prev_direction is not None:
                    angle_diff = abs(current_direction - prev_direction)
                    if angle_diff > math.pi:
                        angle_diff = 2 * math.pi - angle_diff
                    if angle_diff > math.pi / 6:  # 30 degrees
                        direction_changes += 1
                prev_direction = current_direction

        # Require sufficient movement and direction changes
        return direction_changes >= 6 and total_movement > 50

    def is_wave_motion(self, movements):
        """Detect waving hand motion"""
        if len(movements) < 6:
            return False

        x_movements = []
        for dx, dy in movements:
            if abs(dx) > 8:  # Significant horizontal movement
                x_movements.append(dx)

        if len(x_movements) < 4:
            return False

        # Check for alternating positive/negative x movements
        sign_changes = 0
        for i in range(1, len(x_movements)):
            if (x_movements[i] > 0) != (x_movements[i-1] > 0):
                sign_changes += 1

        return sign_changes >= 3
