"""
Demo script showing different ways to use the hand gesture recognition system
"""

from main import HandGestureApp
from gestures import GestureRecognizer, AdvancedGestureRecognizer
import cv2
import mediapipe as mp
import numpy as np

def basic_demo():
    """Basic gesture recognition demo"""
    print("Starting Basic Hand Gesture Recognition Demo...")
    print("This demo recognizes: Fist, Open Palm, Thumbs Up, Peace Sign, Pointing")
    
    app = HandGestureApp()
    app.run()

def advanced_demo():
    """Advanced gesture recognition with dynamic gestures"""
    print("Starting Advanced Hand Gesture Recognition Demo...")
    print("This demo includes dynamic gestures like circles and waves")
    
    # Initialize MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    mp_draw = mp.solutions.drawing_utils
    
    # Initialize advanced recognizer
    recognizer = AdvancedGestureRecognizer()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    while True:
        success, image = cap.read()
        if not success:
            break
            
        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Extract landmarks
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * image.shape[1])
                    y = int(landmark.y * image.shape[0])
                    landmarks.append([x, y])
                landmarks = np.array(landmarks)
                
                # Recognize static gesture
                static_gesture = recognizer.recognize(landmarks)
                if static_gesture:
                    cv2.putText(image, f"Static: {static_gesture}", 
                              (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Recognize dynamic gesture
                dynamic_gesture = recognizer.recognize_dynamic_gesture(landmarks)
                if dynamic_gesture:
                    cv2.putText(image, f"Dynamic: {dynamic_gesture}", 
                              (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        cv2.putText(image, "Press 'q' to quit", 
                   (10, image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Advanced Hand Gesture Recognition', image)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def test_gestures():
    """Test individual gesture recognition without camera"""
    print("Testing gesture recognition logic...")
    
    recognizer = GestureRecognizer()
    
    # Test cases (finger states: [thumb, index, middle, ring, pinky])
    test_cases = [
        ([False, False, False, False, False], "Fist"),
        ([True, True, True, True, True], "Open Palm"),
        ([True, False, False, False, False], "Thumbs Up"),
        ([False, True, True, False, False], "Peace Sign"),
        ([False, True, False, False, False], "Pointing"),
    ]
    
    for finger_states, expected in test_cases:
        # Create dummy landmarks (not used in basic classification)
        dummy_landmarks = np.zeros((21, 2))
        result = recognizer.classify_gesture(finger_states, dummy_landmarks)
        status = "✓" if result == expected else "✗"
        print(f"{status} {finger_states} -> {result} (expected: {expected})")

if __name__ == "__main__":
    print("Hand Gesture Recognition Demo")
    print("Choose a demo:")
    print("1. Basic gesture recognition")
    print("2. Advanced gesture recognition (with dynamic gestures)")
    print("3. Test gesture logic")
    
    choice = input("Enter your choice (1-3): ").strip()
    
    if choice == "1":
        basic_demo()
    elif choice == "2":
        advanced_demo()
    elif choice == "3":
        test_gestures()
    else:
        print("Invalid choice. Running basic demo...")
        basic_demo()
