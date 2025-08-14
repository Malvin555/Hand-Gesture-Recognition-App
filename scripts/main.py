"""
Hand Gesture Recognition Application
Main application file for real-time hand gesture recognition using MediaPipe and OpenCV.
"""

import cv2
import mediapipe as mp
import numpy as np
from gestures import GestureRecognizer
import time

class HandGestureApp:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Initialize gesture recognizer
        self.gesture_recognizer = GestureRecognizer()

        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Performance tracking
        self.prev_time = 0

    def run(self):
        """Main application loop"""
        print("Hand Gesture Recognition Started!")
        print("Press 'q' to quit, 'h' for help")

        while True:
            success, image = self.cap.read()
            if not success:
                print("Failed to read from camera")
                break

            # Flip image horizontally for mirror effect
            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Process the image
            results = self.hands.process(image_rgb)

            # Convert back to BGR
            image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

            # Draw hand landmarks and recognize gestures
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    self.mp_draw.draw_landmarks(
                        image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )

                    # Extract landmark coordinates
                    landmarks = self.extract_landmarks(hand_landmarks, image.shape)

                    # Recognize gesture
                    gesture = self.gesture_recognizer.recognize(landmarks)

                    # Display gesture name
                    if gesture:
                        cv2.putText(image, f"Gesture: {gesture}",
                                  (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                  1, (0, 255, 0), 2)

            # Calculate and display FPS
            current_time = time.time()
            fps = 1 / (current_time - self.prev_time)
            self.prev_time = current_time
            cv2.putText(image, f"FPS: {int(fps)}",
                       (10, image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (255, 255, 255), 2)

            # Display instructions
            cv2.putText(image, "Press 'q' to quit, 'h' for help",
                       (10, image.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX,
                       0.5, (255, 255, 255), 1)

            # Show the image
            cv2.imshow('Hand Gesture Recognition', image)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('h'):
                self.show_help()

        self.cleanup()

    def extract_landmarks(self, hand_landmarks, image_shape):
        """Extract normalized landmark coordinates"""
        landmarks = []
        for landmark in hand_landmarks.landmark:
            x = int(landmark.x * image_shape[1])
            y = int(landmark.y * image_shape[0])
            landmarks.append([x, y])
        return np.array(landmarks)

    def show_help(self):
        """Display help information"""
        help_text = """
        Hand Gesture Recognition Help:

        Supported Gestures:
        - Thumbs Up: Thumb extended, other fingers closed
        - Peace Sign: Index and middle finger extended
        - Fist: All fingers closed
        - Open Palm: All fingers extended
        - Pointing: Only index finger extended

        Controls:
        - 'q': Quit application
        - 'h': Show this help

        Tips:
        - Keep your hand well-lit and visible
        - Maintain steady hand position for better recognition
        - Try different distances from the camera
        """
        print(help_text)

    def cleanup(self):
        """Clean up resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        print("Application closed successfully!")

if __name__ == "__main__":
    app = HandGestureApp()
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nApplication interrupted by user")
        app.cleanup()
    except Exception as e:
        print(f"An error occurred: {e}")
        app.cleanup()
