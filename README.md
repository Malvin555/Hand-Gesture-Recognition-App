# Hand Gesture Recognition App

A real-time hand gesture recognition application built with Python, OpenCV, and MediaPipe. This app can detect and classify various hand gestures using your computer's camera.

## Features

- **Real-time Recognition**: Processes video feed in real-time with high FPS
- **Multiple Gestures**: Recognizes common gestures like fist, open palm, thumbs up, peace sign, and pointing
- **Advanced Gestures**: Includes dynamic gesture recognition for circles and waves
- **Stable Detection**: Uses frame buffering to reduce false positives
- **Easy to Extend**: Modular design makes it easy to add new gestures

## Supported Gestures

### Static Gestures
- **Fist**: All fingers closed
- **Open Palm**: All fingers extended
- **Thumbs Up**: Only thumb extended
- **Peace Sign**: Index and middle finger extended
- **Pointing**: Only index finger extended
- **Gun**: Thumb and index finger extended
- **Three**: Thumb, index, and middle finger extended
- **Four**: All fingers except thumb extended

### Dynamic Gestures (Advanced Mode)
- **Circle**: Circular hand motion
- **Wave**: Left-right waving motion

## Installation

1. **Clone or download the project files**

2. **Install required dependencies**:
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

   Or install manually:
   \`\`\`bash
   pip install opencv-python mediapipe numpy
   \`\`\`

3. **Ensure you have a working camera** connected to your computer

## Usage

### Basic Usage

Run the main application:
\`\`\`bash
python main.py
\`\`\`

### Demo Modes

Run the demo script for different modes:
\`\`\`bash
python demo.py
\`\`\`

Choose from:
1. Basic gesture recognition
2. Advanced gesture recognition (with dynamic gestures)
3. Test gesture logic

### Controls

- **'q'**: Quit the application
- **'h'**: Show help information

## Project Structure

\`\`\`
scripts/
├── main.py              # Main application file
├── gestures.py          # Gesture recognition logic
├── demo.py             # Demo script with different modes
├── requirements.txt    # Python dependencies
└── README.md          # This documentation
\`\`\`

## How It Works

### 1. Hand Detection
The app uses MediaPipe's hand detection model to locate hands in the video feed and extract 21 key landmarks for each hand.

### 2. Feature Extraction
From the landmarks, the app determines:
- Which fingers are extended or closed
- Hand orientation and position
- Movement patterns (for dynamic gestures)

### 3. Gesture Classification
Based on finger states and positions, the app classifies the gesture using rule-based logic:
- Counts extended fingers
- Analyzes finger combinations
- Considers hand orientation

### 4. Stabilization
To reduce noise and false positives:
- Uses a rolling buffer of recent predictions
- Returns the most common gesture in the buffer
- Filters out rapid changes

## Customization

### Adding New Static Gestures

1. **Define the gesture** in `gestures.py` by modifying the `classify_gesture` method:
   ```python
   elif extended_count == 2:
       if thumb and pinky and not index and not middle and not ring:
           return "Rock On"  # Your new gesture
   \`\`\`

2. **Test your gesture** using the demo script

### Adding New Dynamic Gestures

1. **Implement detection logic** in the `AdvancedGestureRecognizer` class
2. **Add pattern analysis** in the `analyze_movement_pattern` method
3. **Create detection function** similar to `is_circular_motion`

### Adjusting Sensitivity

Modify these parameters in the code:

- **Detection confidence**: Change `min_detection_confidence` in MediaPipe initialization
- **Tracking confidence**: Change `min_tracking_confidence`
- **Buffer size**: Modify `buffer_size` in `GestureRecognizer`
- **Movement threshold**: Adjust movement detection thresholds in dynamic gesture functions

## Troubleshooting

### Common Issues

1. **Camera not working**:
   - Check if camera is connected and not used by other applications
   - Try changing camera index in `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

2. **Poor gesture recognition**:
   - Ensure good lighting conditions
   - Keep hand clearly visible and at appropriate distance
   - Avoid cluttered backgrounds
   - Make gestures deliberately and hold them steady

3. **Low FPS**:
   - Reduce camera resolution in `main.py`
   - Lower MediaPipe confidence thresholds
   - Close other applications using the camera

4. **Installation issues**:
   - Make sure you have Python 3.7+ installed
   - Try installing dependencies one by one
   - Use virtual environment to avoid conflicts

### Performance Tips

- **Good lighting**: Ensure your hand is well-lit
- **Steady position**: Hold gestures for 1-2 seconds for better recognition
- **Clear background**: Avoid busy backgrounds behind your hand
- **Appropriate distance**: Keep hand 1-3 feet from camera

## Technical Details

### MediaPipe Hand Landmarks

The app uses MediaPipe's 21-point hand landmark model:
- **0**: Wrist
- **1-4**: Thumb (from base to tip)
- **5-8**: Index finger
- **9-12**: Middle finger
- **13-16**: Ring finger
- **17-20**: Pinky finger

### Coordinate System

- **X-axis**: Left to right (0 to image width)
- **Y-axis**: Top to bottom (0 to image height)
- **Origin**: Top-left corner of the image

### Recognition Algorithm

1. **Landmark extraction**: Get 21 (x, y) coordinates
2. **Finger state analysis**: Compare tip and joint positions
3. **Gesture classification**: Rule-based matching
4. **Temporal smoothing**: Buffer-based stabilization

## Contributing

To contribute to this project:

1. **Fork the repository**
2. **Create a feature branch**
3. **Add your improvements**:
   - New gestures
   - Better recognition algorithms
   - Performance optimizations
   - UI improvements
4. **Test thoroughly**
5. **Submit a pull request**

## License

This project is open source and available under the MIT License.

## Acknowledgments

- **MediaPipe**: Google's framework for building perception pipelines
- **OpenCV**: Computer vision library
- **NumPy**: Numerical computing library

## Future Enhancements

Potential improvements for the project:

- **Machine Learning**: Train custom models for better accuracy
- **Multi-hand Support**: Recognize gestures with both hands
- **3D Gestures**: Use depth information for 3D gesture recognition
- **Voice Commands**: Combine with speech recognition
- **Mobile App**: Port to mobile platforms
- **Gesture Sequences**: Recognize gesture combinations and sequences
- **Custom Training**: Allow users to train their own gestures
