from inference_sdk import InferenceHTTPClient
import cv2
import time
import pyrebase

# Initialize Inference Client
import os
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

load_dotenv()

API_KEY = os.getenv("ROBOFLOW_API_KEY")

CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key=API_KEY
)


# Firebase Configuration
firebaseConfig = {
    "apiKey": os.getenv("FIREBASE_API_KEY"),
    "authDomain": os.getenv("FIREBASE_AUTH_DOMAIN"),
    "databaseURL": os.getenv("FIREBASE_DB_URL"),
    "storageBucket": os.getenv("FIREBASE_STORAGE_BUCKET")
}


# Initialize Firebase
firebase = pyrebase.initialize_app(firebaseConfig)
db = firebase.database()

# RTSP URL of the IP Camera
RTSP_URL = os.getenv("RTSP_URL")
cap = cv2.VideoCapture(RTSP_URL)

# Open IP camera stream using RTSP URL
cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print("Error: Could not open RTSP stream.")
    exit()

# Variables to control pest detection
pest_count = 0
detections = []

# Loop through IP camera frames
last_check_time = time.time()  # Track the time for checking 'Photo' every second

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame.")
        break

    current_time = time.time()

    # Check the value of 'Photo' every second
    if current_time - last_check_time >= 1:  # Check every 1 second
        last_check_time = current_time

        # Retrieve the 'Photo' value from Firebase to decide whether to apply prediction
        photo_value = db.child("Photo").get().val()

        if photo_value == 1:
            # Save frame as temporary image for inference
            temp_path = "temp_frame.jpg"
            cv2.imwrite(temp_path, frame)

            # Perform inference
            result = CLIENT.infer(temp_path, model_id="fire_detection-d5jqa/3")

            # Update pest count and detections
            detections = result.get("predictions", [])
            pest_count = len(detections)

            # Upload pest count to Firebase database
            db.child("Count").set(pest_count)

            # After prediction, set Photo = 0 in Firebase to stop continuous predictions
            db.child("Photo").set(0)  # Reset Photo to 0 in Firebase to prevent continuous prediction

    # Draw bounding boxes with class names
    for detection in detections:
        x = int(detection['x'] - detection['width'] / 2)
        y = int(detection['y'] - detection['height'] / 2)
        w = int(detection['width'])
        h = int(detection['height'])

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Add class name and confidence
        class_name = detection['class']
        confidence = detection['confidence'] * 100
        label = f"{class_name} ({confidence:.1f}%)"

        # Calculate label position
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        label_x = x + w - text_size[0] - 5  # Right-aligned text
        label_y = y + 20  # Slightly below the top edge

        cv2.putText(frame, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # Display total pest count at the bottom
    height, _, _ = frame.shape
    count_text = f"Total pests: {pest_count}"
    cv2.putText(frame, count_text, (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Show the frame
    cv2.imshow("Pest Detection", frame)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
