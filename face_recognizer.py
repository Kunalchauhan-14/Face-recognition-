# import cv2
# import numpy as np
# import json
# import os

# if __name__ == "__main__":
    
#     # Create LBPH Face Recognizer
#     recognizer = cv2.face.LBPHFaceRecognizer_create()
    
#     # Load the trained model
#     try:
#         recognizer.read('trainer.yml')
#         print("[INFO] Model loaded successfully.")
#     except cv2.error as e:
#         print("[ERROR] Failed to load model. Check if 'trainer.yml' exists and is correctly trained.")
#         exit(1)
    
#     # Path to the Haar cascade file for face detection
#     face_cascade_path = "haarcascade_frontalface_default.xml"
    
    
#     # Create a face cascade classifier
#     faceCascade = cv2.CascadeClassifier(face_cascade_path)
#     if faceCascade.empty():
#         print(f"[ERROR] Could not load cascade classifier from {face_cascade_path}.")
#         exit(1)
    
#     # Font for displaying text on the image
#     font = cv2.FONT_HERSHEY_SIMPLEX
    
#     # Load user names associated with IDs
#     try:
#         with open('names.json', 'r') as fs:
#             names = json.load(fs)  # The format should be a dictionary {ID: Name}
#     except FileNotFoundError:
#         print("[ERROR] 'names.json' file not found.")
#         names = {}
    
#     # Video Capture from the default camera
#     cam = cv2.VideoCapture(0)
#     if not cam.isOpened():
#         print("[ERROR] Could not open video device.")
#         exit(1)
    
#     # Set camera dimensions
    
#     cam.set(3, 640)  # Width
#     cam.set(4, 480)  # Height
    
#     # Define minimum width and height for face detection
#     minW = 0.1 * cam.get(3)
#     minH = 0.1 * cam.get(4)
    
#     while True:
#         # Read a frame from the camera
#         ret, img = cam.read()
#         if not ret:
#             print("[ERROR] Failed to capture image.")
#             break
        
#         # Convert the frame to grayscale
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
#         # Detect faces in the frame
#         faces = faceCascade.detectMultiScale(
#             gray,
#             scaleFactor=1.2,
#             minNeighbors=5,
#             minSize=(int(minW), int(minH)),
#         )
        
#         # Process each detected face
#         for (x, y, w, h) in faces:
#             # Draw a rectangle around the detected face
#             cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
#             # Predict the ID and confidence of the detected face
#             id, confidence = recognizer.predict(gray[y:y + h, x:x + w])

#             # Check if the prediction is reliable
#             if confidence < 70:  # Adjust confidence threshold as needed (lower is more strict)
#                 try:
#                     # If ID is in the names dictionary, fetch the corresponding name
#                     name = names.get(str(id), "Unknown")  # Handle the case where id is not found
#                     confidence_text = f"{round(100 - confidence)}%"  # Higher value means higher confidence
#                 except KeyError:
#                     name = "Unknown"
#                     confidence_text = "N/A"
#             else:
#                 name = "Unknown"
#                 confidence_text = "N/A"
            
#             # Display the name and confidence on the image
#             cv2.putText(img, name, (x + 5, y - 5), font, 1, (255, 255, 255), 2)
#             cv2.putText(img, confidence_text, (x + 5, y + h - 5), font, 1, (255, 255, 0), 1)
        
#         # Display the image with rectangles around faces
#         cv2.imshow('camera', img)
        
#         # Press Escape to exit the webcam / program
#         k = cv2.waitKey(10) & 0xff
#         if k == 27:  # Press 'ESC' to exit
#             break
    
#     print("\n[INFO] Exiting Program.")                                                  
#     # Release the camera
#     cam.release()
#     # Close all OpenCV windows
#     cv2.destroyAllWindows()




import cv2
import numpy as np
import json
import os
import time
from mtcnn import MTCNN  # Import MTCNN for face detection

if __name__ == "__main__":
    # Create LBPH Face Recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    # Load the trained model
    try:
        recognizer.read('trainer.yml')
        print("[INFO] Model loaded successfully.")
    except cv2.error as e:
        print("[ERROR] Failed to load model. Check if 'trainer.yml' exists and is correctly trained.")
        exit(1)

    # Initialize MTCNN for face detection
    detector = MTCNN()

    # Font for displaying text on the image
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Load user names associated with IDs
    try:
        with open('names.json', 'r') as fs:
            names = json.load(fs)  # The format should be a dictionary {ID: Name}
    except FileNotFoundError:
        print("[ERROR] 'names.json' file not found.")
        names = {}

    # Video Capture from the default camera
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("[ERROR] Could not open video device.")
        exit(1)

    # Set camera dimensions
    cam.set(3, 640)  # Width
    cam.set(4, 480)  # Height

    # Confidence threshold for recognition
    CONFIDENCE_THRESHOLD = 70

    # Frame skipping for faster processing
    FRAME_SKIP = 2  # Process every 2nd frame
    frame_count = 0

    # Time tracking for FPS calculation
    start_time = time.time()
    fps = 0

    while True:
        # Read a frame from the camera
        ret, img = cam.read()
        if not ret:
            print("[ERROR] Failed to capture image.")
            break

        frame_count += 1

        # Skip frames to speed up processing
        if frame_count % FRAME_SKIP != 0:
            continue

        # Resize the frame to reduce resolution (e.g., by half)
        scale_percent = 50  # Percentage of original size (adjust as needed)
        width = int(img.shape[1] * scale_percent / 100)
        height = int(img.shape[0] * scale_percent / 100)
        dim = (width, height)
        resized_img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)

        # Convert the resized frame to RGB (required by MTCNN)
        rgb_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)

        # Detect faces in the resized frame using MTCNN
        results = detector.detect_faces(rgb_img)

        # Process each detected face
        for result in results:
            x, y, w, h = result['box']
            x, y = max(0, x), max(0, y)  # Ensure bounding box is within frame boundaries
            face = rgb_img[y:y + h, x:x + w]

            # Resize the detected face to match training dimensions
            try:
                face_resized = cv2.resize(face, (150, 150))
                face_gray = cv2.cvtColor(face_resized, cv2.COLOR_RGB2GRAY)  # Convert to grayscale for recognizer

                # Predict the ID and confidence of the detected face
                id, confidence = recognizer.predict(face_gray)

                # Check if the prediction is reliable
                if confidence < CONFIDENCE_THRESHOLD:
                    name = names.get(str(id), "Unknown")
                    confidence_text = f"{round(100 - confidence)}%"  # Higher value means higher confidence
                else:
                    name = "Unknown"
                    confidence_text = "N/A"
            except Exception as e:
                name = "Unknown"
                confidence_text = "N/A"
                print(f"[ERROR] Failed to process face: {e}")

            # Scale back coordinates for drawing on the original frame
            x = int(x / (scale_percent / 100))
            y = int(y / (scale_percent / 100))
            w = int(w / (scale_percent / 100))
            h = int(h / (scale_percent / 100))

            # Draw a rectangle around the detected face
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Display the name and confidence on the image
            cv2.putText(img, name, (x + 5, y - 5), font, 1, (255, 255, 255), 2)
            cv2.putText(img, confidence_text, (x + 5, y + h - 5), font, 1, (255, 255, 0), 1)

        # Calculate and display FPS
        fps = frame_count / (time.time() - start_time)
        cv2.putText(img, f"FPS: {round(fps, 2)}", (10, 30), font, 1, (0, 255, 0), 2)

        # Display the original image with rectangles around faces
        cv2.imshow('camera', img)

        # Press Escape to exit the webcam / program
        k = cv2.waitKey(10) & 0xff
        if k == 27:  # Press 'ESC' to exit
            break

    print("\n[INFO] Exiting Program.")
    # Release the camera
    cam.release()
    # Close all OpenCV windows
    cv2.destroyAllWindows()
