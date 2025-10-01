# import numpy as np
# import json
# import cv2
# import os
# import tkinter as tk
# from tkinter import filedialog

# def create_directory(directory: str) -> None:
#     if not os.path.exists(directory):
#         os.makedirs(directory)

# def get_face_id(directory: str) -> int:
#     user_ids = []
#     for filename in os.listdir(directory):
#         try:
#             number = int(filename.split("-")[1])
#             user_ids.append(number)
#         except (IndexError, ValueError):
#             continue
#     user_ids = sorted(set(user_ids))
#     max_user_id = 1 if not user_ids else max(user_ids) + 1
#     for i in range(max_user_id):
#         if i not in user_ids:
#             return i
#     return max_user_id

# def save_name(face_id: int, face_name: str, filename: str) -> None:
#     names_json = {}
#     if os.path.exists(filename):
#         with open(filename, 'r') as fs:
#             names_json = json.load(fs)
#     names_json[face_id] = face_name
#     with open(filename, 'w') as fs:
#         json.dump(names_json, fs, ensure_ascii=False, indent=4)

# def process_image(file_path: str, face_id: int, directory: str, faceCascade, count: int) -> int:
#     try:
#         img = cv2.imread(file_path)
#         if img is None:
#             print(f"[ERROR] Could not read file: {file_path}")
#             return count

#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         faces = faceCascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

#         for (x, y, w, h) in faces:
#             count += 1
#             face_img = gray[y:y+h, x:x+w]
#             cv2.imwrite(f'./images/Users-{face_id}-{count}.jpg', face_img)
#             print(f"[INFO] Saved face from {file_path} as Users-{face_id}-{count}.jpg")

#         if not faces:
#             print(f"[WARNING] No faces detected in file: {file_path}")

#     except Exception as e:
#         print(f"[ERROR] Error processing file {file_path}: {e}")

#     return count

# if __name__ == '__main__':
#     directory = 'images'
#     cascade_classifier_filename = 'haarcascade_frontalface_default.xml'
#     names_json_filename = 'names.json'

#     create_directory(directory)

#     faceCascade = cv2.CascadeClassifier(cascade_classifier_filename)
#     if faceCascade.empty():
#         print(f"[ERROR] Could not load cascade classifier from {cascade_classifier_filename}.")
#         exit(1)
    
#     face_name = input('\nEnter user name and press <return> -->  ')
#     face_id = get_face_id(directory)
#     save_name(face_id, face_name, names_json_filename)

#     print("\nChoose an option:")
#     print("1. Take photo")
#     print("2. Add photo")
#     option = input("Enter 1 or 2: ")

#     if option == "1":
#         print('\n[INFO] Initializing face capture. Look at the camera and wait...')
#         cam = cv2.VideoCapture(0)
#         if not cam.isOpened():
#             print("[ERROR] Could not open video device.")
#             exit(1)
        
#         cam.set(3, 640)
#         cam.set(4, 480)
        
#         count = 0
#         while True:
#             ret, img = cam.read()
#             if not ret:
#                 print("[ERROR] Failed to capture image.")
#                 break

#             gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#             faces = faceCascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

#             for (x, y, w, h) in faces:
#                 cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
#                 count += 1
#                 face_img = gray[y:y+h, x:x+w]
#                 cv2.imwrite(f'./images/Users-{face_id}-{count}.jpg', face_img)
#                 cv2.imshow('image', img)

#             k = cv2.waitKey(100) & 0xff
#             if k == 27:
#                 print("\n[INFO] Program terminated by user.")
#                 break
#             elif count >= 80:
#                 print("\n[INFO] Collected 70 face samples.")
#                 break

#         cam.release()
#         cv2.destroyAllWindows()

#     elif option == "2":
#      print("\n[INFO] Add photo option selected.")
    
#     try:
#         root = tk.Tk()
#         root.withdraw()  # Hide the main tkinter window

#         # Force the file dialog to appear on top
#         root.attributes('-topmost', True)
        
#         print("[DEBUG] Tkinter initialized.")
        
#         # Allow the user to select multiple files, but limit to 10
#         file_paths = filedialog.askopenfilenames(
#             title="Select up to 10 image files",
#             filetypes=[("Image files", "*.jpg;*.jpeg;*.png"), ("All files", "*.*")]
#         )
        
#         if not file_paths:
#             print("[INFO] No files selected. Exiting option 2.")
#         elif len(file_paths) > 10:
#             print("[ERROR] You selected more than 10 files. Please select up to 10 images.")
#         else:
#             print(f"[INFO] Selected files: {file_paths}")
#             count = 0
#             for file_path in file_paths:
#                 count = process_image(file_path, face_id, directory, faceCascade, count)
#                 if count >= 10:
#                     print("\n[INFO] Reached the maximum limit of 10 processed images.")
#                     break

#     except Exception as e:
#         print(f"[ERROR] An error occurred while selecting files: {e}")

#     finally:
#         try:
#             root.destroy()
#         except Exception:
#             pass




import numpy as np
import json
import cv2
import os
import tkinter as tk
from tkinter import filedialog
from mtcnn import MTCNN  # Import MTCNN
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Constants
IMAGE_DIRECTORY = 'images'
NAMES_JSON_FILENAME = 'names.json'
IMAGE_SIZE = (150, 150)  # Standardized image size
MAX_IMAGES = 120  # Maximum number of images per user

# Create the images directory if it does not exist
def create_directory(directory: str) -> None:
    if not os.path.exists(directory):
        os.makedirs(directory)

# Get the next available face ID
def get_face_id(directory: str) -> int:
    user_ids = []
    for filename in os.listdir(directory):
        try:
            number = int(filename.split("-")[1])
            user_ids.append(number)
        except (IndexError, ValueError):
            continue
    user_ids = sorted(set(user_ids))
    max_user_id = 1 if not user_ids else max(user_ids) + 1
    for i in range(max_user_id):
        if i not in user_ids:
            return i
    return max_user_id

# Save the mapping of face ID to user name
def save_name(face_id: int, face_name: str, filename: str) -> None:
    names_json = {}
    if os.path.exists(filename):
        with open(filename, 'r') as fs:
            names_json = json.load(fs)
    names_json[face_id] = face_name
    with open(filename, 'w') as fs:
        json.dump(names_json, fs, ensure_ascii=False, indent=4)

# Perform image augmentation
def augment_image(image):
    augmented_images = [image]
    # Flip horizontally
    augmented_images.append(cv2.flip(image, 1))
    # Add slight rotations
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    for angle in [-10, 10]:
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        augmented_images.append(cv2.warpAffine(image, matrix, (w, h)))
    return augmented_images

# Process and save images
def process_image(file_path: str, face_id: int, detector, count: int) -> int:
    try:
        img = cv2.imread(file_path)
        if img is None:
            logging.error(f"Could not read file: {file_path}")
            return count

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        faces = detector.detect_faces(rgb_img)

        for face in faces:
            x, y, w, h = face['box']
            x, y = max(0, x), max(0, y)  # Ensure no negative values
            face_img = rgb_img[y:y + h, x:x + w]
            face_img = cv2.cvtColor(face_img, cv2.COLOR_RGB2GRAY)  # Convert to grayscale
            face_img = cv2.resize(face_img, IMAGE_SIZE)  # Resize to standard size

            # Perform augmentation and save images
            augmented_images = augment_image(face_img)
            for augmented_img in augmented_images:
                file_name = f'{IMAGE_DIRECTORY}/Users-{face_id}-{count}.jpg'
                while os.path.exists(file_name):
                    count += 1
                    file_name = f'{IMAGE_DIRECTORY}/Users-{face_id}-{count}.jpg'
                cv2.imwrite(file_name, augmented_img)
                logging.info(f"Saved face from {file_path} as Users-{face_id}-{count}.jpg")
                count += 1

        if not faces:
            logging.warning(f"No faces detected in file: {file_path}")

    except Exception as e:
        logging.error(f"Error processing file {file_path}: {e}")

    return count

if __name__ == '__main__':
    create_directory(IMAGE_DIRECTORY)

    # Initialize MTCNN detector
    detector = MTCNN()

    face_name = input('\nEnter user name and press <return> -->  ')
    face_id = get_face_id(IMAGE_DIRECTORY)
    save_name(face_id, face_name, NAMES_JSON_FILENAME)

    print("\nChoose an option:")
    print("1. Take photo")
    print("2. Add photo")
    option = input("Enter 1 or 2: ")

    if option == "1":
        print('\n[INFO] Initializing face capture. Look at the camera and wait...')
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            logging.error("Could not open video device.")
            exit(1)

        cam.set(3, 640)
        cam.set(4, 480)

        count = 0
        while True:
            ret, img = cam.read()
            if not ret:
                logging.error("Failed to capture image.")
                break

            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            faces = detector.detect_faces(rgb_img)

            for face in faces:
                x, y, w, h = face['box']
                x, y = max(0, x), max(0, y)  # Ensure no negative values
                face_img = rgb_img[y:y + h, x:x + w]
                face_img = cv2.cvtColor(face_img, cv2.COLOR_RGB2GRAY)  # Convert to grayscale
                face_img = cv2.resize(face_img, IMAGE_SIZE)  # Resize to standard size

                # Perform augmentation and save images
                augmented_images = augment_image(face_img)
                for augmented_img in augmented_images:
                    file_name = f'{IMAGE_DIRECTORY}/Users-{face_id}-{count}.jpg'
                    while os.path.exists(file_name):
                        count += 1
                        file_name = f'{IMAGE_DIRECTORY}/Users-{face_id}-{count}.jpg'
                    cv2.imwrite(file_name, augmented_img)
                    logging.info(f"Saved face as Users-{face_id}-{count}.jpg")
                    count += 1

                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.imshow('image', img)

            k = cv2.waitKey(300) & 0xff
            if k == 27:
                print("\n[INFO] Program terminated by user.")
                break
            elif count >= 120:
                print("\n[INFO] Collected 80 face samples.")
                break

        cam.release()
        cv2.destroyAllWindows()

    elif option == "2":
        print("\n[INFO] Add photo option selected.")
        try:
            root = tk.Tk()
            root.withdraw()  # Hide the main tkinter window
            root.attributes('-topmost', True)  # Bring file dialog to the front

            file_paths = filedialog.askopenfilenames(
                title="Select image files",
                filetypes=[("Image files", "*.jpg;*.jpeg;*.png"), ("All files", "*.*")]
            )

            if not file_paths:
                logging.info("No files selected. Exiting option 2.")
            else:
                logging.info(f"Selected files: {file_paths}")
                count = 0
                for file_path in file_paths:
                    count = process_image(file_path, face_id, detector, count)

        except Exception as e:
            logging.error(f"An error occurred while selecting files: {e}")

        finally:
            try:
                root.destroy()
            except Exception:
                pass

