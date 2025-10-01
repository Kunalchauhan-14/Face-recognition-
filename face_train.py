import os
import json
import numpy as np
import cv2
from PIL import Image
from mtcnn import MTCNN  # Import MTCNN for better face detection

if __name__ == "__main__":
    # Directory path where the face images are stored
    path = './images/'
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = MTCNN()  # Initialize MTCNN detector

    print("\n[INFO] Training faces. Please wait...")

    def getImagesAndLabels(path):
        """
        Extract face samples and corresponding labels from images stored in the directory.

        Parameters:
            path (str): Path to the directory containing face images.

        Returns:
            list: List of face samples.
            list: List of corresponding numeric IDs.
        """
        faceSamples = []
        ids = []

        for file in os.listdir(path):
            try:
                # Check if the file matches the naming pattern "Users-{face_id}-{count}.jpg"
                if not file.startswith("Users-") or not file.endswith(".jpg"):
                    print(f"[WARNING] Skipping invalid file: {file}")
                    continue

                imagePath = os.path.join(path, file)
                face_id = int(file.split("-")[1])  # Extract numeric face_id from the filename

                # Load the image and convert it to RGB (MTCNN requires RGB)
                img = Image.open(imagePath).convert('RGB')
                img_numpy = np.array(img, 'uint8')

                # Detect faces using MTCNN
                results = detector.detect_faces(img_numpy)

                for result in results:
                    x, y, w, h = result['box']
                    x, y = max(0, x), max(0, y)  # Ensure coordinates are non-negative
                    face = img_numpy[y:y+h, x:x+w]

                    # Resize face to a consistent size (e.g., 150x150)
                    face_resized = cv2.resize(face, (150, 150))

                    # Convert to grayscale for training
                    face_gray = cv2.cvtColor(face_resized, cv2.COLOR_RGB2GRAY)
                    faceSamples.append(face_gray)
                    ids.append(face_id)

            except Exception as e:
                print(f"[ERROR] Error processing file {file}: {e}")

        return faceSamples, ids

    def augment_image(image):
        """
        Perform image augmentation to improve model robustness.

        Parameters:
            image (numpy.ndarray): Grayscale image.

        Returns:
            list: List of augmented images.
        """
        augmented_images = [image]

        # Flip the image horizontally
        augmented_images.append(cv2.flip(image, 1))

        # Rotate the image slightly
        (h, w) = image.shape
        center = (w // 2, h // 2)
        for angle in [-10, 10]:
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            augmented_images.append(cv2.warpAffine(image, matrix, (w, h)))

        # Add random noise
        noise = np.random.normal(0, 10, image.shape).astype(np.uint8)
        augmented_images.append(cv2.add(image, noise))

        # Zoom the image slightly
        scale = 1.1  # 10% zoom
        M = cv2.getRotationMatrix2D(center, 0, scale)
        zoomed = cv2.warpAffine(image, M, (w, h))
        augmented_images.append(zoomed)

        return augmented_images

    # Load face samples and corresponding IDs
    faces, ids = getImagesAndLabels(path)

    # Augment training data
    augmented_faces = []
    augmented_ids = []
    for face, face_id in zip(faces, ids):
        for augmented_face in augment_image(face):
            augmented_faces.append(augmented_face)
            augmented_ids.append(face_id)

    if not augmented_faces or not augmented_ids:
        print("[ERROR] No faces or IDs found for training. Exiting...")
        exit(1)

    # Train the recognizer
    recognizer.train(augmented_faces, np.array(augmented_ids))

    # Save the trained model
    recognizer.write('trainer.yml')

    # Load names from names.json to map IDs back to names
    try:
        with open('names.json', 'r') as f:
            names = json.load(f)

        # Save the mapping of IDs to names for reference
        with open('id_name_mapping.txt', 'w') as f:
            for face_id, name in names.items():
                f.write(f"{face_id},{name}\n")
    except FileNotFoundError:
        print("[WARNING] 'names.json' not found. ID-to-name mapping not saved.")

    print(f"\n[INFO] {len(set(ids))} unique faces trained (after augmentation: {len(augmented_faces)} samples). Exiting program.")




# import os
# import json
# import numpy as np
# import cv2
# from PIL import Image
# from mtcnn import MTCNN  # Import MTCNN for better face detection

# if __name__ == "__main__":
#     # Directory path where the face images are stored
#     path = './images/'
#     recognizer = cv2.face.LBPHFaceRecognizer_create()
#     detector = MTCNN()  # Initialize MTCNN detector

#     print("\n[INFO] Training faces. Please wait...")

#     def getImagesAndLabels(path):
#         """
#         Extract face samples and corresponding labels from images stored in the directory.

#         Parameters:
#             path (str): Path to the directory containing face images.

#         Returns:
#             list: List of face samples.
#             list: List of corresponding numeric IDs.
#         """
#         faceSamples = []
#         ids = []

#         for file in os.listdir(path):
#             try:
#                 # Check if the file matches the naming pattern "Users-{face_id}-{count}.jpg"
#                 if not file.startswith("Users-") or not file.endswith(".jpg"):
#                     print(f"[WARNING] Skipping invalid file: {file}")
#                     continue

#                 imagePath = os.path.join(path, file)
#                 face_id = int(file.split("-")[1])  # Extract numeric face_id from the filename

#                 # Load the image and convert it to RGB (MTCNN requires RGB)
#                 img = Image.open(imagePath).convert('RGB')
#                 img_numpy = np.array(img, 'uint8')

#                 # Detect faces using MTCNN
#                 results = detector.detect_faces(img_numpy)

#                 for result in results:
#                     x, y, w, h = result['box']
#                     x, y = max(0, x), max(0, y)  # Ensure coordinates are non-negative
#                     face = img_numpy[y:y+h, x:x+w]

#                     # Resize face to a consistent size (e.g., 150x150)
#                     face_resized = cv2.resize(face, (150, 150))

#                     # Convert to grayscale for training
#                     face_gray = cv2.cvtColor(face_resized, cv2.COLOR_RGB2GRAY)
#                     faceSamples.append(face_gray)
#                     ids.append(face_id)

#             except Exception as e:
#                 print(f"[ERROR] Error processing file {file}: {e}")

#         return faceSamples, ids

#     def augment_image(image):
#         """
#         Perform image augmentation to improve model robustness.

#         Parameters:
#             image (numpy.ndarray): Grayscale image.

#         Returns:
#             list: List of augmented images.
#         """
#         augmented_images = [image]

#         # Flip the image horizontally
#         augmented_images.append(cv2.flip(image, 1))

#         # Rotate the image slightly
#         (h, w) = image.shape
#         center = (w // 2, h // 2)
#         for angle in [-10, 10]:
#             matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
#             augmented_images.append(cv2.warpAffine(image, matrix, (w, h)))

#         # Add random noise
#         noise = np.random.normal(0, 10, image.shape).astype(np.uint8)
#         augmented_images.append(cv2.add(image, noise))

#         # Zoom the image slightly
#         scale = 1.1  # 10% zoom
#         M = cv2.getRotationMatrix2D(center, 0, scale)
#         zoomed = cv2.warpAffine(image, M, (w, h))
#         augmented_images.append(zoomed)

#         return augmented_images

#     # Load face samples and corresponding IDs
#     faces, ids = getImagesAndLabels(path)

#     # Augment training data
#     augmented_faces = []
#     augmented_ids = []
#     for face, face_id in zip(faces, ids):
#         for augmented_face in augment_image(face):
#             augmented_faces.append(augmented_face)
#             augmented_ids.append(face_id)

#     if not augmented_faces or not augmented_ids:
#         print("[ERROR] No faces or IDs found for training. Exiting...")
#         exit(1)

#     # Train the recognizer
#     recognizer.train(augmented_faces, np.array(augmented_ids))

#     # Save the trained model
#     recognizer.write('trainer.yml')

#     # Load names from names.json to map IDs back to names
#     try:
#         with open('names.json', 'r') as f:
#             names = json.load(f)

#         # Save the mapping of IDs to names for reference
#         with open('id_name_mapping.txt', 'w') as f:
#             for face_id, name in names.items():
#                 f.write(f"{face_id},{name}\n")
#     except FileNotFoundError:
#         print("[WARNING] 'names.json' not found. ID-to-name mapping not saved.")

#     print(f"\n[INFO] {len(set(ids))} unique faces trained (after augmentation: {len(augmented_faces)} samples). Exiting program.")
