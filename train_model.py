import cv2
import os
import json
import numpy as np

DATASET = "dataset"

faces = []
labels = []
label_map = {}

if not hasattr(cv2, "face"):
    print("OpenCV face module is missing!")
    exit()

os.makedirs(DATASET, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()

label_id = 0

for roll in sorted(os.listdir(DATASET)):

    folder = os.path.join(DATASET, roll)

    if not os.path.isdir(folder):
        continue

    student_images = []

    for image_name in os.listdir(folder):

        image_path = os.path.join(folder, image_name)

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            continue

        image = cv2.resize(image, (200, 200))

        student_images.append(image)

    if len(student_images) == 0:
        print("Skipping empty folder:", roll)
        continue

    print("Training student:", roll)

    label_map[label_id] = roll

    for image in student_images:
        faces.append(image)
        labels.append(label_id)

    label_id += 1


if len(faces) == 0:

    for file in ["trainer.yml", "labels.json"]:
        if os.path.exists(file):
            os.remove(file)

    print("No face images found. Model cleared.")
    exit()


recognizer.train(
    faces,
    np.array(labels, dtype=np.int32)
)

recognizer.save("trainer.yml")

with open("labels.json", "w") as file:
    json.dump(label_map, file)

print("\nAI MODEL TRAINED SUCCESSFULLY!")
print("Total face images:", len(faces))
print("Total students:", len(label_map))