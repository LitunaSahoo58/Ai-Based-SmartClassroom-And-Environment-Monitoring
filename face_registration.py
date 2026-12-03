import cv2
import os
import re

# Create dataset folder
DATASET = "dataset"
os.makedirs(DATASET, exist_ok=True)

# Load face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Student details
name = input("Enter Student Name: ").strip()
roll = input("Enter Roll Number: ").strip()

if not name or not re.fullmatch(r"[A-Za-z0-9_-]+", roll):
    print("Invalid student name or roll number.")
    exit()

# Create student folder
folder = os.path.join(DATASET, roll)

if os.path.exists(folder):
    if os.listdir(folder):
        print("Student face images already exist.")
        exit()
else:
    os.makedirs(folder)

# Open webcam
# Use the same camera index that worked in face_detection.py
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Webcam not detected!")
    exit()

count = 0

print("Face Registration Started")
print("Look at the camera.")
print("Press Q to stop.")

while count < 30:

    ret, frame = camera.read()

    if not ret:
        print("Camera error!")
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        1.2,
        5,
        minSize=(100, 100)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        count += 1

        image_path = os.path.join(
            folder,
            f"{count}.jpg"
        )

        cv2.imwrite(image_path, face)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {count}/30",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        break

    cv2.imshow(
        "Student Face Registration",
        frame
    )

    if cv2.waitKey(150) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print(f"Registration completed: {count} images saved.")