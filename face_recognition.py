import cv2
import json
import sqlite3
from datetime import datetime

# Load AI face recognition model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

# Load student labels
with open("labels.json", "r") as file:
    labels = json.load(file)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Connect database
conn = sqlite3.connect("classroom.db")

students = conn.execute(
    "SELECT id, roll, name FROM students"
).fetchall()

student_data = {
    str(roll): (student_id, name)
    for student_id, roll, name in students
}

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Webcam not detected!")
    conn.close()
    exit()

print("AI Automatic Attendance Started")
print("Press Q to exit")

# Store attendance status during camera session
attendance_status = {}

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        1.1,
        5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (200, 200)
        )

        label, confidence = recognizer.predict(face)

        roll = labels.get(str(label))

        if confidence < 70 and roll in student_data:

            student_id, name = student_data[roll]

            if roll not in attendance_status:

                today = datetime.now().strftime("%Y-%m-%d")
                current_time = datetime.now().strftime("%H:%M:%S")

                cursor = conn.execute("""
                    INSERT OR IGNORE INTO attendance
                    (student_id, date, time, status)
                    VALUES (?, ?, ?, ?)
                """, (
                    student_id,
                    today,
                    current_time,
                    "Present"
                ))

                conn.commit()

                if cursor.rowcount == 1:
                    attendance_status[roll] = "Attendance Marked"
                else:
                    attendance_status[roll] = "Already Marked"

            status = attendance_status[roll]

            display_text = f"{name} - {roll}"
            color = (0, 255, 0)

        else:

            display_text = "Unknown Person"
            status = "Not Registered"
            color = (0, 0, 255)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            color,
            2
        )

        cv2.putText(
            frame,
            display_text,
            (x, y-35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.putText(
            frame,
            status,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    cv2.imshow(
        "AI Smart Classroom Attendance",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
conn.close()
cv2.destroyAllWindows()

print("Attendance session completed!")