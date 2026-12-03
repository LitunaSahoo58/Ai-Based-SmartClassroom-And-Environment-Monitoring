from flask import Flask, render_template_string, request, redirect, jsonify
import sqlite3
import cv2
import os
import json
import base64
import shutil
import subprocess
import sys
import numpy as np
from datetime import datetime

app = Flask(__name__)

DB_NAME = "classroom.db"
DATASET = "dataset"

recognizer = None
labels = {}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


# ---------------- DATABASE ----------------

def get_db():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            roll TEXT UNIQUE NOT NULL,
            department TEXT NOT NULL
        )
    """)

    # Add class_name to older databases without deleting existing student data.
    student_columns = [row["name"] for row in conn.execute("PRAGMA table_info(students)").fetchall()]
    if "class_name" not in student_columns:
        conn.execute("ALTER TABLE students ADD COLUMN class_name TEXT NOT NULL DEFAULT 'MCA'")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            date TEXT,
            time TEXT,
            status TEXT,
            FOREIGN KEY(student_id) REFERENCES students(id),
            UNIQUE(student_id, date)
        )
    """)

    # Admin-managed class calendar: each row represents one scheduled class.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS class_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name TEXT NOT NULL,
            session_date TEXT NOT NULL,
            UNIQUE(class_name, session_date)
        )
    """)

    conn.commit()
    conn.close()

    os.makedirs(DATASET, exist_ok=True)


# ---------------- AI MODEL ----------------

def load_model():
    global recognizer, labels

    if not os.path.exists("trainer.yml"):
        recognizer = None
        labels = {}
        return False

    if not os.path.exists("labels.json"):
        recognizer = None
        labels = {}
        return False

    try:
        new_recognizer = cv2.face.LBPHFaceRecognizer_create()
        new_recognizer.read("trainer.yml")

        with open("labels.json", "r") as file:
            new_labels = json.load(file)

        recognizer = new_recognizer
        labels = new_labels

        return True

    except Exception as error:
        print("Model loading error:", error)
        recognizer = None
        labels = {}
        return False



def is_face_registered(roll):
    """A student is registered after at least 15 valid face images exist."""
    folder = os.path.join(DATASET, str(roll))
    if not os.path.isdir(folder):
        return False

    images = [
        name for name in os.listdir(folder)
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    return len(images) >= 15


def face_image_count(roll):
    folder = os.path.join(DATASET, str(roll))
    if not os.path.isdir(folder):
        return 0
    return len([
        name for name in os.listdir(folder)
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    ])


def find_duplicate_face(face, current_roll):
    """Compare a new registration face against every other registered student.
    Returns the other student's roll and distance, or (None, None).
    LBPH is a demo-level matcher; a human/admin check is still recommended.
    """
    images, image_labels, label_to_roll = [], [], {}
    next_label = 0
    for folder_roll in os.listdir(DATASET):
        folder = os.path.join(DATASET, folder_roll)
        if folder_roll == str(current_roll) or not os.path.isdir(folder):
            continue
        for filename in os.listdir(folder):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            image = cv2.imread(os.path.join(folder, filename), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            image = cv2.resize(image, (200, 200))
            images.append(image)
            image_labels.append(next_label)
            label_to_roll[next_label] = str(folder_roll)
        if next_label in label_to_roll:
            next_label += 1
    if len(images) < 1 or len(set(image_labels)) < 1:
        return None, None
    try:
        checker = cv2.face.LBPHFaceRecognizer_create()
        checker.train(images, np.array(image_labels, dtype=np.int32))
        predicted_label, distance = checker.predict(cv2.resize(face, (200, 200)))
        matched_roll = label_to_roll.get(int(predicted_label))
        # Smaller LBPH distance means a closer match. Use a stricter threshold
        # than the attendance threshold to reduce false duplicate rejections.
        if matched_roll and distance < 55:
            return matched_roll, float(distance)
    except Exception as error:
        print("Duplicate face check error:", error)
    return None, None


def train_model():
    result = subprocess.run(
        [sys.executable, "train_model.py"],
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        load_model()
        return True, result.stdout

    return False, result.stderr or result.stdout


# ---------------- DASHBOARD ----------------

html = """
<!DOCTYPE html>
<html>
<head>

<title>AI Smart Classroom</title>

<style>

body {
    margin: 0;
    font-family: Arial;
    background: #f1f5f9;
}

.sidebar {
    width: 230px;
    height: 100vh;
    background: #172554;
    position: fixed;
    padding: 20px;
    color: white;
    box-sizing: border-box;
}

.sidebar a {
    display: block;
    color: white;
    padding: 15px;
    text-decoration: none;
}

.sidebar a:hover {
    background: #2563eb;
}

.main {
    margin-left: 250px;
    padding: 30px;
}

.card {
    background: white;
    padding: 25px;
    border-radius: 10px;
    margin-bottom: 20px;
}

input {
    padding: 12px;
    width: 90%;
    margin: 10px 0;
    border: 1px solid #ccc;
    border-radius: 5px;
}

button {
    background: #2563eb;
    color: white;
    padding: 10px 15px;
    border: none;
    border-radius: 5px;
    cursor: pointer;
    margin: 3px;
}

button:hover {
    opacity: 0.85;
}

.delete {
    background: #dc2626;
}

.face {
    background: #0891b2;
}

.scan {
    background: #15803d;
}

table {
    width: 100%;
    border-collapse: collapse;
}

th, td {
    padding: 13px;
    border-bottom: 1px solid #ddd;
    text-align: left;
}

th {
    background: #dbeafe;
}

.present {
    color: green;
    font-weight: bold;
}

.not-present {
    color: #64748b;
}

.message {
    background: #dcfce7;
    padding: 12px;
    margin-bottom: 15px;
}

#cameraArea {
    display: none;
    position: fixed;
    inset: 0;
    z-index: 1000;
    background: rgba(15, 23, 42, 0.88);
    align-items: center;
    justify-content: center;
    padding: 20px;
    box-sizing: border-box;
}

.cameraBox {
    background: white;
    padding: 24px;
    border-radius: 14px;
    width: min(760px, 95vw);
    text-align: center;
}

video {
    width: 100%;
    max-width: 640px;
    background: black;
    border-radius: 10px;
}

#cameraStatus {
    font-weight: bold;
    margin: 12px 0;
}

</style>

</head>

<body>

<div class="sidebar">

<h2>Smart Classroom</h2>

<a href="/">Dashboard</a>
<a href="#register">Register Student</a>
<a href="#students">Students / Classes</a>
<a href="#camera">AI Camera</a>
<a href="#attendance">Attendance</a>
<a href="#history">History</a>

</div>


<div class="main">

<h1>AI Smart Classroom Management System</h1>

<div style="display:flex; justify-content:flex-end; margin-bottom:15px;">
<form action="/reset_all" method="POST"
onsubmit="return confirm('WARNING: This will permanently delete ALL students, attendance records, registered face images, and the trained AI model. Continue?');">
<button class="delete" type="submit">Reset All Project Data</button>
</form>
</div>

{% if message %}
<div class="message">{{ message }}</div>
{% endif %}


<div class="card">

<h2>Total Students: {{ total }}</h2>
<h2>Present Today: <span id="presentCount">{{ present }}</span></h2>
<h2>Attendance Percentage: <span id="attendancePercentage">{{ percentage }}</span>%</h2>

</div>


<div class="card" id="register">

<h2>Student Registration</h2>

<form action="/add_student" method="POST">

<input name="name" placeholder="Student Name" required>

<input name="roll" placeholder="Roll Number" required>

<input name="department" placeholder="Department" required>
<input name="class_name" placeholder="Class / Semester (e.g. MCA 1st Semester)" required>

<br>

<button type="submit">Register Student</button>

</form>

</div>


<div class="card" id="students">

<h2>Registered Students</h2>
<form method="GET" action="/" style="margin-bottom:15px;">
    <label>Filter by class:</label>
    <select name="class_name" onchange="this.form.submit()" style="padding:10px;">
        <option value="">All Classes</option>
        {% for c in classes %}
        <option value="{{ c }}" {% if selected_class == c %}selected{% endif %}>{{ c }}</option>
        {% endfor %}
    </select>
    <a href="/"><button type="button">Clear Filter</button></a>
</form>

<table>

<tr>
<th>Roll</th>
<th>Name</th>
<th>Department</th>
<th>Class / Semester</th>
<th>Student Record</th>
<th>Face Registration</th>
<th>Delete</th>
</tr>

{% for s in students %}

<tr>

<td>{{ s.roll }}</td>
<td>{{ s.name }}</td>
<td>{{ s.department }}</td>
<td>{{ s.class_name }}</td>
<td><a href="/student/{{ s.id }}"><button type="button">View / Edit Record</button></a></td>

<td>

{% if s.face_registered %}
    <span class="present">Face Registered ✓</span>
{% else %}
    <button class="face"
    onclick="startRegistration('{{ s.roll }}', '{{ s.name }}')">
    Register Face
    </button>
{% endif %}

</td>

<td>

<form action="/delete_student/{{ s.id }}"
method="POST"
onsubmit="return confirm('Permanently delete {{ s.name }} ({{ s.roll }}) and all attendance records?');">

<button class="delete" type="submit">
Delete
</button>

</form>

</td>

</tr>

{% endfor %}

</table>

</div>


<div class="card" id="camera">

<h2>AI Face Recognition Camera</h2>

<p>
Use the buttons below to register faces or scan attendance.
Allow camera permission when your browser asks.
</p>

<button class="scan" onclick="startScanning()">
Start Camera & Scan Attendance
</button>

<button onclick="stopCamera()">
Stop Camera
</button>

<button onclick="trainAI()">
Train AI Model
</button>

<div id="cameraArea">

<div class="cameraBox">
    <h3 id="cameraTitle">Camera</h3>

    <video id="video" autoplay playsinline></video>

    <canvas id="canvas" style="display:none;"></canvas>

    <p id="cameraStatus">Waiting for camera...</p>

    <button onclick="stopCamera()">Close Camera</button>
</div>

</div>

</div>


<div class="card" id="attendance">

<h2>Today's Attendance</h2>

<table>

<tr>
<th>Roll</th>
<th>Name</th>
<th>Status</th>
</tr>

{% for s in students %}

<tr id="attendance-row-{{ s.roll }}">

<td>{{ s.roll }}</td>
<td>{{ s.name }}</td>

<td id="attendance-status-{{ s.roll }}">

{% if s.id in marked_ids %}

<span class="present">Present ✓</span>

{% else %}

<span class="not-present">Not Marked</span>

{% endif %}

</td>

</tr>

{% endfor %}

</table>

</div>


<div class="card" id="history">

<h2>Attendance History</h2>

<table>

<thead>
<tr>
<th>Student Name</th>
<th>Roll Number</th>
<th>Date</th>
<th>Time</th>
<th>Status</th>
</tr>
</thead>

<tbody id="commonHistoryBody">
{% for a in records %}
<tr>
<td>{{ a.name }}</td>
<td>{{ a.roll }}</td>
<td>{{ a.date }}</td>
<td>{{ a.time }}</td>
<td class="present">{{ a.status }}</td>
</tr>
{% else %}
<tr><td colspan="5">No attendance records yet.</td></tr>
{% endfor %}
</tbody>

</table>

</div>

</div>


<script>

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const cameraArea = document.getElementById("cameraArea");
const cameraStatus = document.getElementById("cameraStatus");

let cameraStream = null;
let cameraMode = null;
let scanTimer = null;
let busy = false;


async function openCamera() {

    try {

        if (!navigator.mediaDevices ||
            !navigator.mediaDevices.getUserMedia) {

            alert("Camera is not supported. Open this website using localhost.");
            return false;
        }

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: 640,
                height: 480
            },
            audio: false
        });

        video.srcObject = cameraStream;

        cameraArea.style.display = "flex";

        await video.play();

        return true;

    } catch (error) {

        alert("Camera error: " + error.message);
        return false;
    }
}


function captureFrame() {

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    return canvas.toDataURL("image/jpeg", 0.85);
}


async function startRegistration(roll, name) {

    stopCamera();
    cameraMode = "register";

    document.getElementById("cameraTitle").innerText =
        "Face Registration: " + name + " (" + roll + ")";

    if (!await openCamera()) return;

    cameraStatus.innerText =
        "Look directly at the camera. Capturing 15 face images...";

    let count = 0;
    let attempts = 0;

    while (count < 15 && attempts < 90 && cameraMode === "register") {

        attempts++;
        await new Promise(resolve => setTimeout(resolve, 350));

        if (video.readyState < 2) continue;

        try {
            const response = await fetch(
                "/api/register_face/" + encodeURIComponent(roll),
                {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({image: captureFrame()})
                }
            );

            const data = await response.json();

            if (data.success) {
                count++;
                if (data.complete) count = 15;
                cameraStatus.innerText =
                    "Images captured: " + count + " / 15";
            } else {
                cameraStatus.innerText = data.message;
            }

        } catch (error) {
            cameraStatus.innerText = "Connection error: " + error.message;
            break;
        }
    }

    if (cameraMode !== "register") return;

    if (count >= 15) {
        cameraStatus.innerText =
            "15 images captured. Training the AI model...";

        const trained = await trainAI();

        if (trained) {
            cameraStatus.innerText =
                "Face Registered Successfully ✓";
            setTimeout(() => {
                stopCamera();
                window.location.reload();
            }, 1800);
        }
    } else {
        cameraStatus.innerText =
            "Only " + count + " images captured. Please try again.";
    }
}

async function refreshCommonAttendanceHistory() {
    try {
        const response = await fetch("/api/attendance_history");
        const data = await response.json();
        const body = document.getElementById("commonHistoryBody");
        if (!body || !data.success) return;

        body.innerHTML = "";
        if (!data.records.length) {
            body.innerHTML = '<tr><td colspan="5">No attendance records yet.</td></tr>';
            return;
        }

        data.records.forEach(record => {
            const row = document.createElement("tr");
            [record.name, record.roll, record.date, record.time, record.status]
                .forEach((value, index) => {
                    const cell = document.createElement("td");
                    cell.textContent = value || "";
                    if (index === 4 && record.status === "Present") {
                        cell.className = "present";
                    }
                    row.appendChild(cell);
                });
            body.appendChild(row);
        });
    } catch (error) {
        console.error("Could not refresh attendance history:", error);
    }
}


async function startScanning() {

    stopCamera();

    cameraMode = "scan";

    document.getElementById("cameraTitle").innerText =
        "Automatic Attendance Scanner";

    if (!await openCamera()) return;

    if (!await checkModel()) {
        cameraStatus.innerText =
            "Please register student faces and train the AI model first.";
        return;
    }

    cameraStatus.innerText = "Scanning faces...";

    scanTimer = setInterval(scanFrame, 800);

}


async function checkModel() {

    const response = await fetch("/api/model_status");
    const data = await response.json();

    return data.ready;
}


async function scanFrame() {

    if (busy || cameraMode !== "scan") return;
    if (video.readyState < 2) return;

    busy = true;

    try {
        const response = await fetch("/api/scan_frame", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({image: captureFrame()})
        });

        const data = await response.json();
        cameraStatus.innerText = data.message || "Scanning...";

        if (data.recognized && data.recognized.length > 0) {
            data.recognized.forEach(student => {
                const statusCell = document.getElementById(
                    "attendance-status-" + student.roll
                );

                if (statusCell) {
                    statusCell.innerHTML =
                        '<span class="present">Present ✓</span>';
                }
            });

            if (data.newly_marked > 0) {
                const countElement = document.getElementById("presentCount");
                const percentageElement =
                    document.getElementById("attendancePercentage");

                if (countElement) {
                    countElement.innerText = data.present_count;
                }
                if (percentageElement) {
                    percentageElement.innerText = data.percentage;
                }
            }

            // Refresh the common dashboard history immediately after recognition.
            await refreshCommonAttendanceHistory();

            // Stop after recognizing a student, whether newly marked or already present.
            if (scanTimer) {
                clearInterval(scanTimer);
                scanTimer = null;
            }
            cameraStatus.innerText = data.message || "Attendance checked.";
            setTimeout(() => stopCamera(), 1200);
        }

    } catch (error) {
        cameraStatus.innerText = "Scanning error: " + error.message;
    } finally {
        busy = false;
    }
}

async function trainAI() {

    cameraStatus.innerText = "Training AI model. Please wait...";

    try {

        const response = await fetch("/api/train", {
            method: "POST"
        });

        const data = await response.json();

        cameraStatus.innerText = data.message;
        return data.success === true;

    } catch (error) {

        cameraStatus.innerText = "Training failed: " + error.message;
        return false;

    }

}


function stopCamera() {

    cameraMode = null;

    if (scanTimer) {
        clearInterval(scanTimer);
        scanTimer = null;
    }

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => track.stop());

        cameraStream = null;
    }

    video.srcObject = null;

    cameraArea.style.display = "none";

    busy = false;

}

</script>

</body>
</html>
"""


# ---------------- DASHBOARD ROUTE ----------------

@app.route("/")
def home():

    conn = get_db()

    selected_class = request.args.get("class_name", "").strip()
    classes = [row["class_name"] for row in conn.execute(
        "SELECT DISTINCT class_name FROM students ORDER BY class_name"
    ).fetchall()]

    if selected_class:
        student_rows = conn.execute(
            "SELECT * FROM students WHERE class_name=? ORDER BY id DESC",
            (selected_class,)
        ).fetchall()
    else:
        student_rows = conn.execute(
            "SELECT * FROM students ORDER BY id DESC"
        ).fetchall()

    students = [
        {
            "id": row["id"],
            "name": row["name"],
            "roll": row["roll"],
            "department": row["department"],
            "class_name": row["class_name"],
            "face_registered": is_face_registered(row["roll"])
        }
        for row in student_rows
    ]

    records = conn.execute("""
        SELECT students.name, students.roll,
               attendance.date, attendance.time,
               attendance.status
        FROM attendance
        JOIN students
        ON students.id = attendance.student_id
        ORDER BY attendance.id DESC
    """).fetchall()

    today = datetime.now().strftime("%Y-%m-%d")

    present = conn.execute(
        "SELECT COUNT(*) FROM attendance WHERE date=?",
        (today,)
    ).fetchone()[0]

    total = len(students)

    percentage = round((present / total) * 100, 2) if total else 0

    marked_ids = [
        row["student_id"]
        for row in conn.execute(
            "SELECT student_id FROM attendance WHERE date=?",
            (today,)
        ).fetchall()
    ]

    conn.close()

    return render_template_string(
        html,
        students=students,
        records=records,
        total=total,
        present=present,
        percentage=percentage,
        marked_ids=marked_ids,
        classes=classes,
        selected_class=selected_class,
        message=request.args.get("message", "")
    )


# ---------------- ADD STUDENT ----------------

@app.route("/add_student", methods=["POST"])
def add_student():

    name = request.form["name"].strip()
    roll = request.form["roll"].strip()
    department = request.form["department"].strip()
    class_name = request.form.get("class_name", "MCA").strip() or "MCA"

    conn = get_db()

    try:

        conn.execute("""
            INSERT INTO students (name, roll, department, class_name)
            VALUES (?, ?, ?, ?)
        """, (name, roll, department, class_name))

        conn.commit()

    except sqlite3.IntegrityError:

        conn.close()

        return redirect("/?message=Roll+number+already+exists")

    conn.close()

    return redirect("/?message=Student+registered+successfully")


# ---------------- DELETE STUDENT ----------------

@app.route("/delete_student/<int:student_id>", methods=["POST"])
def delete_student(student_id):

    conn = get_db()

    student = conn.execute(
        "SELECT roll FROM students WHERE id=?",
        (student_id,)
    ).fetchone()

    if student is None:
        conn.close()
        return redirect("/?message=Student+not+found")

    roll = student["roll"]

    conn.execute(
        "DELETE FROM attendance WHERE student_id=?",
        (student_id,)
    )

    conn.execute(
        "DELETE FROM students WHERE id=?",
        (student_id,)
    )

    conn.commit()
    conn.close()

    folder = os.path.join(DATASET, roll)

    if os.path.isdir(folder):
        shutil.rmtree(folder)

    success, output = train_model()

    if success:
        message = "Student+and+face+data+permanently+deleted"
    else:
        message = "Student+deleted+but+model+needs+retraining"

    return redirect("/?message=" + message)


# ---------------- RESET ALL PROJECT DATA ----------------

@app.route("/reset_all", methods=["POST"])
def reset_all():
    """Clear all demo data while keeping the application and database structure."""
    global recognizer, labels

    conn = get_db()
    conn.execute("DELETE FROM attendance")
    conn.execute("DELETE FROM students")
    conn.execute("DELETE FROM class_sessions")
    # Reset SQLite auto-increment counters so the demo starts cleanly.
    conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('students', 'attendance')")
    conn.commit()
    conn.close()

    # Remove all registered face images.
    if os.path.isdir(DATASET):
        shutil.rmtree(DATASET)
    os.makedirs(DATASET, exist_ok=True)

    # Remove the trained model and label mapping.
    for model_file in ("trainer.yml", "labels.json"):
        if os.path.isfile(model_file):
            os.remove(model_file)

    recognizer = None
    labels = {}

    return redirect("/?message=All+project+data+has+been+reset+successfully")


# ---------------- MANUAL ATTENDANCE ----------------

@app.route("/mark_attendance/<int:student_id>", methods=["POST"])
def mark_attendance(student_id):

    conn = get_db()

    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    try:

        conn.execute("""
            INSERT INTO attendance
            (student_id, date, time, status)
            VALUES (?, ?, ?, ?)
        """, (student_id, today, current_time, "Present"))

        conn.commit()

        message = "Attendance marked successfully"

    except sqlite3.IntegrityError:

        message = "Attendance already marked today"

    conn.close()

    return redirect("/?message=" + message.replace(" ", "+"))


# ---------------- IMAGE DECODING ----------------

def decode_image(data):

    if not data or "," not in data:
        return None

    try:

        encoded = data.split(",", 1)[1]

        image_bytes = base64.b64decode(encoded)

        array = np.frombuffer(image_bytes, np.uint8)

        return cv2.imdecode(array, cv2.IMREAD_COLOR)

    except Exception:
        return None


# ---------------- REGISTER FACE ----------------

@app.route("/api/register_face/<roll>", methods=["POST"])
def register_face(roll):

    conn = get_db()

    student = conn.execute(
        "SELECT id FROM students WHERE roll=?",
        (roll,)
    ).fetchone()

    conn.close()

    if student is None:
        return jsonify(success=False, message="Student not found")

    if is_face_registered(roll):
        return jsonify(
            success=False,
            message="Face is already registered for this student."
        )

    data = request.get_json(silent=True) or {}
    frame = decode_image(data.get("image"))

    if frame is None:
        return jsonify(success=False, message="Invalid camera image")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        1.1,
        5,
        minSize=(80, 80)
    )

    if len(faces) == 0:
        return jsonify(success=False, message="No face detected. Look at camera.")

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (200, 200))

    duplicate_roll, duplicate_distance = find_duplicate_face(face, roll)
    if duplicate_roll:
        conn = get_db()
        duplicate_student = conn.execute(
            "SELECT name, roll FROM students WHERE roll=?", (duplicate_roll,)
        ).fetchone()
        conn.close()
        duplicate_name = duplicate_student["name"] if duplicate_student else "another student"
        return jsonify(
            success=False,
            duplicate=True,
            message=("This face is already registered to " + duplicate_name +
                     " (Roll: " + duplicate_roll + "). Use the correct student's face.")
        )

    folder = os.path.join(DATASET, roll)
    os.makedirs(folder, exist_ok=True)

    existing = len([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    image_path = os.path.join(
        folder,
        f"face_{existing + 1}.jpg"
    )

    cv2.imwrite(image_path, face)

    total_images = face_image_count(roll)
    return jsonify(
        success=True,
        complete=(total_images >= 15),
        image_count=total_images,
        message="Face registration complete" if total_images >= 15 else "Face image saved"
    )


# ---------------- COMMON ATTENDANCE HISTORY API ----------------

@app.route("/api/attendance_history")
def api_attendance_history():
    conn = get_db()
    rows = conn.execute("""
        SELECT students.name, students.roll,
               attendance.date, attendance.time, attendance.status
        FROM attendance
        JOIN students ON students.id = attendance.student_id
        ORDER BY attendance.id DESC
        LIMIT 200
    """).fetchall()
    conn.close()
    return jsonify(
        success=True,
        records=[dict(row) for row in rows]
    )


# ---------------- TRAIN MODEL ----------------

@app.route("/api/train", methods=["POST"])
def api_train():

    success, output = train_model()

    if success:
        return jsonify(
            success=True,
            message="AI model trained successfully!"
        )

    return jsonify(
        success=False,
        message="Training failed: " + output[-500:]
    )


# ---------------- MODEL STATUS ----------------

@app.route("/api/model_status")
def model_status():

    if recognizer is None:
        load_model()

    return jsonify(ready=recognizer is not None)


# ---------------- AI ATTENDANCE SCANNING ----------------

@app.route("/api/scan_frame", methods=["POST"])
def scan_frame():

    global recognizer, labels

    if recognizer is None:
        load_model()

    if recognizer is None:
        return jsonify(
            message="AI model is not trained. Register faces first.",
            recognized=[],
            newly_marked=0
        )

    data = request.get_json(silent=True) or {}
    frame = decode_image(data.get("image"))

    if frame is None:
        return jsonify(
            message="Invalid camera image.",
            recognized=[],
            newly_marked=0
        )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, 1.1, 5, minSize=(80, 80)
    )

    if len(faces) == 0:
        return jsonify(
            message="No face detected. Look at the camera.",
            recognized=[],
            newly_marked=0
        )

    conn = get_db()
    messages = []
    recognized = []
    newly_marked = 0

    today = datetime.now().strftime("%Y-%m-%d")

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)
        roll = labels.get(str(label))

        if confidence < 70 and roll:

            student = conn.execute(
                "SELECT id, name, roll FROM students WHERE roll=?",
                (roll,)
            ).fetchone()

            if student:
                current_time = datetime.now().strftime("%H:%M:%S")

                cursor = conn.execute("""
                    INSERT OR IGNORE INTO attendance
                    (student_id, date, time, status)
                    VALUES (?, ?, ?, ?)
                """, (
                    student["id"], today, current_time, "Present"
                ))

                conn.commit()

                is_new = cursor.rowcount == 1
                if is_new:
                    newly_marked += 1
                    messages.append(
                        student["name"] + " (" + roll + ") - Present marked"
                    )
                else:
                    messages.append(
                        student["name"] + " (" + roll + ") - Already Present"
                    )

                recognized.append({
                    "name": student["name"],
                    "roll": student["roll"],
                    "newly_marked": is_new
                })
            else:
                messages.append("Unknown student")
        else:
            messages.append("Unknown person")

    present_count = conn.execute(
        "SELECT COUNT(*) FROM attendance WHERE date=?",
        (today,)
    ).fetchone()[0]

    total_count = conn.execute(
        "SELECT COUNT(*) FROM students"
    ).fetchone()[0]

    percentage = round(
        (present_count / total_count) * 100, 2
    ) if total_count else 0

    conn.close()

    return jsonify(
        message=" | ".join(messages),
        recognized=recognized,
        newly_marked=newly_marked,
        present_count=present_count,
        percentage=percentage
    )




# ---------------- INDIVIDUAL STUDENT RECORDS (ADMIN) ----------------

student_record_html = """
<!DOCTYPE html>
<html>
<head>
<title>Student Record - {{ student.name }}</title>
<style>
body{font-family:Arial;background:#f1f5f9;margin:0;padding:25px;color:#172554}
.wrap{max-width:1100px;margin:auto}
.card{background:white;padding:22px;border-radius:12px;margin:18px 0;box-shadow:0 2px 8px #0001}
input,select{padding:10px;margin:6px;border:1px solid #cbd5e1;border-radius:6px}
button{padding:9px 14px;background:#2563eb;color:white;border:0;border-radius:6px;cursor:pointer}
.danger{background:#dc2626}.green{color:green;font-weight:bold}
table{width:100%;border-collapse:collapse}th,td{padding:11px;border-bottom:1px solid #ddd;text-align:left}
th{background:#dbeafe}
.grid{display:flex;flex-wrap:wrap;gap:10px}.grid input{min-width:180px}
</style>
</head>
<body><div class="wrap">
<a href="/"><button type="button">← Dashboard</button></a>
<h1>Individual Student Record</h1>
<div class="card">
<h2>{{ student.name }} ({{ student.roll }})</h2>
<p><b>Class:</b> {{ student.class_name }} | <b>Department:</b> {{ student.department }}</p>
<div class="grid">
<div><b>Present:</b> {{ present_days }}</div>
<div><b>Recorded class days:</b> {{ total_days }}</div>
<div><b>Attendance:</b> {{ percentage }}%</div>
</div>
</div>

<div class="card">
<h2>Edit Student Details (Admin)</h2>
<form method="POST" action="/student/{{ student.id }}/edit">
<div class="grid">
<input name="name" value="{{ student.name }}" placeholder="Name" required>
<input name="roll" value="{{ student.roll }}" placeholder="Roll number" required>
<input name="department" value="{{ student.department }}" placeholder="Department" required>
<input name="class_name" value="{{ student.class_name }}" placeholder="Class / Semester" required>
</div>
<button type="submit">Save Student Details</button>
</form>
</div>

<div class="card">
<h2>Add Attendance Record (Admin)</h2>
<form method="POST" action="/student/{{ student.id }}/attendance/add">
<input type="date" name="date" required>
<input type="time" name="time" value="{{ current_time }}" required>
<select name="status"><option>Present</option><option>Absent</option></select>
<button type="submit">Add Record</button>
</form>
<p>One attendance record per student per date. Saving an existing date updates that date's record.</p>
</div>

<div class="card">
<h2>Manage Class Sessions (Admin)</h2>
<p>Attendance percentage = Present classes ÷ Total scheduled classes × 100. Add each actual class date here.
Dates can be edited or deleted by admin.</p>
<form method="POST" action="/class/{{ student.class_name | urlencode }}/sessions/add" class="grid">
<input type="date" name="session_date" required>
<button type="submit">Add Class Date</button>
</form>
<table>
<tr><th>Class Date</th><th>Action</th></tr>
{% for session in class_sessions %}
<tr><td>
<form method="POST" action="/class-session/{{ session.id }}/edit" class="grid">
<input type="date" name="session_date" value="{{ session.session_date }}" required>
<button type="submit">Update Date</button>
</form>
</td><td>
<form method="POST" action="/class-session/{{ session.id }}/delete" onsubmit="return confirm('Delete this class date?');">
<button class="danger" type="submit">Delete Class</button>
</form></td></tr>
{% else %}<tr><td colspan="2">No class dates added yet.</td></tr>{% endfor %}
</table>
</div>

<div class="card">
<h2>Attendance History</h2>
<table>
<tr><th>Date</th><th>Time</th><th>Status</th><th>Actions</th></tr>
{% for a in records %}
<tr>
<td colspan="3">
<form method="POST" action="/attendance/{{ a.id }}/edit" class="grid">
<input type="date" name="date" value="{{ a.date }}" required>
<input type="time" name="time" value="{{ a.time[:5] if a.time else '09:00' }}" required>
<select name="status">
<option value="Present" {% if a.status == 'Present' %}selected{% endif %}>Present</option>
<option value="Absent" {% if a.status == 'Absent' %}selected{% endif %}>Absent</option>
</select>
<button type="submit">Save Changes</button>
</form>
</td>
<td>
<form method="POST" action="/attendance/{{ a.id }}/delete" onsubmit="return confirm('Delete this attendance record?');">
<button class="danger" type="submit">Delete</button>
</form>
</td>
</tr>
{% else %}
<tr><td colspan="4">No attendance records found.</td></tr>
{% endfor %}
</table>
</div>
</div></body></html>
"""

@app.route("/student/<int:student_id>")
def student_record(student_id):
    conn = get_db()
    student = conn.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
    if student is None:
        conn.close()
        return redirect("/?message=Student+not+found")

    records = conn.execute(
        "SELECT * FROM attendance WHERE student_id=? ORDER BY date DESC",
        (student_id,)
    ).fetchall()

    # Denominator is the admin-maintained number of scheduled class sessions.
    class_sessions = conn.execute(
        "SELECT * FROM class_sessions WHERE class_name=? ORDER BY session_date DESC",
        (student["class_name"],)
    ).fetchall()
    total_days = len(class_sessions)

    present_days = conn.execute("""
        SELECT COUNT(*) FROM attendance a
        JOIN class_sessions cs ON cs.class_name=? AND cs.session_date=a.date
        WHERE a.student_id=? AND a.status='Present'
    """, (student["class_name"], student_id)).fetchone()[0]

    conn.close()
    percentage = round((present_days / total_days) * 100, 2) if total_days else 0

    return render_template_string(
        student_record_html,
        student=student,
        records=records,
        class_sessions=class_sessions,
        present_days=present_days,
        total_days=total_days,
        percentage=percentage,
        current_time=datetime.now().strftime("%H:%M")
    )


@app.route("/student/<int:student_id>/edit", methods=["POST"])
def edit_student(student_id):
    name = request.form.get("name", "").strip()
    roll = request.form.get("roll", "").strip()
    department = request.form.get("department", "").strip()
    class_name = request.form.get("class_name", "").strip()

    if not all([name, roll, department, class_name]):
        return redirect(f"/student/{student_id}")

    conn = get_db()
    old = conn.execute("SELECT roll FROM students WHERE id=?", (student_id,)).fetchone()
    if old is None:
        conn.close()
        return redirect("/?message=Student+not+found")

    old_roll = old["roll"]
    try:
        conn.execute("""
            UPDATE students SET name=?, roll=?, department=?, class_name=?
            WHERE id=?
        """, (name, roll, department, class_name, student_id))
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return redirect(f"/student/{student_id}?error=Roll+number+already+exists")
    conn.close()

    # Keep face dataset folder in sync if admin changes the roll number.
    if old_roll != roll:
        old_folder = os.path.join(DATASET, old_roll)
        new_folder = os.path.join(DATASET, roll)
        if os.path.isdir(old_folder) and not os.path.exists(new_folder):
            os.rename(old_folder, new_folder)
            train_model()

    return redirect(f"/student/{student_id}?message=Student+details+updated")


@app.route("/student/<int:student_id>/attendance/add", methods=["POST"])
def add_student_attendance(student_id):
    date_value = request.form.get("date", "").strip()
    time_value = request.form.get("time", "09:00").strip()
    status = request.form.get("status", "Present").strip().title()
    if status not in ("Present", "Absent"):
        status = "Present"

    conn = get_db()
    exists = conn.execute("SELECT id FROM students WHERE id=?", (student_id,)).fetchone()
    if exists is None:
        conn.close()
        return redirect("/?message=Student+not+found")
    conn.execute("""
        INSERT INTO attendance(student_id, date, time, status)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(student_id, date) DO UPDATE SET
            time=excluded.time, status=excluded.status
    """, (student_id, date_value, time_value, status))
    conn.commit()
    conn.close()
    return redirect(f"/student/{student_id}")


@app.route("/attendance/<int:attendance_id>/edit", methods=["POST"])
def edit_attendance(attendance_id):
    date_value = request.form.get("date", "").strip()
    time_value = request.form.get("time", "").strip()
    status = request.form.get("status", "Present").strip().title()
    if status not in ("Present", "Absent"):
        status = "Present"

    conn = get_db()
    row = conn.execute(
        "SELECT student_id FROM attendance WHERE id=?", (attendance_id,)
    ).fetchone()
    if row is None:
        conn.close()
        return redirect("/?message=Attendance+record+not+found")
    student_id = row["student_id"]

    try:
        conn.execute("""
            UPDATE attendance SET date=?, time=?, status=? WHERE id=?
        """, (date_value, time_value, status, attendance_id))
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        return redirect(f"/student/{student_id}?error=Record+already+exists+for+that+date")
    conn.close()
    return redirect(f"/student/{student_id}")


@app.route("/attendance/<int:attendance_id>/delete", methods=["POST"])
def delete_attendance(attendance_id):
    conn = get_db()
    row = conn.execute(
        "SELECT student_id FROM attendance WHERE id=?", (attendance_id,)
    ).fetchone()
    if row is None:
        conn.close()
        return redirect("/?message=Attendance+record+not+found")
    student_id = row["student_id"]
    conn.execute("DELETE FROM attendance WHERE id=?", (attendance_id,))
    conn.commit()
    conn.close()
    return redirect(f"/student/{student_id}?message=Attendance+record+deleted")



# ---------------- ADMIN CLASS SESSION MANAGEMENT ----------------

@app.route("/class/<path:class_name>/sessions/add", methods=["POST"])
def add_class_session(class_name):
    session_date = request.form.get("session_date", "").strip()
    if not session_date:
        return redirect("/")
    conn = get_db()
    conn.execute(
        "INSERT OR IGNORE INTO class_sessions(class_name, session_date) VALUES (?, ?)",
        (class_name, session_date)
    )
    conn.commit()
    student = conn.execute("SELECT id FROM students WHERE class_name=? ORDER BY id LIMIT 1", (class_name,)).fetchone()
    conn.close()
    return redirect(f"/student/{student['id']}" if student else "/")


@app.route("/class-session/<int:session_id>/edit", methods=["POST"])
def edit_class_session(session_id):
    session_date = request.form.get("session_date", "").strip()
    conn = get_db()
    row = conn.execute("SELECT class_name FROM class_sessions WHERE id=?", (session_id,)).fetchone()
    if row is None or not session_date:
        conn.close()
        return redirect("/")
    class_name = row["class_name"]
    try:
        conn.execute("UPDATE class_sessions SET session_date=? WHERE id=?", (session_date, session_id))
        conn.commit()
    except sqlite3.IntegrityError:
        pass
    student = conn.execute("SELECT id FROM students WHERE class_name=? ORDER BY id LIMIT 1", (class_name,)).fetchone()
    conn.close()
    return redirect(f"/student/{student['id']}" if student else "/")


@app.route("/class-session/<int:session_id>/delete", methods=["POST"])
def delete_class_session(session_id):
    conn = get_db()
    row = conn.execute("SELECT class_name FROM class_sessions WHERE id=?", (session_id,)).fetchone()
    if row is None:
        conn.close()
        return redirect("/")
    class_name = row["class_name"]
    conn.execute("DELETE FROM class_sessions WHERE id=?", (session_id,))
    conn.commit()
    student = conn.execute("SELECT id FROM students WHERE class_name=? ORDER BY id LIMIT 1", (class_name,)).fetchone()
    conn.close()
    return redirect(f"/student/{student['id']}" if student else "/")


# ---------------- START ----------------

init_db()
load_model()


if __name__ == "__main__":
    app.run(debug=True)