from fastapi import FastAPI, UploadFile, Form, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sqlite3
import face_recognition
import numpy as np
import cv2
import os
from datetime import datetime

app = FastAPI()

os.makedirs("images", exist_ok=True)

# Allow Streamlit frontend to access this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure image directory exists
if not os.path.exists("images"):
    os.makedirs("images")

# ============================
# DATABASE SETUP
# ============================
def init_db():
    conn = sqlite3.connect("attendance.db")
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        roll_no TEXT NOT NULL,
                        image_path TEXT NOT NULL,
                        face_encoding BLOB NOT NULL
                    )''')

    cursor.execute('''CREATE TABLE IF NOT EXISTS attendance (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER,
                        timestamp TEXT,
                        status TEXT,
                        FOREIGN KEY(user_id) REFERENCES users(id)
                    )''')
    conn.commit()
    conn.close()

init_db()

# ============================
# REGISTER USER
# ============================
@app.post("/register/")
async def register_user(
    name: str = Form(...),
    roll_no: str = Form(...),
    email: str = Form(...),
    image: UploadFile = File(...)
):
    try:
        # Save uploaded image
        image_path = f"images/{roll_no}.jpg"
        with open(image_path, "wb") as f:
            f.write(await image.read())

        # Load and encode face
        img = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(img)

        if len(encodings) == 0:
            os.remove(image_path)  # delete image if no face
            return {"error": "No face detected in the uploaded image"}

        encoding = encodings[0]
        encoding_bytes = np.array(encoding).tobytes()

        # Insert user into SQLite database
        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                roll_no TEXT UNIQUE,
                email TEXT,
                image_path TEXT,
                face_encoding BLOB
            )
        """)
        cursor.execute(
            "INSERT INTO users (name, roll_no, email, image_path, face_encoding) VALUES (?, ?, ?, ?, ?)",
            (name, roll_no, email, image_path, encoding_bytes)
        )
        conn.commit()
        conn.close()

        return {"message": f"✅ User {name} registered successfully"}

    except Exception as e:
        return {"error": str(e)}

# ============================
# MARK ATTENDANCE
# ============================
@app.post("/mark_attendance/")
async def mark_attendance(image: UploadFile):
    try:
        img_path = "temp_capture.jpg"
        with open(img_path, "wb") as f:
            f.write(await image.read())

        unknown_img = face_recognition.load_image_file(img_path)
        unknown_encodings = face_recognition.face_encodings(unknown_img)

        if len(unknown_encodings) == 0:
            return {"error": "No face detected in the captured image"}

        unknown_encoding = unknown_encodings[0]

        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, face_encoding FROM users")
        users = cursor.fetchall()

        for user in users:
            user_id, name, encoding_blob = user
            known_encoding = np.frombuffer(encoding_blob, dtype=np.float64)

            match = face_recognition.compare_faces([known_encoding], unknown_encoding)[0]
            if match:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cursor.execute("INSERT INTO attendance (user_id, timestamp, status) VALUES (?, ?, ?)",
                               (user_id, timestamp, "Present"))
                conn.commit()
                conn.close()
                os.remove(img_path)
                return {"message": f"Attendance marked for {name}"}

        conn.close()
        os.remove(img_path)
        return {"message": "Face not recognized"}
    except Exception as e:
        return {"error": str(e)}

@app.get("/users")
def list_users():
    conn = sqlite3.connect("attendance.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, roll_no, email, image_path FROM users")
    rows = cursor.fetchall()
    conn.close()
    users = [
        {
            "id": row[0],
            "name": row[1],
            "roll_no": row[2],
            "email": row[3],
            "image_path": row[4],
            "created_at": "N/A"
        }
        for row in rows
    ]
    return users

# ============================
# VIEW ATTENDANCE
# ============================
@app.get("/attendances")
def list_attendances():
    conn = sqlite3.connect("attendance.db")
    cursor = conn.cursor()
    cursor.execute("""
        SELECT u.name, u.roll_no, a.timestamp, a.status
        FROM attendance a
        JOIN users u ON a.user_id = u.id
        ORDER BY a.timestamp DESC
    """)
    records = cursor.fetchall()
    conn.close()

    return {"attendances": [
        {"name": r[0], "roll_no": r[1], "timestamp": r[2], "status": r[3]}
        for r in records
    ]}

# ============================
# ROOT ENDPOINT
# ============================
@app.get("/")
def home():
    return {"message": "Face Recognition Attendance API Running Successfully 🚀"}
