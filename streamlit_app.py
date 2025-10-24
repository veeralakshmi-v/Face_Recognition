import streamlit as st
import requests
import cv2
import tempfile
import os
from io import BytesIO
from PIL import Image
import numpy as np

# -------------------------------
# Configuration
# -------------------------------
API_URL = st.sidebar.text_input("API Base URL", value="http://localhost:8000")
mode = st.sidebar.selectbox("Mode", ["Register User", "Mark Attendance", "View Attendance", "List Users"])

st.title("🎥 Face Recognition Attendance System")

# -------------------------------
# Helper: Capture with OpenCV
# -------------------------------
def capture_with_opencv():
    """Capture image using webcam via OpenCV"""
    st.info("Press 'Start Camera' to open webcam, then 'Capture Image' to take a photo.")
    start = st.button("Start Camera", key="start_cam")
    if not start:
        st.stop()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ No camera detected!")
        return None

    frame_placeholder = st.empty()
    capture_btn = st.button("Capture Image", key="capture_btn")
    img_bytes = None
    captured = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("Unable to access camera.")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", width="stretch")

        if capture_btn and not captured:
            captured = True
            temp_path = os.path.join(tempfile.gettempdir(), "captured_face.jpg")
            cv2.imwrite(temp_path, frame)
            with open(temp_path, "rb") as f:
                img_bytes = f.read()
            st.success("✅ Image captured successfully!")
            break

    cap.release()
    return img_bytes

# -------------------------------
# Helper: Capture with Streamlit Camera
# -------------------------------
def capture_with_streamlit():
    image_data = st.camera_input("Take a picture", key="camera_input")
    if image_data:
        return image_data.getvalue()
    return None

# -------------------------------
# Helper: Register User
# -------------------------------
def register_user(name, email, img_bytes):
    files = {"image": ("face.jpg", BytesIO(img_bytes), "image/jpeg")}
    data = {"name": name, "email": email}
    response = requests.post(f"{API_URL}/register/", data=data, files=files)
    return response.json()


# -------------------------------
# MODE 1: Register User
# -------------------------------
if mode == "Register User":
    st.header("🧍 Register a New User")

    name = st.text_input("Name", key="reg_name")
    email = st.text_input("Email", key="reg_email")
    capture_method = st.radio("Choose Capture Method", ["Upload", "Streamlit Camera", "OpenCV Webcam"], key="capture_method")

    img_bytes = None
    if capture_method == "Upload":
        uploaded_file = st.file_uploader("Upload Face Image", type=["jpg", "jpeg", "png"], key="upload_img")
        if uploaded_file:
            img_bytes = uploaded_file.read()
            st.image(uploaded_file, caption="Uploaded Image", width="stretch")
    elif capture_method == "Streamlit Camera":
        img_bytes = capture_with_streamlit()
    elif capture_method == "OpenCV Webcam":
        img_bytes = capture_with_opencv()

    if st.button("Register User", key="register_btn"):
        if not name or not email or not img_bytes:
            st.error("Please fill all fields and capture/upload image.")
        else:
            res = register_user(name, email, img_bytes)
            if res.get("status") == "success":
                st.success(f"✅ Registered {name} successfully!")
            else:
                st.error(f"❌ Registration failed: {res.get('message')}")

# -------------------------------
# MODE 2: Mark Attendance
# -------------------------------
elif mode == "Mark Attendance":
    st.header("📸 Mark Attendance")
    capture_method = st.radio("Choose Capture Method", ["Streamlit Camera", "OpenCV Webcam"], key="mark_capture")

    img_bytes = None
    if capture_method == "Streamlit Camera":
        img_bytes = capture_with_streamlit()
    elif capture_method == "OpenCV Webcam":
        img_bytes = capture_with_opencv()

    if st.button("Mark Attendance", key="mark_btn"):
        if not img_bytes:
            st.warning("No image captured.")
        else:
            files = {"image": ("capture.jpg", img_bytes, "image/jpeg")}
            resp = requests.post(f"{API_URL}/mark_attendance", files=files)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("marked"):
                    st.success(f"✅ Attendance marked for {data['name']}")
                else:
                    st.warning(f"⚠️ {data.get('reason', 'Unknown reason')}")
            else:
                st.error(f"❌ Error: {resp.status_code} - {resp.text}")

# -------------------------------
# MODE 3: View Attendance Logs
# -------------------------------
elif mode == "View Attendance":
    st.header("📜 Recent Attendance Logs")
    resp = requests.get(f"{API_URL}/attendances")
    if resp.status_code == 200:
        data = resp.json()
        if not data:
            st.info("No attendance records found.")
        else:
            rows = data["attendances"] if isinstance(data, dict) and "attendances" in data else data
            for r in rows:
                st.write(f"🕒 {r.get('timestamp')} — 👤 {r.get('name') or 'Unknown'} — 📝 {r.get('note', '')}") 
    else:
        st.error(f"❌ Error fetching attendance logs: {resp.status_code}")

# -------------------------------
# MODE 4: List Users
# -------------------------------
elif mode == "List Users":
    st.header("👥 Registered Users")
    resp = requests.get(f"{API_URL}/users")
    if resp.status_code == 200:
        data = resp.json()
        # Handle both possible formats: dict or list
        users = data["users"] if isinstance(data, dict) and "users" in data else data
        if not users:
            st.info("No users registered yet.")
        else:
            for u in users:
                st.write(f"🆔 {u['id']} — {u['name']}")
    else:
        st.error(f"❌ Error fetching users: {resp.status_code}")

