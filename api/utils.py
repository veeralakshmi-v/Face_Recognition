from PIL import Image
import io
import numpy as np
import face_recognition


def read_imagefile(file_bytes: bytes) -> np.ndarray:
    # returns RGB numpy array
    image = Image.open(io.BytesIO(file_bytes)).convert('RGB')
    return np.array(image)


def save_face_encoding(file_bytes: bytes):
    img = read_imagefile(file_bytes)
    # face_recognition expects rgb
    encs = face_recognition.face_encodings(img)
    return encs  # list of numpy arrays


def find_best_match(known_encodings, candidate_encoding, tolerance=0.5):
    # known_encodings: list of numpy arrays
    if not known_encodings:
        return None, None
    distances = face_recognition.face_distance(known_encodings, candidate_encoding)
    best_idx = np.argmin(distances)
    best_distance = float(distances[best_idx])
    if best_distance <= tolerance:
        return best_idx, best_distance
    return None, best_distance