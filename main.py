import cv2
from deepface import DeepFace
import threading
import numpy as np
import os
import tempfile

# ---------------------- Setup ----------------------

reference_path = r"C:\Users\nites\OneDrive\Pictures\abhi\IMG_20251026_190052498.jpg"

if not os.path.isfile(reference_path):
    raise FileNotFoundError(f" Reference image not found at: {os.path.abspath(reference_path)}")

# Load model
print(" Loading DeepFace model (VGG-Face)... please wait...")
model_name = "VGG-Face"
_ = DeepFace.build_model(model_name)
print(" Model loaded successfully!")

# Precompute reference embedding
print(" Computing reference embedding...")
ref_embedding = DeepFace.represent(
    img_path=reference_path,
    model_name=model_name,
    enforce_detection=False
)[0]["embedding"]
ref_embedding = np.array(ref_embedding)
print(" Reference embedding ready!")

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError(" Cannot access webcam. Make sure it is not used by another app.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

counter = 0
face_match = False
lock = threading.Lock()

# ---------------------- Face Checking ----------------------

def check_face(frame):
    global face_match
    try:
        # Save frame temporarily
        tmp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        cv2.imwrite(tmp_file.name, frame)

        # Compute embedding using image path
        emb = DeepFace.represent(
            img_path=tmp_file.name,
            model_name=model_name,
            enforce_detection=False
        )[0]["embedding"]
        emb = np.array(emb)

        # Delete temporary file
        tmp_file.close()
        os.unlink(tmp_file.name)

        # Compute cosine similarity
        similarity = np.dot(ref_embedding, emb) / (np.linalg.norm(ref_embedding) * np.linalg.norm(emb))
        with lock:
            face_match = similarity > 0.65

    except Exception as e:
        print(" DeepFace error:", e)
        with lock:
            face_match = False

# ---------------------- Main Loop ----------------------

print("📸 Starting webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print(" Failed to read from camera.")
        break

    # Resize frame smaller for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.3, fy=0.3)

    # Check face every 15 frames
    if counter % 15 == 0:
        threading.Thread(target=check_face, args=(small_frame,), daemon=True).start()

    counter += 1

    # Display match status
    with lock:
        if face_match:
            cv2.putText(frame, "MATCH!", (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        else:
            cv2.putText(frame, "NO MATCH!", (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

    cv2.imshow("Face Verification", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(" Program exited.")
