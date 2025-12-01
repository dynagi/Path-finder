import cv2
import os
import pygame  # For MP3 playback
import face_recognition
import numpy as np
from deepface import DeepFace
import tkinter as tk
from tkinter import Label, Button, filedialog, ttk
from PIL import Image, ImageTk
import pandas as pd

# Directories
DB_PATH = "my_db"
MP3_PATH = "mp3_sounds"
CAPTURED_IMG = "captured_face.jpg"

# Ensure required folders exist
os.makedirs(DB_PATH, exist_ok=True)
os.makedirs(MP3_PATH, exist_ok=True)

# Function to check if a face is present
def detect_face(img_path):
    image = cv2.imread(img_path)
    if image is None:
        print(f"Error: Unable to load image '{img_path}'")
        return False

    face_locations = face_recognition.face_locations(image)
    return bool(face_locations)

# Function to recognize a face
def recognize_face(img_path):
    if not detect_face(img_path):
        return 'None', None, None, None, None

    try:
        dfs = DeepFace.find(img_path=img_path, db_path=DB_PATH, model_name="Facenet", distance_metric="euclidean_l2")
    except ValueError:
        print("No matching faces found.")
        return 'None', None, None, None, None

    if isinstance(dfs, list) and len(dfs) > 0 and isinstance(dfs[0], pd.DataFrame) and not dfs[0].empty:
        dfs_dict = dfs[0].to_dict()
        print("Available keys:", dfs_dict.keys())

        if 'identity' not in dfs_dict or len(dfs_dict['identity']) == 0:
            print("Error: No identities found!")
            return 'None', None, None, None, None

        identity_index = list(dfs_dict['identity'].keys())[0]
        identity = dfs_dict['identity'][identity_index]

        x = dfs_dict.get('source_x', {}).get(identity_index, 0)
        y = dfs_dict.get('source_y', {}).get(identity_index, 0)
        w = dfs_dict.get('source_w', {}).get(identity_index, 100)
        h = dfs_dict.get('source_h', {}).get(identity_index, 100)

        name = os.path.splitext(os.path.basename(identity))[0]
        return name, x, y, w, h
    else:
        print("No matching faces found.")
        return 'None', None, None, None, None

# Function to play MP3
def play_mp3(name):
    mp3_file = os.path.join(MP3_PATH, f"{name}.mp3")
    if os.path.exists(mp3_file):
        print(f"🔊 Playing MP3 for {name}")
        pygame.mixer.init()
        pygame.mixer.music.load(mp3_file)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            continue
    else:
        print(f"❌ No MP3 file found for {name}")

# Function to perform Face Analysis
def infer(img_path):
    """Analyze age, gender, race, and emotion of the detected face."""
    if not detect_face(img_path):
        print("❌ No face detected in the image.")
        return 'None', 'Unknown', 'Unknown', 'Unknown'

    try:
        objs = DeepFace.analyze(img_path=img_path, actions=['age', 'gender', 'race', 'emotion'])
        print("DeepFace Analysis Result:", objs)  # Debugging line

        if isinstance(objs, list) and len(objs) > 0:
            attributes = objs[0]  # Extract first detected face
            age = attributes.get('age', 'Unknown')
            gender = attributes.get('dominant_gender', 'Unknown')
            race = attributes.get('dominant_race', 'Unknown')
            emotion = attributes.get('dominant_emotion', 'Unknown')
            return age, gender, race, emotion
        else:
            print("⚠️ DeepFace returned an empty result.")
            return 'None', 'Unknown', 'Unknown', 'Unknown'

    except Exception as e:
        print(f"🚨 DeepFace error: {e}")
        return 'None', 'Unknown', 'Unknown', 'Unknown'

# Function to draw bounding box
def draw_bounding_box(img_path, x, y, w, h, name):
    img = cv2.imread(img_path)
    if img is None:
        print("Error: Image not found!")
        return None

    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

    cv2.imshow("Recognized Face", img)
    cv2.waitKey(3000)
    cv2.destroyAllWindows()

# Function to capture image
def capture_image():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if ret:
        cv2.imwrite(CAPTURED_IMG, frame)
        update_gui_image(CAPTURED_IMG)
    else:
        print("❌ Failed to capture image.")

# Function to update the displayed image
def update_gui_image(img_path):
    img = Image.open(img_path)
    img = img.resize((300, 300), Image.LANCZOS)
    img_tk = ImageTk.PhotoImage(img)
    img_label.config(image=img_tk)
    img_label.image = img_tk

# Function to recognize a face and play MP3
def recognize_and_play():
    if not os.path.exists(CAPTURED_IMG):
        print("❌ No image captured yet.")
        return

    name, x, y, w, h = recognize_face(CAPTURED_IMG)
    age, gender, race, emotion = infer(CAPTURED_IMG)
    result_label.config(text=f"Recognized: {name}\nAge: {age}, Gender: {gender}, Race: {race}, Emotion: {emotion}")

    if name != 'None' and x is not None:
        draw_bounding_box(CAPTURED_IMG, x, y, w, h, name)
        play_mp3(name)

# Function to select an image
def browse_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
    if file_path:
        shutil.copy(file_path, CAPTURED_IMG)
        update_gui_image(CAPTURED_IMG)

# GUI Setup
root = tk.Tk()
root.title("Face Recognition System")
root.geometry("500x650")
root.configure(bg="#f5f5f5")

# UI Styling
style = ttk.Style()
style.configure("TButton", font=("Arial", 12), padding=10)
style.configure("TLabel", font=("Arial", 14))

# Title
title_label = ttk.Label(root, text="Face Recognition System", font=("Arial", 18, "bold"), background="#f5f5f5")
title_label.pack(pady=10)

# Image Display
img_label = Label(root, background="#f5f5f5")
img_label.pack()

# Buttons
capture_btn = ttk.Button(root, text="📸 Capture Image", command=capture_image)
capture_btn.pack(pady=5)

browse_btn = ttk.Button(root, text="🖼️ Browse Image", command=browse_image)
browse_btn.pack(pady=5)

recognize_btn = ttk.Button(root, text="🔍 Recognize & Play", command=recognize_and_play)
recognize_btn.pack(pady=10)

# Recognition Result
result_label = ttk.Label(root, text="", font=("Arial", 16, "bold"), background="#f5f5f5")
result_label.pack(pady=5)

# Start GUI loop
root.mainloop()
