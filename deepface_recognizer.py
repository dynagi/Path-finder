from deepface import DeepFace
import cv2
import shutil
import os
import pandas as pd
import face_recognition
import pygame  # For playing MP3

DB_PATH = "my_db"
MP3_PATH = "mp3_sounds"  # Folder where MP3 files are stored

# Ensure necessary directories exist
if not os.path.exists(DB_PATH):
    os.makedirs(DB_PATH)
if not os.path.exists(MP3_PATH):
    os.makedirs(MP3_PATH)

def detect_face(img_path):
    """Check if a face is present in the image before running DeepFace."""
    image = cv2.imread(img_path)
    if image is None:
        print(f"Error: Unable to load image '{img_path}' (file missing or corrupted).")
        return False

    face_locations = face_recognition.face_locations(image)
    if not face_locations:
        print("No faces detected in the image.")
        return False
    return True

def infer(img):
    """Analyze age, gender, race, and emotion of the detected face."""
    try:
        objs = DeepFace.analyze(img_path=img, actions=['age', 'gender', 'race', 'emotion'])
        attributes = objs[0]
        return attributes['age'], attributes['dominant_gender'], attributes['dominant_race'], attributes['dominant_emotion']
    except ValueError:
        print("No faces found in image for analysis.")
        return 'None', None, None, None  

def recognize_face(img):
    """Recognizes a face by searching in the database."""
    if not detect_face(img):
        return 'None', None, None, None, None

    try:
        # Use Facenet with Euclidean distance metric
        dfs = DeepFace.find(img_path=img, db_path=DB_PATH, model_name="Facenet", distance_metric="euclidean_l2")
    except ValueError:
        print("No matching faces found in database.")
        return 'None', None, None, None, None

    if isinstance(dfs, list) and len(dfs) > 0 and isinstance(dfs[0], pd.DataFrame) and not dfs[0].empty:
        dfs_dict = dfs[0].to_dict()

        # 🛠️ Debugging: Print available keys
        print("Available keys in DeepFace result:", dfs_dict.keys())

        # Ensure 'identity' key exists
        if 'identity' not in dfs_dict or len(dfs_dict['identity']) == 0:
            print("Error: No identities found in DeepFace result!")
            return 'None', None, None, None, None

        # Extract the first identity (DeepFace returns a sorted match list)
        identity_index = list(dfs_dict['identity'].keys())[0]
        identity = dfs_dict['identity'][identity_index]

        # Extract bounding box info safely (if available)
        x = dfs_dict.get('source_x', {}).get(identity_index, 0)
        y = dfs_dict.get('source_y', {}).get(identity_index, 0)
        w = dfs_dict.get('source_w', {}).get(identity_index, 100)
        h = dfs_dict.get('source_h', {}).get(identity_index, 100)

        name = os.path.splitext(os.path.basename(identity))[0]
        return name, x, y, w, h
    else:
        print("No matching faces found.")
        return 'None', None, None, None, None



def play_mp3(name):
    """Plays the corresponding MP3 file based on the recognized person's name."""
    mp3_file = os.path.join(MP3_PATH, f"{name}.mp3")
    
    if os.path.exists(mp3_file):
        print(f"🔊 Playing MP3 for {name}: {mp3_file}")
        pygame.mixer.init()
        pygame.mixer.music.load(mp3_file)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():  # Wait until the audio finishes
            continue
    else:
        print(f"❌ No MP3 file found for {name} in {MP3_PATH}")

def draw_bounding_box(img_path, x, y, w, h, name):
    """Draws a bounding box and label around the detected face."""
    img = cv2.imread(img_path)
    if img is None:
        print("Error: Image not found!")
        return None

    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
    return img

def add_image_to_db(path):
    """Adds an image to the face database."""
    if os.path.exists(path):
        shutil.copy(path, DB_PATH)
        print(f"✅ Image {path} added to database.")
    else:
        print("❌ Error: Image file does not exist.")

if __name__ == '__main__':
    img_path = "my_db/Shivam.jpg"

    # Ensure the database is not empty before running recognition
    db_images = os.listdir(DB_PATH)
    if not db_images:
        print("❌ Error: No images found in my_db! Please add images first.")
    else:
        # Recognize face
        name, x, y, w, h = recognize_face(img_path)
        print(f"Recognized: {name}, Coordinates: {x}, {y}, {w}, {h}")

        if name != 'None' and x is not None:
            img = draw_bounding_box(img_path, x, y, w, h, name)
            if img is not None:
                cv2.imshow("Recognized Face", img)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

            # Play the corresponding MP3
            play_mp3(name)

        # Perform face analysis
        age, gender, race, emotion = infer(img_path)
        print(f"Age: {age}, Gender: {gender}, Race: {race}, Emotion: {emotion}")
