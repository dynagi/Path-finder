import sys
import cv2
import pygame
import os
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QPlainTextEdit
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
from deepface import DeepFace

# Directories
DB_PATH = "my_db/"
MP3_PATH = "mp3_sounds"
CAPTURED_IMG = "capture.jpg"

# Ensure required folders exist
os.makedirs(DB_PATH, exist_ok=True)
os.makedirs(MP3_PATH, exist_ok=True)

class VideoWidgetttt(QWidget):
    def __init__(self):
        super().__init__()

        # Initialize webcam
        self.video = cv2.VideoCapture(0)
        self.frame = None

        # UI Components
        self.video_label = QLabel(self)
        self.recognize_button = QPushButton("📸 Recognize Face", self)
        self.infer_button = QPushButton("🔍 Infer Face", self)
        self.result_textbox = QPlainTextEdit(self)
        self.result_textbox.setReadOnly(True)

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addWidget(self.recognize_button)
        layout.addWidget(self.infer_button)
        layout.addWidget(self.result_textbox)
        self.setLayout(layout)

        # Timer for video updates
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_video)
        self.timer.start(30)

        # Connect buttons
        self.recognize_button.clicked.connect(self.recognize_face)
        self.infer_button.clicked.connect(self.infer_face)

    def update_video(self):
        """Updates the video stream."""
        ret, self.frame = self.video.read()
        if not ret:
            return

        self.frame = cv2.flip(self.frame, 1)  # Flip horizontally
        height, width, channel = self.frame.shape
        bytes_per_line = 3 * width
        qimage = QImage(self.frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        self.video_label.setPixmap(QPixmap.fromImage(qimage))

    def recognize_face(self):
        """Recognizes a face from the camera frame."""
        print("📸 Recognizing Face...")

        if self.frame is not None:
            cv2.imwrite(CAPTURED_IMG, self.frame)  # Save frame

            # Call DeepFace for recognition
            try:
                dfs = DeepFace.find(img_path=CAPTURED_IMG, db_path=DB_PATH, model_name="Facenet", distance_metric="euclidean_l2")

                if isinstance(dfs, list) and len(dfs) > 0 and not dfs[0].empty:
                    recognized_name = os.path.splitext(os.path.basename(dfs[0]['identity'][0]))[0]  # Extract recognized name
                    self.result_textbox.setPlainText(f"✅ Recognized: {recognized_name}")
                    self.play_mp3(recognized_name)
                else:
                    self.result_textbox.setPlainText("❌ No matching face found.")
            except Exception as e:
                print(f"⚠️ Face Recognition Error: {e}")
                self.result_textbox.setPlainText("⚠️ Recognition error.")

    def infer_face(self):
        """Infers facial attributes (age, gender, race, emotion)."""
        print("🔍 Inferring Face Attributes...")

        if self.frame is not None:
            cv2.imwrite(CAPTURED_IMG, self.frame)  # Save frame

            # Call DeepFace for inference
            try:
                objs = DeepFace.analyze(img_path=CAPTURED_IMG, actions=['age', 'gender', 'race', 'emotion'])

                if isinstance(objs, list) and len(objs) > 0:
                    attributes = objs[0]  # Extract first detected face

                    # Extract main attributes
                    age = attributes.get('age', 'Unknown')
                    face_confidence = attributes.get('face_confidence', 'N/A')

                    gender_probs = attributes.get('gender', {})
                    race_probs = attributes.get('race', {})
                    emotion_probs = attributes.get('emotion', {})

                    dominant_gender = attributes.get('dominant_gender', 'Unknown')
                    dominant_race = attributes.get('dominant_race', 'Unknown')
                    dominant_emotion = attributes.get('dominant_emotion', 'Unknown')

                    # Format gender, race, and emotion probabilities
                    gender_details = "\n".join([f"{k}: {v:.2f}%" for k, v in gender_probs.items()])
                    race_details = "\n".join([f"{k}: {v:.2f}%" for k, v in race_probs.items()])
                    emotion_details = "\n".join([f"{k}: {v:.2f}%" for k, v in emotion_probs.items()])

                    result = (
                        f"👤 **Face Confidence**: {face_confidence * 100:.2f}%\n\n"
                        f"🧑 **Age**: {age}\n\n"
                        f"⚤ **Gender Probabilities**:\n{gender_details}\n\n"
                        f"🌎 **Race Probabilities**:\n{race_details}\n\n"
                        f"🙂 **Emotion Probabilities**:\n{emotion_details}\n\n"
                        f"🎯 **Dominant Gender**: {dominant_gender}\n"
                        f"🎯 **Dominant Race**: {dominant_race}\n"
                        f"🎯 **Dominant Emotion**: {dominant_emotion}"
                    )

                    self.result_textbox.setPlainText(result)
                    self.play_mp3(f"Age {age}, Gender {dominant_gender}, Race {dominant_race}, Emotion {dominant_emotion}")

                else:
                    self.result_textbox.setPlainText("❌ No face detected.")
            except Exception as e:
                print(f"⚠️ Face Inference Error: {e}")
                self.result_textbox.setPlainText("⚠️ Inference error.")

    def play_mp3(self, text):
        """Plays an MP3 file if it exists for a recognized person."""
        mp3_file = os.path.join(MP3_PATH, f"{text}.mp3")
        if os.path.exists(mp3_file):
            print(f"🔊 Playing MP3: {mp3_file}")
            pygame.mixer.init()
            pygame.mixer.music.load(mp3_file)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                continue
        else:
            print(f"❌ No MP3 found for {text}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VideoWidgetttt()
    window.show()
    sys.exit(app.exec_())
