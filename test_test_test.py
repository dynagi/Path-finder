import sys
import cv2
import pygame
import os
import yolo
import time
import path_finding as pf
import midas_single_image as midas
import socket
import threading
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QPushButton, QListWidgetItem, QPlainTextEdit,QCheckBox, QSizePolicy
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt,QThread,pyqtSignal
import blip
import deepface_recognizer as deepface
from ElevenLabs.eleven_labs import play_audio
import pyttsx3
import numpy as np
from pyqtgraph import PlotWidget, plot
import pyqtgraph as pg
from playsound import playsound
from deepface_recognizer import recognize_face  # Import functions from deepface_recognizer.py
import subprocess
from test_tracker import VideoWidgetttt

PORT = 5050
SERVER= socket.gethostbyname(socket.gethostname())
ADDR = (SERVER, PORT)
HEADER = 64
FORMAT = 'utf-8'
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(ADDR)
DB_PATH = "my_db/"
MP3_PATH = "mp3_sounds"
CAPTURED_IMG = "capture.jpg"


os.makedirs(DB_PATH, exist_ok=True)
os.makedirs(MP3_PATH, exist_ok=True)

def create_tracker():
    # Create tracker object
    # tracker = cv2.TrackerCSRT_create() # slow, accurate, bad track loss detection
    tracker = cv2.TrackerKCF_create() # fast, less accurate, good track loss detection
    return tracker

class WifiThread(QThread):
    finished= pyqtSignal()

    def __init__(self, wifi_control, parent=None):
        super().__init__(parent)
        self.wifi_control= wifi_control

    def run(self):
        self.wifi_control()
        #trigger button environment description when action variable is 1

def get_bounding_box(frame, objects, locations, index):
    xmin, ymin, xmax, ymax = [int(v) for v in locations[index]]
    return (xmin, ymin, xmax - xmin, ymax - ymin)

class VideoWidget(QWidget):
    def open_test_tracker(self):
        """Opens test_tracker.py as a separate GUI process."""
        print("🚀 Opening Test Tracker GUI...")
        subprocess.Popen(["python", "test_tracker.py"])
    def __init__(self):

        super().__init__()
        self.action = 1
        self.yolo_model = yolo.load_yolo()
        self.blip_processor, self.blip_model = blip.setup_model()
        self.tracker = create_tracker()
        self.video = cv2.VideoCapture(0)
        self.frame = None
        self.raw_frame = None
        self.objects = []
        self.locations = []
        self.bbox = None
        self.tracking = False
        self.tracked_objects = {}
        self.recent_objects = {}
        self.navigation_started = False
        self.model, self.transform, self.net_w, self.net_h, self.device = midas.init()

        self.video_label = QLabel(self)
        self.objects_list = QListWidget(self)
        self.recent_objects_list = QListWidget(self)
        self.back_button = QPushButton("Back to YOLO mode", self)
        self.navigate_button = QPushButton("Navigate", self)
        self.navigate_button.hide()
        self.caption_textbox = QPlainTextEdit(self)
        self.caption_textbox.setReadOnly(True)
        self.describe_button = QPushButton("Describe environment", self)
        #self.facerecognize_button = QPushButton("Recognize face", self)
        self.facerecognize_button = QPushButton("📸 Face Analysis", self)
        self.facerecognize_button.clicked.connect(self.open_test_tracker)
        self.faceinfer_button = QPushButton("Infer face", self)
        self.face_textbox = QPlainTextEdit(self)
        self.face_textbox.setReadOnly(True)
        self.fps_graph = PlotWidget(self)
        self.fps_graph.setYRange(0, 60)  # Set Y-axis max value to 60

        self.fps_data=[]
        self.max_fps_data_points = 100

        self.current_time = 0
        self.last_played_time = 0


        


        video_layout = QVBoxLayout()
        video_layout.addWidget(self.video_label)
        video_layout.addWidget(self.objects_list)
        video_layout.addWidget(self.back_button)
        video_layout.addWidget(self.navigate_button)
        video_layout.addWidget(self.describe_button)
        video_layout.addWidget(self.caption_textbox)
        video_layout.addWidget(self.facerecognize_button)
        video_layout.addWidget(self.faceinfer_button)
        video_layout.addWidget(self.face_textbox)
        #add a checkbox named wifi that triggers wifi_control function
        self.wifi_checkbox = QCheckBox("Wifi", self)
        video_layout.addWidget(self.wifi_checkbox)
        video_layout.addWidget(self.fps_graph)

        sidebar_layout = QVBoxLayout()
        sidebar_layout.addWidget(QLabel("Recently appeared objects:"))
        sidebar_layout.addWidget(self.recent_objects_list)

        main_layout = QHBoxLayout()
        main_layout.addLayout(video_layout)
        main_layout.addLayout(sidebar_layout)
        self.setLayout(main_layout)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_video)
        self.timer.start(30)

        self.recent_objects_timer = QTimer()
        self.recent_objects_timer.timeout.connect(self.update_recent_objects)
        self.recent_objects_timer.start(3000)

        self.recent_objects_list.itemClicked.connect(self.start_tracking)
        self.back_button.clicked.connect(self.switch_to_yolo_mode)
        self.navigate_button.clicked.connect(self.toggle_navigation)
        self.describe_button.clicked.connect(self.describe_environment)
        self.facerecognize_button.clicked.connect(self.recognize_face)
        self.faceinfer_button.clicked.connect(self.infer_face)
        self.wifi_checkbox.stateChanged.connect(self.toggle_wifi_thread)

    def update_fps_graph(self, fps):
        self.fps_data.append(fps)
        if len(self.fps_data) > self.max_fps_data_points:
            self.fps_data.pop(0)
        self.fps_graph.clear()
        self.fps_graph.plot(self.fps_data, pen=pg.mkPen(color=(255, 0, 0), width=2))

    def update_video(self):
        """Updates the video stream, processes frames, and tracks objects."""
        
        t1 = time.time()
        ret, self.frame = self.video.read()
        
        if not ret:
            print("Error: Unable to read video frame.")
            return
        
        self.raw_frame = self.frame.copy()

        if not self.tracking:
            # YOLO object detection
            result = yolo.inference(self.frame, model=self.yolo_model)
            self.frame = result[2]
            self.objects = result[0]
            self.locations = result[1]

            self.objects_list.clear()
            for obj in self.objects:
                item = QListWidgetItem(obj)
                self.objects_list.addItem(item)

            # Initialize tracking for detected objects
            for obj_name, bbox in self.tracked_objects.items():
                if obj_name in self.objects:
                    index = self.objects.index(obj_name)
                    self.bbox = get_bounding_box(self.frame, self.objects, self.locations, index)
                    
                    self.tracker = create_tracker()
                    self.tracker.init(self.frame, self.bbox)
                    
                    self.tracking = True
                    self.navigate_button.show()
                    break

        else:
            success, self.bbox = self.tracker.update(self.frame)

            if success:
                x, y, w, h = [int(v) for v in self.bbox]
                cv2.rectangle(self.frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Ensure navigation only starts when tracking is active
                if self.navigation_started and self.raw_frame is not None:
                    self.start_navigation()
            else:
                self.switch_to_yolo_mode()  # Reset if tracking fails

        t2 = time.time()
        fps = 1 / (t2 - t1) if (t2 - t1) > 0 else 0
        fps = min(fps, 60)  # Cap FPS at 60

        self.update_fps_graph(fps)

        # Display FPS on frame
        cv2.putText(self.frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Resize frame for better visibility
        scale_factor = 1.3
        self.frame = cv2.resize(self.frame, (int(self.frame.shape[1] * scale_factor), int(self.frame.shape[0] * scale_factor)))

        # Convert frame to QImage and display in PyQt label
        height, width, channel = self.frame.shape
        bytes_per_line = 3 * width
        qimage = QImage(self.frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        self.video_label.setPixmap(QPixmap.fromImage(qimage))


    def toggle_wifi_thread(self,state):
        if state:
            self.wifi_thread = WifiThread(self.wifi_control)
            self.wifi_thread.start()
        else:
            self.wifi_thread.quit()
    def wifi_control(self):
        #trigger button environment description when action variable is 1
        s.listen()
        while self.wifi_checkbox.isChecked():
            conn, addr = s.accept()
            thread = threading.Thread(target=self.handle_client, args=(conn, addr))
            thread.start()
            #get value from thread if 0 then stop it
            if thread.join() == 0:
                break
            print(f"[ACTIVE CONNECTIONS] {threading.active_count() - 1}")

    def handle_client(self,conn, addr):
        print("This is handle_client")
        print(f"[NEW CONNECTION] {addr} connected.")
        connected = True
        while connected:
            msg_length = conn.recv(HEADER).decode(FORMAT)
            print(msg_length)
            #parse this string to get acction form it GET /face HTTP/1.1
            parsed = msg_length.split(" ")
            val = parsed[1][1:]
            if msg_length:
                print(f"[{addr}] {val}")
                if val== 'env':
                    print(f"[{addr}] {msg_length} env desc")
                    self.describe_environment()
                if val== 'Face':
                    print(f"[{addr}] {msg_length} face infer")
                    self.infer_face()
                if val== 'Ai':
                    print(f"[{addr}] {msg_length}")
                    self.recognize_face()
                if val== 'nav':
                    print(f"[{addr}] {msg_length}")
                    self.toggle_navigation()
                    if self.navigation_started:
                        self.start_navigation()
                if val== 'Disconnect':
                    connected = False
                    print(f"[{addr}] {msg_length}")
                    print("Disconnected")
                    conn.close()
                    break
                else:
                    print(f"[{addr}] {msg_length}")
                    self.start_tracking(val)
        #return value to thread to stop it
        return 0


    def update_recent_objects(self):
        #print("This is update_recent_objects")
        current_time = time.time()
        for obj in self.objects:
            if obj not in self.recent_objects:
                self.recent_objects[obj] = current_time

        expired_objects = [obj for obj, timestamp in self.recent_objects.items() if current_time - timestamp > 30]
        for obj in expired_objects:
            del self.recent_objects[obj]

        self.recent_objects_list.clear()
        for obj in self.recent_objects:
            item = QListWidgetItem(obj)
            if obj in self.tracked_objects:
                item.setBackground(Qt.green)
            self.recent_objects_list.addItem(item)

    def start_tracking(self, item):
        print("This is start_tracking")
        try:
            obj_name = item.text()
        except:
            obj_name = item

        if obj_name in self.tracked_objects:
            del self.tracked_objects[obj_name]
            item.setBackground(Qt.white)
            self.navigate_button.hide()
        else:
            self.tracked_objects[obj_name] = None
            item.setBackground(Qt.green)
            if self.tracking:
                self.navigate_button.show()

    def switch_to_yolo_mode(self):
        print("This is switch_to_yolo_mode")
        self.tracking = False
        self.navigate_button.hide()

    def toggle_navigation(self):
        print("This is toggle_navigation")
        self.navigation_started = not self.navigation_started
        if self.navigation_started:
            self.navigate_button.setText("Navigating...")
            # set button color
            self.navigate_button.setStyleSheet("background-color: green")

        else:
            self.navigate_button.setText("Navigate")
            # set button color
            self.navigate_button.setStyleSheet("background-color: white")

    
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
                
    def describe_environment(self):
        print("This is describe_environment")
        if self.frame is not None:
            # Convert the frame to an RGB image
            image = cv2.cvtColor(self.raw_frame, cv2.COLOR_BGR2RGB)
            caption_text = blip.caption(image,processor = self.blip_processor,model = self.blip_model)
            # Generate the caption using the Blip model
            # is_money = blip.caption(image,processor = self.blip_processor,model = self.blip_model)
            # if is_money == 'yes':
                # money_dict = {}
                # denomination = blip.caption(image,text = 'list all the denominations of money present in the image?',processor = self.blip_processor,model = self.blip_model)
                # denomination = blip.caption(image,text = 'list all the colors of the bills in the image?',processor = self.blip_processor,model = self.blip_model)
                # print(f'various denominations of money present in the image: {denomination}')
                # convert denomination to list by splitting the string with _ character
                # denominations = denomination.split(' ')
                # for den in denominations:
                    # count = blip.caption(image,text = f'how many bank {den} Rupee notes are there in the image?',processor = self.blip_processor,model = self.blip_model)
                    # money_dict[den] = count
                # list out all the denominations and their counts in a string separated by commas
                # money_text = ', '.join([f'{k}rs: x{v}' for k, v in money_dict.items()])
                # caption_text = f'There are {money_text}  bank notes in the image'
            # else:
                # caption_text = 'There is no bank note in the image'

            # Display the caption in the text box
            self.caption_textbox.setPlainText(caption_text)
            play_audio(caption_text)

    def moving_average_smoothing(self,path, window_size=5):
        smoothed_path = []
        for i in range(len(path)):
            start = max(0, i - window_size // 2)
            end = min(len(path), i + window_size // 2 + 1)
            avg_point = np.mean(path[start:end], axis=0).astype(int)
            smoothed_path.append(avg_point)
        return smoothed_path


    def angle_between_vectors(self,v1, v2):
        dot_product = np.dot(v1, v2)
        magnitude_product = np.linalg.norm(v1) * np.linalg.norm(v2)
        angle = np.arccos(dot_product / magnitude_product) * (180 / np.pi)
        return angle

    def direction_from_angle(self,angle, threshold=30):
        if angle < -threshold:
            return "left"
        elif angle > threshold:
            return "right"
        else:
            return "forward"
    def save_frame(self):
        """Saves the current frame and returns True if successful."""
        if self.raw_frame is None:
            return False  # No frame available to save
        cv2.imwrite("saved_frame.jpg", self.raw_frame)
        return True
    

    def get_depth_map(self):
        """Returns the depth map of the current frame."""
        if self.raw_frame is None:
            return None  # No frame available
        
        # Placeholder logic - replace with actual depth computation
        gray_frame = cv2.cvtColor(self.raw_frame, cv2.COLOR_BGR2GRAY)
        depth_map = cv2.applyColorMap(gray_frame, cv2.COLORMAP_JET)  # Simulated depth map
        return depth_map

    def draw_navigation_path(self, path):
            """Draws the navigation path on the frame."""
            if not hasattr(self, 'frame'):
                print("Error: Frame not found in VideoWidget")
                return
            
            if not path:
                print("No path to draw.")
                return
            
            # Draw the path on the frame
            for i in range(len(path) - 1):
                cv2.line(self.frame, path[i], path[i + 1], (255, 0, 0), 2)


    def display_direction_on_screen(self, direction):
        """Displays the navigation direction on the screen."""
        if direction is None:
            print("Error: No direction data available.")
            return

        # Convert the direction to a string
        direction_text = f"Direction: {direction}"

        # Overlay direction text on the frame
        if hasattr(self, 'frame'):
            cv2.putText(self.frame, direction_text, (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            print("Error: Frame not found in VideoWidget.")

     # Ensure you have this library installed (`pip install pyttsx3`)

    def play_navigation_audio(self, direction):
        """Plays pre-recorded MP3 audio files based on navigation direction."""
        
        # Initialize pygame mixer
        pygame.mixer.init()

        # Determine the correct audio file based on direction
        dx, dy = direction
        if dx < 0:
            audio_file = "left.mp3"
        elif dx > 0:
            audio_file = "right.mp3"
        elif dy < 0:
            audio_file = "forward.mp3"
        else:
            audio_file = "stop.mp3"

        # Load and play the MP3 file
        try:
            pygame.mixer.music.load(audio_file)
            pygame.mixer.music.play()
        except Exception as e:
            print(f"Error playing {audio_file}: {e}")


    def compute_navigation_direction(self, path):
        """Computes the navigation direction and distance left based on the given path."""
        if not path:
            print("Error: No path provided to compute navigation direction.")
            return None, None  # Avoids breaking execution

        # Example logic (You may replace this with your own path-processing logic)
        start = path[0]
        end = path[-1]

        direction_vector = (end[0] - start[0], end[1] - start[1])
        distance_left = ((direction_vector[0] ** 2) + (direction_vector[1] ** 2)) ** 0.5

        return direction_vector, distance_left

    def start_navigation(self):
        """Starts navigation by tracking an object and computing the path."""
        
        direction = ''

        if not (self.tracking and self.bbox):
            print("Tracking not enabled or no bounding box detected.")
            return

        # Extract target point from bounding box
        x, y, w, h = [int(v) for v in self.bbox]
        target_point = (x + w // 2, y + h)
        cv2.circle(self.frame, target_point, 5, (0, 0, 255), -1)
        
        # Save the frame
        if not self.save_frame():
            print("Failed to save frame.")
            return

        # Get the depth map
        # Get the depth map
        depth_map = self.get_depth_map()
        if depth_map is None:
            print("Error: Depth map could not be retrieved.")
            return

        # Convert depth map to grayscale if necessary
        if len(depth_map.shape) == 3 and depth_map.shape[2] == 3:
            depth_map = cv2.cvtColor(depth_map, cv2.COLOR_BGR2GRAY)

        # Compute the path to the target
        path_result = pf.path_to_point(target_point, depth_map)
        if path_result is None:
            print("No path found.")
            return


        path, depth_map_with_path = path_result

        # Smooth the navigation path
        smoothed_path = self.moving_average_smoothing(path)
        
        

        print("Navigation path drawn successfully.")
        # Draw navigation path on the frame
        self.draw_navigation_path(smoothed_path)

        # Compute direction and distance left
        direction, distance_left = self.compute_navigation_direction(smoothed_path)

        print(f'Direction: {direction}, Distance Left: {distance_left}px')

        # Display the direction on the screen
        self.display_direction_on_screen(direction)

        # Play navigation audio
        self.play_navigation_audio(direction)

        # Show depth map and navigation output
        cv2.imshow('Depth Map', depth_map_with_path)
        cv2.imshow('Navigation', self.frame)

    


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VideoWidget()
    window.show()
    sys.exit(app.exec_())