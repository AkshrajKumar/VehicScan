import os
import cv2
import time
import threading
import numpy as np
import torch
import imageio
from datetime import datetime
from tkinter import Tk, Label, Button, Frame, filedialog, messagebox, StringVar
from PIL import Image, ImageTk
import tkinter.font as tkFont
import sys
from pathlib import Path
import csv
import warnings
import xml.etree.ElementTree as ET
import subprocess
import platform
import queue
import logging

# --- Suppress Warnings and Logs ---
os.environ["YOLO_SKIP_CHECKS"] = "1"
os.environ["YOLO_VERBOSE"] = "False"
warnings.filterwarnings("ignore", category=FutureWarning)


LOG_DIR = r"C:\MIT_DATA\AVCC_Logs"
os.makedirs(LOG_DIR, exist_ok=True)
current_date = datetime.now().strftime('%d-%m-%Y')
log_file_path = os.path.join(LOG_DIR, f'AVC_{current_date}_log.txt')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file_path),
        logging.StreamHandler()
    ]
)


# --- Configuration Loading from XML ---
try:
    tree = ET.parse('config.xml')
    root = tree.getroot()

    PLAZA_ID = root.findtext('lane_info/PlazaID', 'N/A')
    LANE_NAME = root.findtext('lane_info/LaneName', 'N/A')
    LANE_ID = root.findtext('lane_info/LaneID', 'N/A')
    
    CAMERA_IP = root.findtext('camera/CameraIP', '127.0.0.1')
    IP_CAMERA_RTSP_URL = root.findtext('camera/RTSP_URL', '')
    
    SKIP_TIME_VALUE = int(root.findtext('detection_params/SkipTimeValue', 15))
    THRESHOLD_GENERAL_VEHICLE = float(root.findtext('detection_params/ThresholdGeneralVehicle', 0.65))
    THRESHOLD_CLASS_0 = float(root.findtext('detection_params/ThresholdClass0', 0.30))
    THRESHOLD_TYRE = float(root.findtext('detection_params/ThresholdTyre', 0.50))
    THRESHOLD_DOUBLE_TYRE = float(root.findtext('detection_params/ThresholdDoubleTyre', 0.25))

    X_MIN_DRAW = int(root.findtext('drawing/XMinDraw', 20))
    X_MAX_DRAW = int(root.findtext('drawing/XMaxDraw', 540))
    Y_DETECTION_LINE = int(root.findtext('drawing/YDetectionLine', 190))

    IS_VISIBLE = root.findtext('ui/IsVisible', 'True').lower() == 'true'

except (FileNotFoundError, ET.ParseError) as e:
    temp_root = Tk()
    temp_root.withdraw()
    messagebox.showerror("Configuration Error", f"Failed to load or parse config.xml: {e}\nThe application will now exit.")
    temp_root.destroy()
    sys.exit(1)

# --- Static Paths (Not in XML) ---
YOLO_FILE_PATH = Path(r"C:\sys\yolov5-v6")
MODEL_NAME = Path(r"C:\Windows\armor\weights\temp.pt")
OUTPUT_BASE_DIR = "D:\\MIT_Booth_Module\\"
IMAGE_PATH = os.path.join(OUTPUT_BASE_DIR, "LPCImages")
VIDEO_PROFILE_PATH = os.path.join(OUTPUT_BASE_DIR, "LprVideos")
RESULTS_DIR = os.path.join(OUTPUT_BASE_DIR, "AVCC", "Data")
CSV_FILE_PATH = os.path.join(RESULTS_DIR, "Results.csv")
LATEST_RESULT_TXT_PATH = os.path.join(RESULTS_DIR, "data.txt")
FILENAME_TXT_PATH = os.path.join(RESULTS_DIR, "filename.txt")

# --- Model Loading ---
try:
    if not YOLO_FILE_PATH.joinpath("hubconf.py").exists():
        raise FileNotFoundError(f"Invalid or Corrupt Software at {YOLO_FILE_PATH}")
    if not MODEL_NAME.exists():
        raise FileNotFoundError(f"Invalid License file at {MODEL_NAME}")
    model = torch.hub.load(
        YOLO_FILE_PATH.as_posix(), 'custom',
        path=MODEL_NAME.as_posix(), source='local', force_reload=True
    )
    model.conf = 0.10
    model.eval()
    logging.info("Model loaded successfully.")
    MODEL_LOAD_ERROR = None
except Exception as e:
    logging.error(f"Model load FAILED at import-time: {e}")
    model = None
    MODEL_LOAD_ERROR = str(e)

# --- Global Variables ---
video_capture_stream = None
processing_thread = None
stop_event = threading.Event()

# --- Vehicle Class Mapping ---
CLASSIFICATION_LABELS = {
    1: "Car", 2: "LCV", 3: "Tractor", 4: "Minilcv", 5: "Bus", 6: "MAV",
    7: "Truck", 8: "Auto", 9: "TataAce", 10: "Bike", 11: "EMV", 12: "NA",
    13: "MiniBus", 14: "Tanker", 15: "Traveller", 16: "3Axle", 17: "OSV"
}

# --- CameraStream Class (Robust version for IP Cameras) ---
class CameraStream:
    def __init__(self, src=0):
        self.src, self.stream, self.frame = src, None, None
        self.grabbed, self.started = False, False
        self.read_lock = threading.Lock()
        self.thread = None

    def connect_stream(self):
        if isinstance(self.src, str) and self.src.startswith("rtsp://"):
            self.stream = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 3)
        else:
            self.stream = cv2.VideoCapture(self.src)
        
        if not self.stream.isOpened(): return False
        
        self.grabbed, self.frame = self.stream.read()
        if not self.grabbed or self.frame is None:
            try: self.stream.release()
            except: pass
            return False
        return True

    def start(self):
        if not self.connect_stream(): return None
        self.started = True
        self.thread = threading.Thread(target=self.update, daemon=True); self.thread.start()
        return self

    def update(self):
        while self.started and not stop_event.is_set():
            grabbed, frame = self.stream.read()
            with self.read_lock:
                self.grabbed, self.frame = grabbed, frame
            
            if not grabbed:
                if isinstance(self.src, str) and self.src.startswith("rtsp://"):
                    logging.warning("Video stream unresponsive, attempting restart...")
                    try: self.stream.release()
                    except: pass
                    if not self.connect_stream():
                        logging.error("Failed to restart stream. Stopping thread.")
                        self.started = False
                        break
                else:
                    self.started = False
                    break
            time.sleep(0.01)

    def read(self):
        with self.read_lock:
            return self.frame.copy() if self.grabbed and self.frame is not None else None

    def stop(self):
        self.started = False
        if self.thread and self.thread.is_alive(): self.thread.join(timeout=1)
        if self.stream:
            try: self.stream.release()
            except: pass
        logging.info("CameraStream stopped and released.")

# --- Utility Functions ---
def check_ping(hostname):
    param = '-n' if platform.system().lower() == 'windows' else '-c'
    command = ['ping', param, '1', hostname]
    try:
        return subprocess.run(command, capture_output=True, check=True, timeout=2).returncode == 0
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False

def video_maker(image_name, frame_list):
    os.makedirs(VIDEO_PROFILE_PATH, exist_ok=True)
    try:
        bgr_frame_list = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in frame_list]
        imageio.mimsave(os.path.join(VIDEO_PROFILE_PATH, f'{image_name}.mp4'), bgr_frame_list, fps=10, quality=8)
        logging.info(f"Created video: {image_name}.mp4")
    except Exception as e: logging.error(f"Error creating video: {e}")

def most_frequent(List): return max(set(List), key=List.count) if List else None

def draw_box_on_image(img, boxes, scores, classes, model_class_names):
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    for i in range(len(classes)):
        class_id, score = int(classes[i]), float(scores[i])
        label, color = model_class_names[class_id], (0, 0, 255)
        if class_id == 3: label, color = "Axle", (0, 255, 255)
        elif class_id == 11: label, color = "Multi-axle", (0, 255, 0)
        x1, y1, x2, y2 = [int(c) for c in boxes[i]]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img_bgr, f"{label}: {score:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.line(img_bgr, (X_MIN_DRAW, Y_DETECTION_LINE), (X_MAX_DRAW, Y_DETECTION_LINE), (255, 0, 0), 2)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# --- Main Application Class ---
class AVCCApp:
    def __init__(self, master):
        self.master = master
        master.title(f"AVCC System - {LANE_NAME} ({PLAZA_ID})")
        master.geometry("900x750"); master.configure(bg="#1e1e1e")
        self.title_font = tkFont.Font(family="Segoe UI", size=16, weight="bold")
        self.button_font = tkFont.Font(family="Segoe UI", size=11, weight="bold")

        header_frame = Frame(master, bg="#2d2d2d"); header_frame.pack(fill="x")
        Label(header_frame, text="Automated Vehicle Classifier & Counter", bg="#2d2d2d", fg="white", font=self.title_font).pack(pady=10)
        main_frame = Frame(master, bg="#1e1e1e"); main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self.video_label = Label(main_frame, bg="black"); self.video_label.pack(fill="both", expand=True, pady=5)
        self.result_var = StringVar(value="Last Vehicle: None")
        Label(main_frame, textvariable=self.result_var, bg="#1e1e1e", fg="cyan", font=("Segoe UI", 14, "bold")).pack(pady=8)
        
        self.axle_var = StringVar(value="Total Axles: 0")
        Label(main_frame, textvariable=self.axle_var, bg="#1e1e1e", fg="yellow", font=("Segoe UI", 14, "bold")).pack()
        
        self.status_var = StringVar(value="Status: Ready")
        Label(main_frame, textvariable=self.status_var, bg="#1e1e1e", fg="#00ff00", font=("Segoe UI", 12)).pack()
        control_frame = Frame(master, bg="#252526", height=80); control_frame.pack(fill="x", padx=10, pady=(0,10))
        btn_style = {"bg": "#007acc", "fg": "white", "font": self.button_font, "relief": "flat", "width": 20, "height": 2}
        
        self.btn_ip_cam = Button(control_frame, text="Start IP Camera", command=self.start_ip_camera, **btn_style)
        self.btn_ip_cam.pack(side="left", expand=True, padx=5, pady=10)
        self.btn_load_video = Button(control_frame, text="Load Video File", command=self.load_video, **btn_style); self.btn_load_video.pack(side="left", expand=True, padx=5, pady=10)
        self.btn_stop = Button(control_frame, text="Stop", command=self.stop_processing, state="disabled", **btn_style); self.btn_stop.pack(side="left", expand=True, padx=5, pady=10)

        for path in [IMAGE_PATH, VIDEO_PROFILE_PATH, RESULTS_DIR]: os.makedirs(path, exist_ok=True)

        if model is None:
            if IS_VISIBLE: messagebox.showerror("Model Error", f"Failed to load model: {MODEL_LOAD_ERROR}")
            self.model_loaded_successfully = False; return
        else:
            self.model_class_names = model.names; self.model_loaded_successfully = True

        self.reset_state()
        self.processing_active = False
        self.save_queue = queue.Queue(maxsize=100)
        self.save_thread = threading.Thread(target=self._save_worker, daemon=True); self.save_thread.start()
        self.shutdown_event = threading.Event()
        
        if IS_VISIBLE: self.master.after(500, self.attempt_auto_start)

    def _save_worker(self):
        while True:
            try:
                save_job = self.save_queue.get(timeout=1.0)
                if save_job is None:
                    logging.info("Save worker received termination signal.")
                    self.save_queue.task_done()
                    break
                self.save_vehicle_data(**save_job)
                self.save_queue.task_done()
            except queue.Empty: continue
            except Exception as e: 
                logging.error(f"Error in save worker thread: {e}")
                self.save_queue.task_done()

    def reset_state(self):
        self.status = True
        self.wait_count = 0
        self.gif_list = []
        self.full_image = []
        self.veh_id = []
        self.axle_detections = []
        self.max_axle_count = 0
        self.vehicle_detected = False
        self.vehicle_saved = False
        self.axle_detection_started = False
        self.min_y_position = 9999
        self.last_processed_frame_rgb = None
        # --- NEW TRACKING VARIABLES ---
        self.axle_tracks = {}  # Stores active axle tracks {id: last_x_position}
        self.next_axle_id = 0
        
    def update_status(self, message):
        if IS_VISIBLE: self.status_var.set(f"Status: {message}")
        logging.info(message)

    def update_result(self, vehicle_class_id):
        if IS_VISIBLE:
            label = CLASSIFICATION_LABELS.get(vehicle_class_id, "Unknown") if vehicle_class_id else "None"
            self.result_var.set(f"Last Vehicle: {label}")

    def update_axle_count(self, count):
        if IS_VISIBLE:
            self.axle_var.set(f"Total Axles: {count}")

    def attempt_auto_start(self):
        self.update_status(f"Pinging camera at {CAMERA_IP}...")
        threading.Thread(target=self._ping_and_start, daemon=True).start()

    def _ping_and_start(self):
        if check_ping(CAMERA_IP):
            self.update_status("Camera is reachable. Auto-starting...")
            self.start_ip_camera()
        else:
            self.update_status(f"Camera at {CAMERA_IP} is not reachable. Start manually.")
            
    def start_ip_camera(self):
        self.start_processing(IP_CAMERA_RTSP_URL, "ip_camera")

    def _initiate_connection(self, source, source_type):
        global video_capture_stream; video_capture_stream = CameraStream(src=source)
        if video_capture_stream.start():
            if IS_VISIBLE: self.master.after(0, lambda: self.btn_stop.config(state="normal"))
            self.update_status(f"{source_type.replace('_',' ').title()} running")
            self.processing_active = True; stop_event.clear()
            global processing_thread; processing_thread = threading.Thread(target=self.process_video_stream, daemon=True, args=(source_type,)); processing_thread.start()
        else:
            self.update_status(f"Failed to start {source_type}")
            if IS_VISIBLE:
                self.master.after(0, lambda: self.btn_stop.config(state="disabled"))
                messagebox.showerror("Connection Failed", f"Could not connect to the video source for {source_type}.")

    def start_processing(self, source, source_type):
        self.stop_processing()
        self.update_status(f"Connecting to {source_type.replace('_',' ')}...")
        threading.Thread(target=self._initiate_connection, args=(source, source_type), daemon=True).start()

    def load_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi")])
        if file_path: self.start_processing(file_path, "video_file")

    def stop_processing(self):
        if self.processing_active:
            stop_event.set()
            if processing_thread and processing_thread is not threading.current_thread() and processing_thread.is_alive():
                processing_thread.join(timeout=2)
            if video_capture_stream: video_capture_stream.stop()
            self.processing_active = False
            
            if IS_VISIBLE:
                self.video_label.config(image=''); self.update_result(None)
                self.update_axle_count(0)
                self.btn_stop.config(state="disabled")

            self.update_status("Stopped")
            self.reset_state(); stop_event.clear()

    def log_to_csv(self, class_id):
        try:
            os.makedirs(RESULTS_DIR, exist_ok=True)
            is_new = not os.path.exists(CSV_FILE_PATH)
            with open(CSV_FILE_PATH, 'a', newline='') as f:
                writer = csv.writer(f)
                if is_new: writer.writerow(['Timestamp', 'Vehicle_Class', 'Lane_ID', 'Axle_Count'])
                writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), CLASSIFICATION_LABELS.get(class_id, "Unknown"), LANE_ID, self.max_axle_count])
        except Exception as e: logging.error(f"Error writing to CSV: {e}")

    def update_latest_result_file(self, class_id, log_name):
        try:
            os.makedirs(RESULTS_DIR, exist_ok=True)
            with open(LATEST_RESULT_TXT_PATH, 'w') as f:
                f.write(f"{log_name},{CLASSIFICATION_LABELS.get(class_id, 'Unknown')},{self.max_axle_count},{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            logging.info(f"Updated latest result file with: {CLASSIFICATION_LABELS.get(class_id, 'Unknown')} ({self.max_axle_count} axles)")
        except Exception as e: logging.error(f"Error writing to latest result file: {e}")

    def save_vehicle_data(self, class_id, image_name, log_name, full_image, gif_list):
        try:
            self.log_to_csv(class_id)
            self.update_latest_result_file(class_id, log_name)
            if full_image:
                middle_img = full_image[len(full_image) // 2]
                cv2.imwrite(os.path.join(IMAGE_PATH, f"{image_name}.jpg"), cv2.cvtColor(middle_img, cv2.COLOR_RGB2BGR))
            video_frames = gif_list if class_id == 6 and gif_list else full_image
            if video_frames: video_maker(image_name, video_frames)
        except Exception as e: logging.error(f"CRITICAL ERROR IN SAVING THREAD for '{image_name}'. ERROR: {e}")

    def process_single_frame(self, frame_rgb):
        if frame_rgb is None: return None
        image_np = cv2.resize(frame_rgb, (640, 640))
        try:
            results = model(image_np).xyxy[0]
            boxes, scores, classes = results[:, :4].cpu(), results[:, 4].cpu(), results[:, 5].cpu()
        except IndexError: return draw_box_on_image(image_np, [], [], [], self.model_class_names)
        
        # --- START OF NEW CUMULATIVE COUNTER LOGIC ---
        
        dets, all_valid_boxes, all_valid_scores, all_valid_classes = [], [], [], []
        
        # 1. Process vehicle body detections first
        for i, class_id in enumerate(classes):
            score, class_id_int = float(scores[i]), int(class_id)
            is_vehicle_body = False
            if (score > THRESHOLD_GENERAL_VEHICLE and class_id_int in [1, 2, 4, 6, 10, 12]) or \
               (score > THRESHOLD_CLASS_0 and class_id_int == 0):
                dets.append(boxes[i])
                self.veh_id.append(class_id_int + 1)
                is_vehicle_body = True
            
            if is_vehicle_body:
                all_valid_boxes.append(boxes[i]); all_valid_scores.append(score); all_valid_classes.append(class_id)
                if int(boxes[i][1]) < self.min_y_position: self.min_y_position = int(boxes[i][1])
        
        # 2. Process axle detections with cumulative logic
        current_frame_axle_detections = []
        for i, class_id in enumerate(classes):
            score, class_id_int = float(scores[i]), int(class_id)
            axle_value = 0
            
            if score > THRESHOLD_TYRE and class_id_int == 3:
                axle_value = 1
            elif score > THRESHOLD_DOUBLE_TYRE and class_id_int == 11:
                axle_value = 2
            
            if axle_value > 0:
                x_center = (boxes[i][0] + boxes[i][2]) / 2
                current_frame_axle_detections.append({'x': x_center, 'value': axle_value})
                all_valid_boxes.append(boxes[i]); all_valid_scores.append(score); all_valid_classes.append(class_id)
                self.axle_detection_started = True

        # 3. Match current axles to existing tracks
        MATCHING_THRESHOLD = 75
        matched_track_ids = set()

        for detection in current_frame_axle_detections:
            closest_track_id = -1
            min_dist = float('inf')

            for track_id, last_x in self.axle_tracks.items():
                dist = abs(detection['x'] - last_x)
                if dist < min_dist and track_id not in matched_track_ids:
                    min_dist = dist
                    closest_track_id = track_id
            
            if min_dist < MATCHING_THRESHOLD:
                self.axle_tracks[closest_track_id] = detection['x']
                matched_track_ids.add(closest_track_id)
            else:
                new_id = self.next_axle_id
                self.axle_tracks[new_id] = detection['x']
                # The axle value is only added when a new track is created
                self.max_axle_count += detection['value']
                self.next_axle_id += 1

        # 4. Update vehicle status based on detections in THIS frame
        if len(dets) > 0 or len(current_frame_axle_detections) > 0:
            self.status, self.wait_count, self.vehicle_detected = False, 0, True
        else: 
            self.status, self.wait_count = True, self.wait_count + 1
            
        # --- END OF NEW LOGIC ---

        if not self.status and len(self.full_image) < 1200:
            self.full_image.append(image_np)

        if self.status and self.wait_count > SKIP_TIME_VALUE and (self.veh_id or self.axle_detection_started) and not self.vehicle_saved:
            if self.max_axle_count <= 2:
                default_class = 1
            else:
                default_class = 7
            
            final_veh_class = most_frequent(self.veh_id) if self.veh_id else default_class
            
            if self.max_axle_count >= 7: final_veh_class = 17
            elif self.max_axle_count == 3: final_veh_class = 16
            elif 4 <= self.max_axle_count <= 6: final_veh_class = 6
            
            image_name, log_name = "", ""
            try:
                os.makedirs(RESULTS_DIR, exist_ok=True)
                with open(FILENAME_TXT_PATH, 'r+') as f:
                    line = f.readline().strip()
                    if line:
                        image_name, log_name = [x.strip() for x in line.split(',', 1)] if ',' in line else (line, line)
                        logging.info(f"Using custom filename: '{image_name}', log name: '{log_name}'")
                        f.seek(0); f.truncate()
            except (FileNotFoundError, Exception) as e:
                if not isinstance(e, FileNotFoundError): logging.error(f"Could not read filename.txt: {e}")
            if not image_name:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                default_name = f"AVC_L{LANE_ID}_VIOLATION_{timestamp}"
                image_name, log_name = default_name, default_name
            
            save_job = {"class_id": final_veh_class, "image_name": image_name, "log_name": log_name, "full_image": self.full_image.copy(), "gif_list": []}
            try:
                self.save_queue.put_nowait(save_job); self.vehicle_saved = True
                logging.info(f"Vehicle classified as {CLASSIFICATION_LABELS.get(final_veh_class, 'Unknown')} with {self.max_axle_count} axles")
                if IS_VISIBLE: 
                    self.master.after(0, lambda: self.update_result(final_veh_class))
                    self.master.after(0, lambda: self.update_axle_count(self.max_axle_count))
            except queue.Full: logging.warning("Save queue is full, dropping vehicle data")
            
        if self.status and self.wait_count > SKIP_TIME_VALUE * 2 and self.vehicle_saved: self.reset_state()
        return draw_box_on_image(image_np, all_valid_boxes, all_valid_scores, all_valid_classes, self.model_class_names)

    def process_video_stream(self, source_type):
        frame_count = 0
        PROCESS_EVERY_N_FRAMES = 3 

        while self.processing_active and not stop_event.is_set():
            frame_bgr = video_capture_stream.read()
            if frame_bgr is None:
                if source_type == "video_file":
                    logging.info("End of video file reached. Stopping.")
                    if IS_VISIBLE: self.master.after(50, self.stop_processing)
                    else: self.shutdown_event.set()
                    break
                time.sleep(0.1); continue
            
            frame_count += 1
            processed_frame_rgb = None

            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                processed_frame_rgb = self.process_single_frame(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                if processed_frame_rgb is not None:
                    self.last_processed_frame_rgb = processed_frame_rgb
            else:
                processed_frame_rgb = self.last_processed_frame_rgb
            
            if processed_frame_rgb is not None and IS_VISIBLE:
                try:
                    img = Image.fromarray(processed_frame_rgb)
                    img.thumbnail((800, 600))
                    tk_img = ImageTk.PhotoImage(img)
                    self.master.after(0, lambda i=tk_img: (self.video_label.config(image=i), setattr(self.video_label, 'image', i)))
                except Exception as e: logging.error(f"Error updating UI image: {e}")
            
            time.sleep(0.01)
            
    def wait_for_save_completion(self):
        self.save_queue.join()
        logging.info("All save jobs completed")

if __name__ == "__main__":
    if model is None: sys.exit(1)
    
    root = Tk()
    if not IS_VISIBLE: root.withdraw()

    app = AVCCApp(root)
    if not app.model_loaded_successfully:
        if IS_VISIBLE: root.destroy()
        sys.exit(1)

    if IS_VISIBLE:
        logging.info("Starting in VISIBLE mode.")
        def on_close():
            logging.info("Closing application...")
            app.stop_processing()
            app.save_queue.put(None) 
            app.wait_for_save_completion()
            root.destroy()
            sys.exit(0)
        root.protocol("WM_DELETE_WINDOW", on_close)
        root.mainloop()
    else:
        logging.info("="*40)
        logging.info("Starting in INVISIBLE mode.")
        logging.info("The application is running in the background.")
        logging.info("To stop, use Task Manager or restart the PC.")
        logging.info("="*40)
        app.attempt_auto_start()
        
        try:
            app.shutdown_event.wait()
            logging.info("Shutdown event received. Stopping application.")
        except KeyboardInterrupt:
            logging.info("\nCTRL+C detected. Shutting down gracefully...")
        
        app.stop_processing()
        app.save_queue.put(None)
        app.wait_for_save_completion()
        logging.info("Shutdown complete.")
        sys.exit(0)