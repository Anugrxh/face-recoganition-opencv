from flask import Flask, render_template, Response, request
import cv2
import datetime
import os
import time

app = Flask(__name__)

# --- Configuration ---
SAVE_DIR = "recordings"
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# --- Global Variables ---
# We create the camera object once and share it.
camera = cv2.VideoCapture(0)

# Global state for recording
recording = False
video_writer = None

# Load the pre-trained Haar Cascade model
try:
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise IOError("Could not load haarcascade_frontalface_default.xml")
except Exception as e:
    print(f"Error loading cascade classifier: {e}")
    exit()


def generate_frames():
    """
    Captures frames, performs face detection, and yields them for streaming.
    If recording is active, it also writes frames to a file.
    """
    global recording, video_writer

    while True:
        # Capture frame-by-frame from our single camera object
        success, frame = camera.read()  
        if not success:
            print("Error: Failed to capture frame.")
            break
        
        # --- Face Detection Logic ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # --- Recording Logic ---
        if recording and video_writer is not None:
            # Write the processed frame to the video file
            video_writer.write(frame)

        # --- Streaming Logic ---
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue # Skip frame if encoding fails
        
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # KEY CHANGE: Add a small delay to regulate the frame rate
        # This helps prevent the timestamp errors when recording.
        time.sleep(0.05) # ~20 frames per second


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# --- Endpoints for Recording ---

@app.route('/start_record', methods=['POST'])
def start_record():
    global recording, video_writer
    if not recording:
        # Get frame dimensions directly from our global camera object
        frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Create a unique filename with timestamp
        now = datetime.datetime.now()
        filename = f"recording_{now.strftime('%Y-%m-%d_%H-%M-%S')}.avi"
        filepath = os.path.join(SAVE_DIR, filename)

        # Define the codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        video_writer = cv2.VideoWriter(filepath, fourcc, 20.0, (frame_width, frame_height))
        
        recording = True
        
        print(f"Started recording to {filepath}")
        return {"status": "success", "message": f"Recording started: {filename}"}
    return {"status": "error", "message": "Already recording"}

@app.route('/stop_record', methods=['POST'])
def stop_record():
    global recording, video_writer
    if recording:
        recording = False
        if video_writer is not None:
            video_writer.release()
            video_writer = None
        print("Stopped recording.")
        return {"status": "success", "message": "Recording stopped and saved."}
    return {"status": "error", "message": "Not currently recording"}


if __name__ == "__main__":
    app.run(debug=True)