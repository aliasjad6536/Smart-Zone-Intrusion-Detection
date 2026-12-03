import cv2
import numpy as np
import os
import time
from datetime import datetime
from flask import Flask, Response, render_template_string

app = Flask(__name__)
os.makedirs("alerts", exist_ok=True)

# Priority 1: Local demo.mp4 (Best for Docker & Hugging Face Cloud)
# Priority 2: YouTube / IP Webcam fallback
LOCAL_VIDEO = "demo.mp4"
FALLBACK_URL = "https://www.youtube.com/shorts/9emhnxU2_LA"

restricted_zone = np.array([[140, 202], [354, 202], [354, 538], [140, 538]], np.int32)

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out_video = cv2.VideoWriter('alerts/alert_recording.avi', fourcc, 20.0, (447, 562))

def open_video_source():
    if os.path.exists(LOCAL_VIDEO):
        cap = cv2.VideoCapture(LOCAL_VIDEO)
        if cap.isOpened():
            print(f"[INFO] Loaded local video: {LOCAL_VIDEO}", flush=True)
            return cap
    try:
        from cap_from_youtube import cap_from_youtube
        print("[INFO] Trying YouTube stream...", flush=True)
        return cap_from_youtube(FALLBACK_URL, '720p')
    except Exception as e:
        print(f"[ERROR] Stream failed: {e}", flush=True)
        return None

def make_status_frame(message):
    blank = np.zeros((562, 447, 3), dtype=np.uint8)
    cv2.putText(blank, "STREAM STANDBY", (95, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (56, 189, 248), 2)
    cv2.putText(blank, message, (45, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    _, buffer = cv2.imencode('.jpg', blank)
    return buffer.tobytes()

def generate_frames():
    cap = open_video_source()
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
    kernel = np.ones((5, 5), np.uint8)
    last_save_time = 0

    while True:
        if cap is None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + make_status_frame("Place demo.mp4 in project folder") + b'\r\n')
            time.sleep(2)
            cap = open_video_source()
            continue

        ret, frame = cap.read()
        if not ret:
            # Loop video seamlessly from frame 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                cap.release()
                cap = open_video_source()
                continue
            bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

        frame = cv2.resize(frame, (447, 562))

        # Background Subtraction & Shadow Removal
        fg_mask = bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)

        # Morphological Noise Removal
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        # Draw Restricted Zone Polygon
        cv2.polylines(frame, [restricted_zone], isClosed=True, color=(0, 255, 0), thickness=2)

        # Contour Detection & Spatial Check
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        intrusion_detected = False

        for cnt in contours:
            if cv2.contourArea(cnt) > 1000:
                x, y, w, h = cv2.boundingRect(cnt)
                feet_coord = (int(x + w / 2), int(y + h))
                result = cv2.pointPolygonTest(restricted_zone, feet_coord, False)

                if result >= 0:
                    intrusion_detected = True
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.circle(frame, feet_coord, 5, (0, 0, 255), -1)
                else:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 100, 0), 2)

        # Alert UI & Evidence Logging
        if intrusion_detected:
            cv2.polylines(frame, [restricted_zone], isClosed=True, color=(0, 0, 255), thickness=3)
            current_time = time.time()
            timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

            cv2.putText(frame, f"ALERT! {timestamp_str}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            out_video.write(frame)

            if current_time - last_save_time > 1.0:
                image_name = f"alerts/intrusion_{timestamp_str}.jpg"
                cv2.imwrite(image_name, frame)
                print(f"[ALERT] Evidence saved: {image_name}", flush=True)
                last_save_time = current_time

        ret, buffer = cv2.imencode('.jpg', frame)
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

        # Control playback speed (~25 FPS) for smooth browser streaming
        time.sleep(0.04)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Smart Zone Intrusion Detection</title>
    <style>
        body { background-color: #0f172a; color: #f8fafc; font-family: 'Segoe UI', Arial, sans-serif; text-align: center; padding: 20px; margin: 0; }
        h1 { color: #38bdf8; margin-bottom: 5px; }
        p { color: #94a3b8; margin-top: 0; }
        .video-box { border: 3px solid #334155; border-radius: 12px; display: inline-block; overflow: hidden; margin-top: 15px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
        .badge { background: #1e293b; color: #22c55e; padding: 6px 14px; border-radius: 20px; font-size: 13px; display: inline-block; margin-top: 10px; border: 1px solid #334155; }
    </style>
</head>
<body>
    <h1>Smart Zone Intrusion Detection System</h1>
    <p>MOG2 Background Subtraction • Morphological Filtering • Spatial ROI Polygons</p>
    <div class="badge">● LIVE OPENCV STREAM ACTIVE</div><br>
    <div class="video-box">
        <img src="{{ url_for('video_feed') }}" width="447" height="562" alt="Live Security Stream">
    </div>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)