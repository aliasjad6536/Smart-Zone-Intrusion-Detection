# Smart Zone Intrusion Detection System

A real-time Computer Vision surveillance pipeline built with **OpenCV**, **Flask**, and **Docker**. It isolates moving subjects via background subtraction, filters sensor noise with morphological operations, and triggers automated visual + disk alerts when an intruder enters a calibrated polygonal Region of Interest (ROI).

## Technical Pipeline
1. **Stream Ingestion:** Captures live video feeds via `cv2.VideoCapture` and `cap_from_youtube` (extensible to RTSP/IP webcams).
2. **Background Subtraction:** Uses **MOG2 (`cv2.createBackgroundSubtractorMOG2`)** with binary thresholding (`254`) to separate foreground motion from static backgrounds and shadows.
3. **Morphological Filtering:** Applies **Opening** (`MORPH_OPEN`) and **Dilation** (`cv2.dilate`) with a `5x5` kernel to remove false-positive pixel noise.
4. **Spatial Intrusion Logic:** Extracts external contours (`cv2.findContours`), computes the subject's ground-contact point (`(x + w/2, y + h)`), and checks intersection against the restricted ROI using `cv2.pointPolygonTest`.
5. **Automated Evidence Logging:** Records intrusion frames to `.avi` video and saves timestamped `.jpg` snapshots with a 1-second cooldown.
6. **Containerized Web Streaming:** Serves the processed MJPEG stream over Flask on port `7860`, packaged in Docker for consistent local and cloud deployment.

## Run Locally with Docker
```bash
docker build -t smart-zone-intrusion .
docker run -p 7860:7860 -v "${PWD}/alerts:/app/alerts" smart-zone-intrusion