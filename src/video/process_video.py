import cv2
import mediapipe as mp
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
INPUT_VIDEO = BASE_DIR / "face_test.mp4"
OUTPUT_VIDEO = BASE_DIR / "results/video/face_mesh_output.mp4"
MODEL_PATH = BASE_DIR / "models/face/face_landmarker.task"

# Create output folder
OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision

options = Vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=Vision.RunningMode.VIDEO,
    num_faces=5
)

# Open input video
cap = cv2.VideoCapture(str(INPUT_VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Output video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO), fourcc, fps, (width, height)
)

frame_number = 0
total_faces = 0

with Vision.FaceLandmarker.create_from_options(options) as detector:

    while True:
        success, frame = cap.read()

        if not success:
            break

        # Convert frame to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Timestamp in milliseconds
        timestamp_ms = int(frame_number * 1000 / fps)

        # Detect face landmarks
        results = detector.detect_for_video(
            mp_image, timestamp_ms
        )

        # Draw facial mesh
        if results.face_landmarks:
            total_faces += len(results.face_landmarks)

            for landmarks in results.face_landmarks:
                connections = (
                    mp.tasks.vision.FaceLandmarksConnections
                )

                # Draw face mesh
                for connection in connections.FACE_LANDMARKS_TESSELATION:
                    start = landmarks[connection.start]
                    end = landmarks[connection.end]

                    x1, y1 = int(start.x * width), int(start.y * height)
                    x2, y2 = int(end.x * width), int(end.y * height)

                    cv2.line(
                        frame, (x1, y1), (x2, y2),
                        (0, 255, 0), 1
                    )

                # Draw face contours
                for connection in connections.FACE_LANDMARKS_CONTOURS:
                    start = landmarks[connection.start]
                    end = landmarks[connection.end]

                    x1, y1 = int(start.x * width), int(start.y * height)
                    x2, y2 = int(end.x * width), int(end.y * height)

                    cv2.line(
                        frame, (x1, y1), (x2, y2),
                        (0, 0, 255), 1
                    )

        # Display frame number
        cv2.putText(
            frame,
            f"Frame: {frame_number}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        writer.write(frame)
        frame_number += 1

        if frame_number % 30 == 0:
            print(f"Processed {frame_number} frames")

# Release resources
cap.release()
writer.release()

print("\nVideo processing completed!")
print("Total frames processed:", frame_number)
print("Total face detections across frames:", total_faces)
print("Output saved at:", OUTPUT_VIDEO)
