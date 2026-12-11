import cv2
import mediapipe as mp
import time

BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision

MODEL_PATH = "models/face/face_landmarker.task"

options = Vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=Vision.RunningMode.VIDEO,
    num_faces=5
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_number = 0
previous_time = time.time()

with Vision.FaceLandmarker.create_from_options(options) as detector:

    while True:
        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame")
            break

        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms = int(frame_number * 1000 / 30)

        results = detector.detect_for_video(
            mp_image, timestamp_ms
        )

        if results.face_landmarks:

            connections = Vision.FaceLandmarksConnections

            for landmarks in results.face_landmarks:

                for connection in connections.FACE_LANDMARKS_TESSELATION:
                    start = landmarks[connection.start]
                    end = landmarks[connection.end]

                    x1, y1 = int(start.x * width), int(start.y * height)
                    x2, y2 = int(end.x * width), int(end.y * height)

                    cv2.line(
                        frame, (x1, y1), (x2, y2),
                        (0, 255, 0), 1
                    )

        current_time = time.time()
        fps = 1 / max(current_time - previous_time, 0.0001)
        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Live Facial Landmark Detection", frame)

        frame_number += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

print("Live webcam detection stopped.")
