import cv2
import mediapipe as mp
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models/face/face_landmarker.task"


def draw_face_mesh(image):

    if image is None:
        return image

    height, width = image.shape[:2]

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=5
    )

    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:

        result = detector.detect(mp_image)

    output = image.copy()

    if not result.face_landmarks:
        return output

    connections = (
        mp.tasks.vision.FaceLandmarksConnections
        .FACE_LANDMARKS_TESSELATION
    )

    for landmarks in result.face_landmarks:

        # Draw facial mesh connections
        for connection in connections:

            start = landmarks[connection.start]
            end = landmarks[connection.end]

            point1 = (
                int(start.x * width),
                int(start.y * height)
            )

            point2 = (
                int(end.x * width),
                int(end.y * height)
            )

            cv2.line(
                output,
                point1,
                point2,
                (0, 255, 0),
                1
            )

    return output
