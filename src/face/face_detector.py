import cv2
import mediapipe as mp
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models/face/face_landmarker.task"


def detect_and_crop_faces(image, num_faces=5):

    if image is None:
        return []

    height, width = image.shape[:2]

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=num_faces
    )

    face_crops = []

    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:

        result = detector.detect(mp_image)

    if not result.face_landmarks:
        return []

    for landmarks in result.face_landmarks:

        x_values = [int(p.x * width) for p in landmarks]
        y_values = [int(p.y * height) for p in landmarks]

        x_min = max(0, min(x_values))
        y_min = max(0, min(y_values))
        x_max = min(width, max(x_values))
        y_max = min(height, max(y_values))

        face_width = x_max - x_min
        face_height = y_max - y_min

        if face_width <= 0 or face_height <= 0:
            continue

        margin_x = int(face_width * 0.10)
        margin_y = int(face_height * 0.10)

        x1 = max(0, x_min - margin_x)
        y1 = max(0, y_min - margin_y)
        x2 = min(width, x_max + margin_x)
        y2 = min(height, y_max + margin_y)

        face_crop = image[y1:y2, x1:x2]

        if face_crop.size > 0:
            face_crops.append(face_crop)

    return face_crops
