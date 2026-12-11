import cv2
import mediapipe as mp
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models/face/face_landmarker.task"
OUTPUT_DIR = BASE_DIR / "results/face"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_face(image_path):

    # Check image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Cannot read image.")
        return

    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Create MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    # Configure Face Landmarker
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=5
    )

    # Detect facial landmarks
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:

        result = detector.detect(mp_image)

    # Check face detection
    if not result.face_landmarks:
        print("No face detected.")
        return

    print("Faces detected:", len(result.face_landmarks))

    annotated_image = rgb_image.copy()

    # Draw facial mesh
    from mediapipe.tasks.python.vision import drawing_utils
    from mediapipe.tasks.python.vision import drawing_styles

    for face_landmarks in result.face_landmarks:

        print("Landmarks detected:", len(face_landmarks))

        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style()
        )

        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style()
        )

    # Convert RGB to BGR
    output_image = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_RGB2BGR
    )

    # Save result
    output_path = OUTPUT_DIR / "face_mesh_output.jpg"

    cv2.imwrite(str(output_path), output_image)

    print("Face mesh saved at:", output_path)


if __name__ == "__main__":

    image_path = input("Enter image path: ")

    detect_face(image_path)
