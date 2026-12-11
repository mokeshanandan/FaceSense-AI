import cv2
import time
import torch
import torch.nn as nn
import mediapipe as mp

from torchvision import models, transforms


# ==========================================
# 1. DEVICE AND EMOTION CLASSES
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]


# ==========================================
# 2. LOAD TRAINED RESNET18 MODEL
# ==========================================

model = models.resnet18(weights=None)

model.conv1 = nn.Conv2d(
    3, 64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

model.maxpool = nn.Identity()

model.fc = nn.Linear(model.fc.in_features, 7)

checkpoint = torch.load(
    "models/emotion/resnet18_finetuned_best.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)

model.to(device)
model.eval()

print("ResNet18 emotion model loaded successfully!")


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ==========================================
# 4. EMOTION PREDICTION
# ==========================================

def predict_emotion(face):

    if face is None or face.size == 0:
        return None, 0.0

    # Convert BGR to RGB
    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    # Apply same preprocessing as training
    image = transform(face_rgb)

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    emotion = EMOTIONS[predicted.item()]

    percentage = confidence.item() * 100

    return emotion, percentage


# ==========================================
# 5. MEDIAPIPE FACE LANDMARKER
# ==========================================

BaseOptions = mp.tasks.BaseOptions

FaceLandmarker = mp.tasks.vision.FaceLandmarker

FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/face/face_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

# Full facial mesh connections
connections = (
    mp.tasks.vision.FaceLandmarksConnections
    .FACE_LANDMARKS_TESSELATION
)


# ==========================================
# 6. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam not available!")
    exit()

print("Webcam started successfully!")
print("Press Q to quit.")

start_time = time.time()


# ==========================================
# 7. LIVE FACE MESH AND EMOTION DETECTION
# ==========================================

with FaceLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Unable to read webcam frame.")
            break

        height, width, _ = frame.shape

        # IMPORTANT: Preserve clean frame before drawing mesh
        original_frame = frame.copy()

        # Convert frame to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(
            original_frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(
            (time.time() - start_time) * 1000
        )

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        # ==================================
        # FACE DETECTED
        # ==================================

        if result.face_landmarks:

            for face_landmarks in result.face_landmarks:

                # ----------------------------------
                # A. GET 478 LANDMARK COORDINATES
                # ----------------------------------

                points = []

                for landmark in face_landmarks:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                # ----------------------------------
                # B. DRAW FACIAL MESH
                # ----------------------------------

                for connection in connections:

                    if hasattr(connection, "start"):
                        start_idx = connection.start
                        end_idx = connection.end
                    else:
                        start_idx, end_idx = connection

                    point1 = points[start_idx]
                    point2 = points[end_idx]

                    cv2.line(
                        frame,
                        point1,
                        point2,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA
                    )

                # ----------------------------------
                # C. CALCULATE FACE BOUNDING BOX
                # ----------------------------------

                x_values = [point[0] for point in points]
                y_values = [point[1] for point in points]

                x_min = max(0, min(x_values))
                y_min = max(0, min(y_values))

                x_max = min(width, max(x_values))
                y_max = min(height, max(y_values))

                # Draw face rectangle
                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (255, 0, 0),
                    2
                )

                # ----------------------------------
                # D. IMPROVE FACE CROP
                # ----------------------------------

                face_width = x_max - x_min
                face_height = y_max - y_min

                if face_width <= 0 or face_height <= 0:
                    continue

                # Add a small margin around face
                margin_x = int(face_width * 0.10)
                margin_y = int(face_height * 0.10)

                crop_x1 = max(0, x_min - margin_x)
                crop_y1 = max(0, y_min - margin_y)

                crop_x2 = min(width, x_max + margin_x)
                crop_y2 = min(height, y_max + margin_y)

                # IMPORTANT:
                # Crop from original_frame, not frame.
                # This prevents green mesh lines affecting prediction.

                face_crop = original_frame[
                    crop_y1:crop_y2,
                    crop_x1:crop_x2
                ]

                # ----------------------------------
                # E. PREDICT EMOTION
                # ----------------------------------

                if face_crop.size > 0:

                    emotion, confidence = predict_emotion(
                        face_crop
                    )

                    if emotion is not None:

                        label = (
                            f"{emotion.upper()} "
                            f"{confidence:.2f}%"
                        )

                        cv2.putText(
                            frame,
                            label,
                            (x_min, max(30, y_min - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA
                        )

        else:

            cv2.putText(
                frame,
                "No face detected",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # ==================================
        # 8. DISPLAY OUTPUT
        # ==================================

        cv2.imshow(
            "Face Mesh + Emotion Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# ==========================================
# 9. RELEASE WEBCAM
# ==========================================

cap.release()

cv2.destroyAllWindows()

print("Program closed successfully!")
