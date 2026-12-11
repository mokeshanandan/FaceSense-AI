import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Emotion classes
EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# Create ResNet18 model
def create_model():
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

    return model

# Load trained model
model = create_model()

checkpoint = torch.load(
    "models/emotion/best_resnet18_colab.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.to(device)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Input image
image_path = input("Enter image path: ")

image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found!")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

faces = face_detector.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

if len(faces) == 0:
    print("No face detected!")
    exit()

# Predict emotion for each face
for (x, y, w, h) in faces:

    face = image[y:y+h, x:x+w]

    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(face_rgb)

    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted = torch.max(probabilities, 1)

    emotion = EMOTIONS[predicted.item()]
    percentage = confidence.item() * 100

    print("Emotion:", emotion)
    print("Confidence:", f"{percentage:.2f}%")

    cv2.rectangle(
        image,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        f"{emotion}: {percentage:.1f}%",
        (x, y-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

# Save result
output_path = "results/emotion/prediction_output.jpg"

import os
os.makedirs("results/emotion", exist_ok=True)

cv2.imwrite(output_path, image)

print("Output saved at:", output_path)
