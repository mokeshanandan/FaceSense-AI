import cv2
import torch
from torchvision import models, transforms
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Four CASME expression classes
STRESS_CLASSES = [
    "Tense",
    "Repression",
    "Disgust",
    "Surprise"
]

# Create four-class ResNet18
model = models.resnet18(weights=None)

model.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1, padding=1, bias=False
)

model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 4)

checkpoint = torch.load(
    "models/stress/casme_4class_resnet18.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

# Preprocessing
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


def predict_stress(face_bgr):

    if face_bgr is None or face_bgr.size == 0:
        return None

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

    input_tensor = transform(face_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    scores = {
        emotion: round(probabilities[i].item() * 100, 2)
        for i, emotion in enumerate(STRESS_CLASSES)
    }

    stress_score = round(
        scores["Tense"] + scores["Repression"], 2
    )

    return {
        "expression_scores": scores,
        "stress_score": stress_score,
        "status": "Stress-related cues detected"
                  if stress_score >= 50
                  else "Lower stress-related cues"
    }


if __name__ == "__main__":
    print("Four-class expression predictor loaded!")
    print("Classes:", STRESS_CLASSES)
    print("Device:", DEVICE)
