import cv2
import torch
from torchvision import transforms
from src.emotion.model import create_model

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Seven FER-2013 emotion classes
EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

# Load the fine-tuned model
model = create_model(num_classes=7)

checkpoint = torch.load(
    "models/emotion/resnet18_finetuned_best.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

# Same preprocessing used during training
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


def predict_face(face_bgr):

    if face_bgr is None or face_bgr.size == 0:
        return None

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

    input_tensor = transform(face_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    scores = {
        emotion: round(probabilities[i].item() * 100, 2)
        for i, emotion in enumerate(EMOTIONS)
    }

    dominant = max(scores, key=scores.get)

    return {
        "scores": scores,
        "dominant_expression": dominant,
        "dominant_percentage": scores[dominant]
    }


if __name__ == "__main__":
    print("Common emotion predictor loaded successfully!")
    print("Classes:", EMOTIONS)
    print("Device:", DEVICE)
