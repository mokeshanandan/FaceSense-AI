import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# -----------------------------
# 1. SETTINGS
# -----------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATASET_PATH = "dataset/processed/fer2013/test"

MODEL_PATH = "models/emotion/best_resnet18_colab.pth"

EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]


# -----------------------------
# 2. LOAD TEST DATASET
# -----------------------------

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

test_dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

print("Test images:", len(test_dataset))
print("Classes:", test_dataset.classes)


# -----------------------------
# 3. LOAD RESNET18 MODEL
# -----------------------------

model = models.resnet18(weights=None)

model.conv1 = nn.Conv2d(
    3, 64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

model.maxpool = nn.Identity()

model.fc = nn.Linear(
    model.fc.in_features,
    7
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

print("\nModel loaded successfully!")


# -----------------------------
# 4. MODEL EVALUATION
# -----------------------------

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


# -----------------------------
# 5. ACCURACY
# -----------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\nOverall Accuracy:",
      round(accuracy * 100, 2), "%")


# -----------------------------
# 6. CLASSIFICATION REPORT
# -----------------------------

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=test_dataset.classes,
        digits=4,
        zero_division=0
    )
)


# -----------------------------
# 7. CONFUSION MATRIX
# -----------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=test_dataset.classes,
    yticklabels=test_dataset.classes
)

plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")

plt.title("FER-2013 Emotion Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "results/emotion/confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")
