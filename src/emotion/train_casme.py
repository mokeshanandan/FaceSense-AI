import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from src.emotion.model import create_model

CLASSES = ["tense", "repression", "disgust", "surprise"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class CASMEDataset(Dataset):
    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)
        self.df = df[df["emotion"].isin(CLASSES)].reset_index(drop=True)

        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,)*3, (0.5,)*3)
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        image = self.transform(image)
        label = CLASSES.index(row["emotion"])
        return image, label

train_ds = CASMEDataset("dataset/annotations/train.csv")
test_ds = CASMEDataset("dataset/annotations/test.csv")

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=8)

model = create_model(num_classes=4).to(DEVICE)

counts = train_ds.df["emotion"].value_counts()
weights = torch.tensor(
    [len(train_ds) / (4 * counts[c]) for c in CLASSES],
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

best_accuracy = 0
Path("models/emotion").mkdir(parents=True, exist_ok=True)

for epoch in range(1, 31):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    model.eval()
    correct = total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            predictions = outputs.argmax(1).cpu()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    print(f"Epoch {epoch:02d}/30 | Loss: {total_loss/len(train_loader):.4f} | Test accuracy: {accuracy:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "accuracy": accuracy
        }, "models/emotion/resnet18_casme_4class.pth")

print("\nTraining complete.")
print("Best test accuracy:", round(best_accuracy, 2), "%")
print("Saved: models/emotion/resnet18_casme_4class.pth")
