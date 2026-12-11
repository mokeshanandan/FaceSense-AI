import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DATASET_PATH = "dataset/processed/fer2013"

EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

def load_datasets(batch_size=32):

    train_dataset = datasets.ImageFolder(
        os.path.join(DATASET_PATH, "train"),
        transform=transform
    )

    test_dataset = datasets.ImageFolder(
        os.path.join(DATASET_PATH, "test"),
        transform=transform
    )

    print("Emotion classes:", train_dataset.classes)
    print("Training images:", len(train_dataset))
    print("Testing images:", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = load_datasets()

    images, labels = next(iter(train_loader))

    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
    print("Dataset loader working successfully!")
