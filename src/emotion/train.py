import os
import torch
import torch.nn as nn
import torch.optim as optim

from collections import Counter
from src.emotion.dataset_loader import load_datasets
from src.emotion.model import create_model

DEVICE = torch.device("cpu")
BATCH_SIZE = 32
EPOCHS = 9
LEARNING_RATE = 0.001

MODEL_PATH = "models/emotion/best_resnet18.pth"

os.makedirs("models/emotion", exist_ok=True)
os.makedirs("results/emotion", exist_ok=True)


def main():
    torch.set_num_threads(6)

    train_loader, test_loader = load_datasets(BATCH_SIZE)

    # Calculate class weights
    counts = Counter(train_loader.dataset.targets)
    total = sum(counts.values())

    weights = [
        total / (7 * counts[i])
        for i in range(7)
    ]

    class_weights = torch.tensor(weights, dtype=torch.float32)

    # Create model
    model = create_model().to(DEVICE)

    # Load saved Epoch 1 model
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )

    print("\nSaved model loaded successfully!")

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = 38.44

    for epoch in range(EPOCHS):
        model.train()

        running_loss = 0.0
        correct = 0
        total_train = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total_train += labels.size(0)

        train_accuracy = 100 * correct / total_train

        # Testing
        model.eval()

        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                outputs = model(images.to(DEVICE))
                predictions = outputs.argmax(dim=1)

                test_correct += (
                    predictions.cpu() == labels
                ).sum().item()

                test_total += labels.size(0)

        test_accuracy = 100 * test_correct / test_total
        average_loss = running_loss / len(train_loader)

        print(f"\nEpoch [{epoch + 2}/10]")
        print(f"Training Loss: {average_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Testing Accuracy: {test_accuracy:.2f}%")

        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("Best model saved!")

    print("\nTraining completed!")
    print(f"Best testing accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    main()
