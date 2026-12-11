import torch.nn as nn
from torchvision import models


def create_model(num_classes=7):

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
        num_classes
    )

    return model


if __name__ == "__main__":
    model = create_model()

    print(model)
    print("\nResNet18 emotion model created successfully!")
