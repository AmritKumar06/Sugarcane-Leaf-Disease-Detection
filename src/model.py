
import torch
import torch.nn as nn

from torchvision import models
from torchvision.models import MobileNet_V3_Large_Weights


# ----------------------------------
# 1. Configuration
# ----------------------------------

CLASSES = [
    "Healthy",
    "Mosaic",
    "Redrot",
    "Rust",
    "Yellow"
]

NUM_CLASSES = len(CLASSES)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ----------------------------------
# 2. Load pretrained MobileNetV3
# ----------------------------------

def build_model():

    print("Loading pretrained MobileNetV3-Large...")

    model = models.mobilenet_v3_large(
        weights=MobileNet_V3_Large_Weights.DEFAULT
    )

    # Freeze feature extraction layers
    for param in model.features.parameters():
        param.requires_grad = False

    # Get input features of final layer
    input_features = model.classifier[-1].in_features

    # Replace final classification layer
    model.classifier[-1] = nn.Linear(
        input_features,
        NUM_CLASSES
    )

    return model


# ----------------------------------
# 3. Initialize model
# ----------------------------------

if __name__ == "__main__":

    model = build_model()

    model = model.to(DEVICE)

    print("\nMODEL INFORMATION")
    print("-----------------------------")

    print("Architecture: MobileNetV3-Large")
    print("Number of classes:", NUM_CLASSES)
    print("Device:", DEVICE)

    # Count trainable parameters
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Trainable parameters:", trainable_params)
    print("Total parameters:", total_params)

    # Test model with a dummy image
    dummy_input = torch.randn(1, 3, 224, 224).to(DEVICE)

    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    print("\nOUTPUT VERIFICATION")
    print("-----------------------------")

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    print("\nModel initialized successfully!")
