
from pathlib import Path
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from model import build_model, DEVICE
from dataset_loader import test_loader


# ----------------------------------
# 1. Configuration
# ----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CLASSES = [
    "Healthy",
    "Mosaic",
    "Redrot",
    "Rust",
    "Yellow"
]

NUM_PASSES = 10


# ----------------------------------
# 2. Load trained model
# ----------------------------------

print("Loading trained MobileNetV3 model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = build_model()
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)

print("Model loaded successfully!")


# ----------------------------------
# 3. Enable only Dropout layers
# ----------------------------------

def enable_mc_dropout(model):

    # Keep BatchNorm and other layers in evaluation mode
    model.eval()

    # Activate only dropout layers
    for module in model.modules():

        if isinstance(module, nn.Dropout):
            module.train()


# ----------------------------------
# 4. Perform MC Dropout predictions
# ----------------------------------

all_results = []

correct = 0
total = 0

print("\nSTARTING MC DROPOUT INFERENCE")
print("--------------------------------")

for images, labels in test_loader:

    images = images.to(DEVICE)

    # Store predictions from repeated passes
    predictions = []

    enable_mc_dropout(model)

    with torch.no_grad():

        for _ in range(NUM_PASSES):

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)

            predictions.append(probabilities)

    # Shape: [passes, batch, classes]
    predictions = torch.stack(predictions)

    # Mean predictive probability
    mean_probabilities = predictions.mean(dim=0)

    # Predictive variance
    predictive_variance = predictions.var(
        dim=0,
        unbiased=False
    ).mean(dim=1)

    # Predictive entropy
    predictive_entropy = -torch.sum(
        mean_probabilities *
        torch.log(mean_probabilities.clamp(min=1e-10)),
        dim=1
    )

    # Expected entropy
    pass_entropies = -torch.sum(
        predictions *
        torch.log(predictions.clamp(min=1e-10)),
        dim=2
    )

    expected_entropy = pass_entropies.mean(dim=0)

    # Mutual information
    mutual_information = (
        predictive_entropy - expected_entropy
    ).clamp(min=0)

    # Final predictions
    confidence, predicted_classes = mean_probabilities.max(dim=1)

    # Compare with actual labels
    correct += (predicted_classes.cpu() == labels).sum().item()
    total += labels.size(0)

    # Store individual results
    for i in range(len(labels)):

        all_results.append({

            "actual_class": CLASSES[labels[i].item()],

            "predicted_class": CLASSES[
                predicted_classes[i].item()
            ],

            "confidence": confidence[i].item(),

            "predictive_entropy": predictive_entropy[i].item(),

            "predictive_variance": predictive_variance[i].item(),

            "mutual_information": mutual_information[i].item(),

            "correct": (
                predicted_classes[i].cpu().item()
                == labels[i].item()
            )
        })


# ----------------------------------
# 5. Calculate overall results
# ----------------------------------

mc_accuracy = 100 * correct / total

results_df = pd.DataFrame(all_results)

print("\nMC DROPOUT RESULTS")
print("--------------------------------")

print(f"Prediction passes: {NUM_PASSES}")
print(f"Test images: {total}")
print(f"MC Dropout accuracy: {mc_accuracy:.2f}%")

print(
    "Average confidence:",
    f"{results_df['confidence'].mean() * 100:.2f}%"
)

print(
    "Average predictive entropy:",
    f"{results_df['predictive_entropy'].mean():.4f}"
)

print(
    "Average predictive variance:",
    f"{results_df['predictive_variance'].mean():.6f}"
)

print(
    "Average mutual information:",
    f"{results_df['mutual_information'].mean():.4f}"
)


# ----------------------------------
# 6. Save results
# ----------------------------------

results_df.to_csv(
    OUTPUT_DIR / "mc_dropout_results.csv",
    index=False
)

summary = pd.DataFrame([{
    "passes": NUM_PASSES,
    "test_accuracy": mc_accuracy,
    "average_confidence": results_df["confidence"].mean(),
    "average_predictive_entropy": results_df["predictive_entropy"].mean(),
    "average_predictive_variance": results_df["predictive_variance"].mean(),
    "average_mutual_information": results_df["mutual_information"].mean()
}])

summary.to_csv(
    OUTPUT_DIR / "mc_dropout_summary.csv",
    index=False
)

print("\nResults saved successfully!")

print("\nMC DROPOUT COMPLETED")
