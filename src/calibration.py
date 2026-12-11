
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

from model import build_model, DEVICE
from dataset_loader import validation_loader, test_loader


# ----------------------------------
# 1. Configuration
# ----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

CLASSES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]

NUM_CLASSES = len(CLASSES)
NUM_BINS = 15

OUTPUT_DIR.mkdir(exist_ok=True)


# ----------------------------------
# 2. Load model
# ----------------------------------

print("Loading trained model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = build_model()
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()


# ----------------------------------
# 3. Collect logits and labels
# ----------------------------------

def collect_logits(loader):

    all_logits = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            logits = model(images)

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    return (
        torch.cat(all_logits),
        torch.cat(all_labels)
    )


print("Collecting validation predictions...")

val_logits, val_labels = collect_logits(validation_loader)

print("Collecting test predictions...")

test_logits, test_labels = collect_logits(test_loader)


# ----------------------------------
# 4. Temperature Scaling
# ----------------------------------

temperature = nn.Parameter(torch.ones(1))

optimizer = optim.LBFGS(
    [temperature],
    lr=0.01,
    max_iter=100
)

criterion = nn.CrossEntropyLoss()


def closure():

    optimizer.zero_grad()

    # Keep temperature positive
    scaled_logits = val_logits / temperature.clamp(min=0.05)

    loss = criterion(scaled_logits, val_labels)

    loss.backward()

    return loss


print("\nOptimizing temperature...")

optimizer.step(closure)

optimal_temperature = temperature.detach().clamp(min=0.05).item()

print("Optimal temperature:", optimal_temperature)


# ----------------------------------
# 5. ECE calculation
# ----------------------------------

def calculate_ece(probabilities, labels):

    confidences, predictions = probabilities.max(dim=1)

    accuracies = predictions.eq(labels)

    ece = torch.zeros(1)

    bin_boundaries = torch.linspace(0, 1, NUM_BINS + 1)

    for i in range(NUM_BINS):

        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]

        if i == 0:
            mask = (
                (confidences >= lower) &
                (confidences <= upper)
            )
        else:
            mask = (
                (confidences > lower) &
                (confidences <= upper)
            )

        if mask.sum() > 0:

            accuracy_in_bin = accuracies[mask].float().mean()

            confidence_in_bin = confidences[mask].mean()

            ece += (
                mask.float().mean() *
                torch.abs(accuracy_in_bin - confidence_in_bin)
            )

    return ece.item()


# ----------------------------------
# 6. Brier Score calculation
# ----------------------------------

def calculate_brier(probabilities, labels):

    targets = torch.nn.functional.one_hot(
        labels,
        num_classes=NUM_CLASSES
    ).float()

    return torch.mean(
        torch.sum((probabilities - targets) ** 2, dim=1)
    ).item()


# ----------------------------------
# 7. Evaluate calibration
# ----------------------------------

def evaluate_calibration(logits, labels, temp):

    probabilities = torch.softmax(
        logits / temp,
        dim=1
    )

    nll = criterion(
        logits / temp,
        labels
    ).item()

    ece = calculate_ece(probabilities, labels)

    brier = calculate_brier(probabilities, labels)

    accuracy = (
        probabilities.argmax(dim=1) == labels
    ).float().mean().item()

    confidence = probabilities.max(dim=1).values.mean().item()

    return {
        "Accuracy": accuracy,
        "Average Confidence": confidence,
        "ECE": ece,
        "NLL": nll,
        "Brier Score": brier
    }


# ----------------------------------
# 8. Before and after comparison
# ----------------------------------

before = evaluate_calibration(
    test_logits,
    test_labels,
    1.0
)

after = evaluate_calibration(
    test_logits,
    test_labels,
    optimal_temperature
)

results = pd.DataFrame(
    [before, after],
    index=["Before Calibration", "After Calibration"]
)

print("\nCALIBRATION RESULTS")
print("--------------------------------")

print(results.round(4))

results.to_csv(
    OUTPUT_DIR / "calibration_results.csv"
)

print("\nResults saved successfully!")

print("\nCALIBRATION COMPLETED")
