
from pathlib import Path
import json

import torch
import torch.nn as nn
import pandas as pd

from model import build_model, DEVICE
from dataset_loader import test_loader


# ----------------------------------
# 1. Configuration
# ----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

CLASSES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]
NUM_PASSES = 10

# Load threshold selected using validation data
with open(OUTPUT_DIR / "decision_threshold.json") as f:
    threshold_data = json.load(f)

CONFIDENCE_THRESHOLD = threshold_data[0]["confidence_threshold"]


# ----------------------------------
# 2. Load trained model
# ----------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = build_model()
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)


# ----------------------------------
# 3. Enable MC Dropout
# ----------------------------------

def enable_mc_dropout():

    model.eval()

    for module in model.modules():

        if isinstance(module, nn.Dropout):
            module.train()


# ----------------------------------
# 4. Generate test predictions
# ----------------------------------

records = []

print("Evaluating selective prediction on test data...")

for images, labels in test_loader:

    images = images.to(DEVICE)

    predictions = []

    enable_mc_dropout()

    with torch.no_grad():

        for _ in range(NUM_PASSES):

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)

            predictions.append(probabilities)

    predictions = torch.stack(predictions)

    mean_probabilities = predictions.mean(dim=0)

    confidence, predicted_classes = mean_probabilities.max(dim=1)

    for i in range(len(labels)):

        conf = confidence[i].item()

        predicted = predicted_classes[i].item()

        actual = labels[i].item()

        accepted = conf >= CONFIDENCE_THRESHOLD

        records.append({
            "actual_class": CLASSES[actual],
            "predicted_class": CLASSES[predicted],
            "confidence": conf,
            "correct": predicted == actual,
            "accepted": accepted,
            "status": "Reliable" if accepted else "Manual Verification"
        })


# ----------------------------------
# 5. Calculate selective metrics
# ----------------------------------

df = pd.DataFrame(records)

accepted_df = df[df["accepted"]]

total = len(df)
accepted_count = len(accepted_df)
rejected_count = total - accepted_count

coverage = accepted_count / total

if accepted_count > 0:
    selective_accuracy = accepted_df["correct"].mean()
else:
    selective_accuracy = float("nan")

overall_accuracy = df["correct"].mean()

rejection_rate = rejected_count / total

print("\nSELECTIVE PREDICTION RESULTS")
print("--------------------------------")

print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.2f}")
print(f"Total test images: {total}")
print(f"Accepted images: {accepted_count}")
print(f"Rejected images: {rejected_count}")

print(f"Test coverage: {coverage * 100:.2f}%")
print(f"Selective accuracy: {selective_accuracy * 100:.2f}%")
print(f"Overall accuracy: {overall_accuracy * 100:.2f}%")
print(f"Rejection rate: {rejection_rate * 100:.2f}%")


# ----------------------------------
# 6. Save results
# ----------------------------------

df.to_csv(
    OUTPUT_DIR / "test_selective_predictions.csv",
    index=False
)

summary = pd.DataFrame([{
    "threshold": CONFIDENCE_THRESHOLD,
    "total_images": total,
    "accepted_images": accepted_count,
    "rejected_images": rejected_count,
    "coverage": coverage,
    "selective_accuracy": selective_accuracy,
    "overall_accuracy": overall_accuracy,
    "rejection_rate": rejection_rate
}])

summary.to_csv(
    OUTPUT_DIR / "selective_test_summary.csv",
    index=False
)

print("\nSelective prediction evaluation completed!")
