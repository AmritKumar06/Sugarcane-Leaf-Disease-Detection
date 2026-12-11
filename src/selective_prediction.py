
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

from model import build_model, DEVICE
from dataset_loader import validation_loader


# ----------------------------------
# 1. Configuration
# ----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

NUM_PASSES = 10
TARGET_ACCURACY = 0.90

CLASSES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]


# ----------------------------------
# 2. Load model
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
# 4. Generate validation predictions
# ----------------------------------

records = []

print("Generating validation MC Dropout predictions...")

for images, labels in validation_loader:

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

    entropy = -torch.sum(
        mean_probabilities *
        torch.log(mean_probabilities.clamp(min=1e-10)),
        dim=1
    )

    for i in range(len(labels)):

        records.append({

            "actual_class": CLASSES[labels[i].item()],

            "predicted_class": CLASSES[
                predicted_classes[i].item()
            ],

            "confidence": confidence[i].item(),

            "entropy": entropy[i].item(),

            "correct": (
                predicted_classes[i].cpu().item()
                == labels[i].item()
            )
        })


df = pd.DataFrame(records)


# ----------------------------------
# 5. Select threshold using validation
# ----------------------------------

best_threshold = None
best_coverage = -1
best_accuracy = 0

# Test candidate thresholds
for threshold in [x / 100 for x in range(50, 101)]:

    accepted = df["confidence"] >= threshold

    if accepted.sum() == 0:
        continue

    coverage = accepted.mean()

    accuracy = df.loc[accepted, "correct"].mean()

    if (
        accuracy >= TARGET_ACCURACY
        and coverage > best_coverage
    ):

        best_threshold = threshold
        best_coverage = coverage
        best_accuracy = accuracy


# ----------------------------------
# 6. Save decision threshold
# ----------------------------------

if best_threshold is None:

    print("\nNo threshold achieved the target accuracy.")

    print("Do not force a reliable/uncertain threshold.")

else:

    print("\nSELECTED DECISION THRESHOLD")
    print("--------------------------------")

    print(f"Confidence threshold: {best_threshold:.2f}")

    print(f"Accepted accuracy: {best_accuracy * 100:.2f}%")

    print(f"Coverage: {best_coverage * 100:.2f}%")

    threshold_info = pd.DataFrame([{
        "confidence_threshold": best_threshold,
        "target_accuracy": TARGET_ACCURACY,
        "validation_accuracy_accepted": best_accuracy,
        "validation_coverage": best_coverage,
        "validation_samples": len(df),
        "num_passes": NUM_PASSES
    }])

    threshold_info.to_json(
        OUTPUT_DIR / "decision_threshold.json",
        orient="records",
        indent=4
    )

    print("\nThreshold saved successfully!")


# ----------------------------------
# 7. Save validation predictions
# ----------------------------------

df.to_csv(
    OUTPUT_DIR / "validation_uncertainty.csv",
    index=False
)

print("\nValidation prediction report saved.")
print("Selective prediction analysis completed!")
