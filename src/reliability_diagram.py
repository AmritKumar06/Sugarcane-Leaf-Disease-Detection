
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from model import build_model, DEVICE
from dataset_loader import test_loader


# ----------------------------------
# 1. Configuration
# ----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

TEMPERATURE = 1.188533067703247
NUM_BINS = 15

OUTPUT_DIR.mkdir(exist_ok=True)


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
model.eval()


# ----------------------------------
# 3. Collect test logits
# ----------------------------------

logits_list = []
labels_list = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        logits = model(images)

        logits_list.append(logits.cpu())
        labels_list.append(labels.cpu())

logits = torch.cat(logits_list)
labels = torch.cat(labels_list)


# ----------------------------------
# 4. Calculate reliability data
# ----------------------------------

def get_reliability_data(logits, labels, temperature):

    probabilities = torch.softmax(
        logits / temperature,
        dim=1
    )

    confidence, predictions = probabilities.max(dim=1)

    accuracy = predictions.eq(labels)

    bin_confidence = []
    bin_accuracy = []

    boundaries = torch.linspace(0, 1, NUM_BINS + 1)

    for i in range(NUM_BINS):

        if i == 0:
            mask = (
                (confidence >= boundaries[i]) &
                (confidence <= boundaries[i + 1])
            )
        else:
            mask = (
                (confidence > boundaries[i]) &
                (confidence <= boundaries[i + 1])
            )

        if mask.sum() > 0:

            bin_confidence.append(
                confidence[mask].mean().item()
            )

            bin_accuracy.append(
                accuracy[mask].float().mean().item()
            )

    return bin_confidence, bin_accuracy


# ----------------------------------
# 5. Before and after calibration
# ----------------------------------

before_conf, before_acc = get_reliability_data(
    logits, labels, 1.0
)

after_conf, after_acc = get_reliability_data(
    logits, labels, TEMPERATURE
)


# ----------------------------------
# 6. Plot reliability diagram
# ----------------------------------

plt.figure(figsize=(8, 7))

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.plot(
    before_conf,
    before_acc,
    marker="o",
    label="Before Calibration"
)

plt.plot(
    after_conf,
    after_acc,
    marker="s",
    label="After Temperature Scaling"
)

plt.xlabel("Mean Predicted Confidence")
plt.ylabel("Fraction of Correct Predictions")

plt.title("Reliability Diagram - MobileNetV3-Large")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "reliability_diagram.png",
    dpi=150
)

plt.show()

print("Reliability diagram saved successfully!")
