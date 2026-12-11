
from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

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


# ----------------------------------
# 2. Load trained model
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

print("Model loaded successfully!")


# ----------------------------------
# 3. Evaluate test dataset
# ----------------------------------

actual_labels = []
predicted_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        actual_labels.extend(labels.numpy().tolist())
        predicted_labels.extend(predictions.cpu().numpy().tolist())


# ----------------------------------
# 4. Calculate performance metrics
# ----------------------------------

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=list(range(len(CLASSES))),
    target_names=CLASSES,
    output_dict=True,
    zero_division=0
)

print("\n========== TEST RESULTS ==========")

print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0
    )
)


# ----------------------------------
# 5. Save metrics report
# ----------------------------------

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    OUTPUT_DIR / "classification_report.csv"
)

metrics_df = pd.DataFrame([{
    "test_accuracy": accuracy,
    "test_accuracy_percent": accuracy * 100
}])

metrics_df.to_csv(
    OUTPUT_DIR / "test_metrics.csv",
    index=False
)


# ----------------------------------
# 6. Generate confusion matrix
# ----------------------------------

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=list(range(len(CLASSES)))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

fig, ax = plt.subplots(figsize=(9, 7))

display.plot(
    cmap="Blues",
    ax=ax,
    values_format="d"
)

plt.title("MobileNetV3-Large - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=150
)

plt.show()


# ----------------------------------
# 7. Save confusion matrix data
# ----------------------------------

cm_df = pd.DataFrame(
    cm,
    index=CLASSES,
    columns=CLASSES
)

cm_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)


# ----------------------------------
# 8. Final summary
# ----------------------------------

print("\n========== EVALUATION COMPLETED ==========")

print(f"Test images: {len(actual_labels)}")
print(f"Test accuracy: {accuracy * 100:.2f}%")

print("\nResults saved inside outputs folder.")
