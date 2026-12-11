
import matplotlib.pyplot as plt
from pathlib import Path

# Actual accuracy values from your training logs
epochs = list(range(1, 11))

train_accuracy = [
    66.27, 80.67, 83.79, 82.14, 85.15,
    86.11, 88.66, 88.72, 90.08, 90.87
]

validation_accuracy = [
    75.13, 81.48, 83.33, 83.07, 82.28,
    83.33, 85.71, 85.45, 86.24, 86.77
]

plt.figure(figsize=(9, 5))

plt.plot(
    epochs,
    train_accuracy,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    validation_accuracy,
    marker="s",
    label="Validation Accuracy"
)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.xticks(epochs)
plt.ylim(0, 100)

plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()

plt.tight_layout()

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

plt.savefig(
    output_dir / "training_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

print("Training graph saved to outputs/training_accuracy.png")

plt.show()
