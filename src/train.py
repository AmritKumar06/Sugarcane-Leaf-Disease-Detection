
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

from model import build_model, DEVICE
from dataset_loader import train_loader, validation_loader


# ----------------------------------
# 1. Configuration
# ----------------------------------

EPOCHS = 10
LEARNING_RATE = 0.001

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_model.pth"


# ----------------------------------
# 2. Initialize model
# ----------------------------------

model = build_model()
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)


# ----------------------------------
# 3. Training function
# ----------------------------------

def train_one_epoch():

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ----------------------------------
# 4. Validation function
# ----------------------------------

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss = running_loss / total
    val_accuracy = 100 * correct / total

    return val_loss, val_accuracy


# ----------------------------------
# 5. Main training loop
# ----------------------------------

best_accuracy = 0.0

history = []

print("\nSTARTING MODEL TRAINING")
print("=" * 55)

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate()

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(
        f"Training   -> Loss: {train_loss:.4f}, "
        f"Accuracy: {train_accuracy:.2f}%"
    )

    print(
        f"Validation -> Loss: {val_loss:.4f}, "
        f"Accuracy: {val_accuracy:.2f}%"
    )

    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": [
                "Healthy",
                "Mosaic",
                "Redrot",
                "Rust",
                "Yellow"
            ],
            "best_val_accuracy": best_accuracy
        }, MODEL_PATH)

        print("Best model saved!")

# ----------------------------------
# 6. Save training history
# ----------------------------------

import pandas as pd

history_df = pd.DataFrame(history)

history_df.to_csv(
    PROJECT_DIR / "outputs" / "training_history.csv",
    index=False
)

print("\n" + "=" * 55)
print("TRAINING COMPLETED")
print(f"Best validation accuracy: {best_accuracy:.2f}%")
print(f"Model saved at: {MODEL_PATH}")
