
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from model import build_model, DEVICE
from dataset_loader import validation_loader, test_loader


# ----------------------------------
# 1. Configuration
# ----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

NUM_PASSES = 10
NUM_BINS = 15
CLASSES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]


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
model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# ----------------------------------
# 3. Enable MC Dropout
# ----------------------------------

def enable_mc_dropout():

    model.eval()

    for module in model.modules():

        if isinstance(module, nn.Dropout):
            module.train()


# ----------------------------------
# 4. Collect predictions
# ----------------------------------

def collect_predictions(loader, use_mc=False):

    all_outputs = []
    all_labels = []
    all_variances = []

    for images, labels in loader:

        images = images.to(DEVICE)

        with torch.no_grad():

            if use_mc:

                enable_mc_dropout()

                pass_probabilities = []

                for _ in range(NUM_PASSES):

                    logits = model(images)

                    probabilities = torch.softmax(logits, dim=1)

                    pass_probabilities.append(probabilities)

                pass_probabilities = torch.stack(pass_probabilities)

                mean_probabilities = pass_probabilities.mean(dim=0)

                variance = pass_probabilities.var(
                    dim=0,
                    unbiased=False
                ).mean(dim=1)

                # Convert mean probabilities into log-probabilities.
                # These are used as logits for temperature scaling.
                outputs = torch.log(
                    mean_probabilities.clamp(min=1e-10)
                )

                all_variances.append(variance.cpu())

            else:

                model.eval()

                outputs = model(images)

        all_outputs.append(outputs.cpu())
        all_labels.append(labels.cpu())

    outputs = torch.cat(all_outputs)
    labels = torch.cat(all_labels)

    if use_mc:
        return outputs, labels, torch.cat(all_variances)

    return outputs, labels, None


print("\nCollecting validation predictions...")

val_logits, val_labels, val_variance = collect_predictions(
    validation_loader,
    use_mc=False
)

val_mc_logits, val_mc_labels, _ = collect_predictions(
    validation_loader,
    use_mc=True
)

print("Collecting test predictions...")

test_logits, test_labels, _ = collect_predictions(
    test_loader,
    use_mc=False
)

test_mc_logits, test_mc_labels, test_variance = collect_predictions(
    test_loader,
    use_mc=True
)


# ----------------------------------
# 5. Learn temperature on validation
# ----------------------------------

criterion = nn.CrossEntropyLoss()


def fit_temperature(logits, labels):

    temperature = nn.Parameter(torch.ones(1))

    optimizer = optim.LBFGS(
        [temperature],
        lr=0.01,
        max_iter=100
    )

    def closure():

        optimizer.zero_grad()

        scaled_logits = logits / temperature.clamp(min=0.05)

        loss = criterion(scaled_logits, labels)

        loss.backward()

        return loss

    optimizer.step(closure)

    return temperature.detach().clamp(min=0.05).item()


baseline_temperature = fit_temperature(
    val_logits,
    val_labels
)

mc_temperature = fit_temperature(
    val_mc_logits,
    val_mc_labels
)

print("\nLEARNED TEMPERATURES")
print("-----------------------------")
print(f"Baseline temperature: {baseline_temperature:.4f}")
print(f"MC Dropout temperature: {mc_temperature:.4f}")


# ----------------------------------
# 6. Calculate evaluation metrics
# ----------------------------------

def calculate_ece(probabilities, labels):

    confidence, predictions = probabilities.max(dim=1)

    correctness = predictions.eq(labels).float()

    boundaries = torch.linspace(0, 1, NUM_BINS + 1)

    ece = 0.0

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

        if mask.any():

            accuracy_bin = correctness[mask].mean()
            confidence_bin = confidence[mask].mean()

            ece += (
                mask.float().mean() *
                torch.abs(accuracy_bin - confidence_bin)
            ).item()

    return ece


def calculate_metrics(logits, labels, temperature=1.0):

    probabilities = torch.softmax(
        logits / temperature,
        dim=1
    )

    predictions = probabilities.argmax(dim=1)

    accuracy = predictions.eq(labels).float().mean().item()

    confidence = probabilities.max(dim=1).values.mean().item()

    nll = criterion(
        logits / temperature,
        labels
    ).item()

    targets = torch.nn.functional.one_hot(
        labels,
        num_classes=len(CLASSES)
    ).float()

    brier = (
        (probabilities - targets) ** 2
    ).sum(dim=1).mean().item()

    ece = calculate_ece(probabilities, labels)

    return {
        "Accuracy (%)": accuracy * 100,
        "Average Confidence (%)": confidence * 100,
        "ECE": ece,
        "NLL": nll,
        "Brier Score": brier
    }


# ----------------------------------
# 7. Compare experiments
# ----------------------------------

results = {

    "Baseline": calculate_metrics(
        test_logits,
        test_labels
    ),

    "Baseline + Temperature Scaling": calculate_metrics(
        test_logits,
        test_labels,
        baseline_temperature
    ),

    "MC Dropout": calculate_metrics(
        test_mc_logits,
        test_mc_labels
    ),

    "MC Dropout + Temperature Scaling": calculate_metrics(
        test_mc_logits,
        test_mc_labels,
        mc_temperature
    )
}

comparison_df = pd.DataFrame(results).T

print("\n========== EXPERIMENTAL COMPARISON ==========")

print(comparison_df.round(4))


# ----------------------------------
# 8. Save results
# ----------------------------------

comparison_path = OUTPUT_DIR / "experiment_comparison.csv"

comparison_df.to_csv(comparison_path)

print("\nAdditional MC Dropout information")

print(
    "Average predictive variance:",
    f"{test_variance.mean().item():.6f}"
)

print("\nComparison saved to:")
print(comparison_path)

print("\nEXPERIMENTAL COMPARISON COMPLETED!")
