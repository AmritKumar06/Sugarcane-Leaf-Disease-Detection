
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CLASSES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Collect image paths and labels
data = []

for class_name in CLASSES:

    class_folder = DATASET_DIR / class_name

    if not class_folder.exists():
        raise FileNotFoundError(
            f"Missing folder: {class_folder}"
        )

    for image_path in class_folder.rglob("*"):

        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:

            data.append({
                "image_path": str(image_path.relative_to(PROJECT_DIR)),
                "label": class_name
            })

# Convert to DataFrame
df = pd.DataFrame(data)

if df.empty:
    raise ValueError("No images found in dataset!")

print("Total images:", len(df))

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

# Save split information
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Display results
print("\nDATASET SPLIT SUMMARY")
print("-----------------------------")

print("Training images  :", len(train_df))
print("Validation images:", len(val_df))
print("Testing images   :", len(test_df))

print("\nCLASS DISTRIBUTION")

for name, split_df in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name}:")
    print(split_df["label"].value_counts().sort_index())

print("\nDataset splitting completed!")
