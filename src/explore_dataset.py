
import os
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

# -----------------------------------
# 1. Define project directories
# -----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Five disease classes
CLASSES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Store image information
class_counts = {}
unreadable_images = {}
sample_images = {}

# -----------------------------------
# 2. Read folders and count images
# -----------------------------------

print("\n========== DATASET ANALYSIS ==========\n")

for class_name in CLASSES:

    class_path = DATASET_DIR / class_name

    if not class_path.exists():
        print(f"WARNING: Folder not found: {class_name}")
        class_counts[class_name] = 0
        unreadable_images[class_name] = []
        sample_images[class_name] = []
        continue

    image_paths = [
        path for path in class_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    class_counts[class_name] = len(image_paths)
    unreadable_images[class_name] = []
    sample_images[class_name] = []

    # -----------------------------------
    # 3. Check image readability
    # -----------------------------------

    for image_path in image_paths:

        try:
            # Verify image file
            with Image.open(image_path) as img:
                img.verify()

            # Reopen image for display
            with Image.open(image_path) as img:
                img.load()
                rgb_image = img.convert("RGB")

            # Store up to 4 sample images
            if len(sample_images[class_name]) < 4:
                sample_images[class_name].append(
                    (rgb_image.copy(), image_path.name)
                )

        except Exception as error:
            unreadable_images[class_name].append(
                (str(image_path), str(error))
            )

# -----------------------------------
# 4. Display class counts
# -----------------------------------

print("IMAGE COUNT BY CLASS")
print("-" * 40)

for class_name, count in class_counts.items():
    print(f"{class_name:<15}: {count}")

total_images = sum(class_counts.values())
total_unreadable = sum(
    len(files) for files in unreadable_images.values()
)

print("-" * 40)
print(f"Total images     : {total_images}")
print(f"Unreadable images: {total_unreadable}")
print(f"Readable images  : {total_images - total_unreadable}")

# -----------------------------------
# 5. Report unreadable images
# -----------------------------------

print("\nUNREADABLE IMAGE REPORT")
print("-" * 40)

for class_name, files in unreadable_images.items():

    print(f"\n{class_name}: {len(files)} unreadable image(s)")

    for file_path, error in files:
        print(f"  File: {file_path}")
        print(f"  Error: {error}")

# Save unreadable image report
report_path = OUTPUT_DIR / "unreadable_images.txt"

with open(report_path, "w", encoding="utf-8") as file:
    for class_name, files in unreadable_images.items():
        file.write(f"\n{class_name}: {len(files)} unreadable images\n")

        for file_path, error in files:
            file.write(f"{file_path}\nError: {error}\n")

# -----------------------------------
# 6. Display sample images
# -----------------------------------

available_samples = [
    (class_name, image, filename)
    for class_name, images in sample_images.items()
    for image, filename in images
]

if available_samples:

    columns = 4
    rows = (len(available_samples) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows, columns, figsize=(14, 4 * rows)
    )

    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax in axes:
        ax.axis("off")

    for index, (class_name, image, filename) in enumerate(available_samples):

        axes[index].imshow(image)
        axes[index].set_title(
            f"{class_name}\n{filename}",
            fontsize=9
        )
        axes[index].axis("off")

    plt.tight_layout()

    sample_path = OUTPUT_DIR / "sample_images.png"
    plt.savefig(sample_path, dpi=150, bbox_inches="tight")
    plt.show()

    print(f"\nSample images saved to: {sample_path}")

else:
    print("\nNo readable images available for display.")

# -----------------------------------
# 7. Generate class distribution chart
# -----------------------------------

plt.figure(figsize=(9, 5))

bars = plt.bar(
    class_counts.keys(),
    class_counts.values()
)

plt.title("Sugarcane Leaf Disease Dataset Distribution")
plt.xlabel("Disease Classes")
plt.ylabel("Number of Images")
plt.xticks(rotation=15)
plt.grid(axis="y", linestyle="--", alpha=0.4)

# Display count above each bar
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        str(int(height)),
        ha="center",
        va="bottom"
    )

plt.tight_layout()

chart_path = OUTPUT_DIR / "class_distribution.png"
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.show()

print(f"\nClass distribution chart saved to: {chart_path}")

print("\n========== ANALYSIS COMPLETED ==========\n")
