
from pathlib import Path
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ----------------------------------
# 1. Project configuration
# ----------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"

CLASSES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]

CLASS_TO_INDEX = {
    class_name: index
    for index, class_name in enumerate(CLASSES)
}

IMAGE_SIZE = 224
BATCH_SIZE = 16


# ----------------------------------
# 2. Image transformations
# ----------------------------------

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=15),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


test_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ----------------------------------
# 3. Custom dataset class
# ----------------------------------

class SugarcaneDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        image_path = PROJECT_DIR / self.data.iloc[index]["image_path"]

        label_name = self.data.iloc[index]["label"]

        label = CLASS_TO_INDEX[label_name]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ----------------------------------
# 4. Load CSV datasets
# ----------------------------------

train_dataset = SugarcaneDataset(
    OUTPUT_DIR / "train.csv",
    transform=train_transform
)

validation_dataset = SugarcaneDataset(
    OUTPUT_DIR / "validation.csv",
    transform=test_transform
)

test_dataset = SugarcaneDataset(
    OUTPUT_DIR / "test.csv",
    transform=test_transform
)


# ----------------------------------
# 5. Create DataLoaders
# ----------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ----------------------------------
# 6. Verify DataLoader
# ----------------------------------

if __name__ == "__main__":

    images, labels = next(iter(train_loader))

    print("\nDATASET LOADER VERIFICATION")
    print("---------------------------")

    print("Training images :", len(train_dataset))
    print("Validation images:", len(validation_dataset))
    print("Testing images  :", len(test_dataset))

    print("\nBatch information")
    print("Image tensor shape:", images.shape)
    print("Label tensor shape:", labels.shape)

    print("\nClass mapping:")
    print(CLASS_TO_INDEX)

    print("\nFirst 10 labels:")
    print(labels[:10].tolist())

    print("\nDataLoader working successfully!")
