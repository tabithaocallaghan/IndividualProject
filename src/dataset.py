
import os
import random
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image, ImageOps

from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# ==========================================
# 1. DATASET CONFIGURATION
# ==========================================

DATASET_PATH = Path(
    r"C:\Users\Tabby\PycharmProjects\IndividualProject\cell_antonija\40x"
)

CLASS_FOLDERS = [
    "type1",
    "type2",
    "type3",
    "type4"
]

IMAGE_SIZE = 224
BATCH_SIZE = 16
RANDOM_STATE = 42


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

# Common preprocessing for all images
base_transform = transforms.Compose([

    transforms.Lambda(
        lambda image: ImageOps.pad(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BICUBIC,
            color=(255, 255, 255)
        )
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Training-only augmentation
train_transform = transforms.Compose([

    transforms.Lambda(
        lambda image: ImageOps.pad(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BICUBIC,
            color=(255, 255, 255)
        )
    ),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomVerticalFlip(p=0.5),

    transforms.RandomChoice([
        transforms.Lambda(lambda image: image),
        transforms.RandomRotation((90, 90)),
        transforms.RandomRotation((180, 180)),
        transforms.RandomRotation((270, 270))
    ]),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Validation and testing use no augmentation
eval_transform = base_transform


# ==========================================
# 3. CUSTOM PYTORCH DATASET
# ==========================================

class CancerCellDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = Path(root_dir)
        self.transform = transform

        self.image_paths = []
        self.labels = []

        self.class_to_idx = {
            class_name: index
            for index, class_name in enumerate(CLASS_FOLDERS)
        }

        # Find RGB images for each class
        for class_name in CLASS_FOLDERS:

            rgb_folder = self.root_dir / class_name / "rgb"

            if not rgb_folder.exists():
                raise FileNotFoundError(
                    f"Folder not found: {rgb_folder}"
                )

            image_files = sorted([
                file for file in rgb_folder.iterdir()
                if file.suffix.lower() in {
                    ".tif", ".tiff", ".png",
                    ".jpg", ".jpeg"
                }
            ])

            label = self.class_to_idx[class_name]

            for image_path in image_files:

                self.image_paths.append(image_path)
                self.labels.append(label)

        print(
            f"Dataset loaded: {len(self.image_paths)} images"
        )

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        label = self.labels[index]

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Apply preprocessing
        if self.transform is not None:
            image = self.transform(image)

        return image, label



# ==========================================
# 4. CREATE DATASETS AND SPLIT INDICES
# ==========================================

# Dataset with augmentation for training
train_full_dataset = CancerCellDataset(
    root_dir=DATASET_PATH,
    transform=train_transform
)

# Dataset without augmentation for validation/testing
eval_full_dataset = CancerCellDataset(
    root_dir=DATASET_PATH,
    transform=eval_transform
)

labels = train_full_dataset.labels

print("\nCLASS DISTRIBUTION")

for class_name, class_index in train_full_dataset.class_to_idx.items():

    count = labels.count(class_index)

    print(f"{class_name}: {count}")


# Split dataset indices
indices = list(range(len(train_full_dataset)))

train_indices, remaining_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=labels
)

remaining_labels = [
    labels[index] for index in remaining_indices
]

val_indices, test_indices = train_test_split(
    remaining_indices,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=remaining_labels
)


# Create subsets using the appropriate dataset
train_dataset = Subset(train_full_dataset, train_indices)

val_dataset = Subset(eval_full_dataset, val_indices)

test_dataset = Subset(eval_full_dataset, test_indices)


# ==========================================
# 6. CREATE DATALOADERS
# ==========================================

generator = torch.Generator()
generator.manual_seed(RANDOM_STATE)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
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



# ==========================================
# 7. DATASET DIAGNOSTICS
# ==========================================

def show_dataset_information():

    print("\nDATASET SPLIT")

    print(f"Training images:   {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Testing images:    {len(test_dataset)}")

    images, labels_batch = next(iter(train_loader))

    print("\nBATCH TEST")

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels_batch.shape)

    print("Image data type:", images.dtype)
    print("Label data type:", labels_batch.dtype)

    print("\nFirst 10 labels:", labels_batch[:10].tolist())

    print("\nDATASET PIPELINE COMPLETE")


def display_preprocessed_images():

    images, labels_batch = next(iter(train_loader))

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    class_names = ["Type 1", "Type 2", "Type 3", "Type 4"]

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))

    for i, ax in enumerate(axes.flat):

        image = images[i].permute(1, 2, 0).numpy()

        image = image * std + mean

        image = np.clip(image, 0, 1)

        label = labels_batch[i].item()

        ax.imshow(image)
        ax.set_title(class_names[label])
        ax.axis("off")

    plt.suptitle("Experiment 5: Augmented Training Images")

    plt.tight_layout()
    plt.show()


# Only run diagnostics when dataset.py is run directly
if __name__ == "__main__":

    show_dataset_information()

    display_preprocessed_images()
