
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from torchvision import transforms


# 1. Dataset configuration
DATASET_PATH = Path(
    r"C:\Users\Tabby\PycharmProjects\IndividualProject\cell_antonija\40x"
)

CLASS_FOLDERS = ["type1", "type2", "type3", "type4"]
IMAGE_SIZE = 224


# 2. Define the candidate resizing method
resize_transform = transforms.Resize(
    IMAGE_SIZE,
    interpolation=transforms.InterpolationMode.BICUBIC,
    antialias=True
)


# 3. Find an image with an aspect ratio far from square
def find_extreme_image(class_name):

    folder = DATASET_PATH / class_name / "rgb"

    image_paths = [
        path for path in folder.iterdir()
        if path.suffix.lower() in {
            ".tif", ".tiff", ".png", ".jpg", ".jpeg"
        }
    ]

    best_path = None
    largest_ratio_difference = 0

    for path in image_paths:

        with Image.open(path) as image:

            width, height = image.size

            ratio = max(width, height) / min(width, height)

            if ratio > largest_ratio_difference:
                largest_ratio_difference = ratio
                best_path = path

    return best_path


# 4. Compare the three versions
fig, axes = plt.subplots(
    len(CLASS_FOLDERS),
    3,
    figsize=(12, 16)
)

for row, class_name in enumerate(CLASS_FOLDERS):

    image_path = find_extreme_image(class_name)

    with Image.open(image_path) as image:
        original = image.convert("RGB")

    # Current preprocessing: square padding
    padded = ImageOps.pad(
        original,
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BICUBIC,
        color=(255, 255, 255)
    )

    # Candidate preprocessing: preserve aspect ratio, no padding
    resized = resize_transform(original)

    # Display original
    axes[row, 0].imshow(original)
    axes[row, 0].set_title(
        f"{class_name} - Original\n{original.size}"
    )

    # Display current method
    axes[row, 1].imshow(padded)
    axes[row, 1].set_title(
        f"Current padding\n{padded.size}"
    )

    # Display candidate method
    axes[row, 2].imshow(resized)
    axes[row, 2].set_title(
        f"Aspect-preserving resize\n{resized.size}"
    )

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.show()
