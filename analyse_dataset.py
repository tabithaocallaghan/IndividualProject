
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

# Dataset location
DATASET_PATH = Path(r"C:\Users\Tabby\PycharmProjects\IndividualProject\cell_antonija\40x")

classes = ["type1", "type2", "type3", "type4"]
channels = ["blue", "green", "red", "rgb"]

extensions = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

print("DETAILED DATASET ANALYSIS")
print("=" * 50)

# Store image information
sample_images = {}

for cell_type in classes:

    print(f"\n{cell_type.upper()}")
    print("-" * 40)

    files_by_channel = {}

    for channel in channels:

        folder = DATASET_PATH / cell_type / channel

        files = sorted([
            f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ])

        files_by_channel[channel] = files

        # Inspect first image
        with Image.open(files[0]) as image:
            print(
                f"{channel}: {len(files)} images | "
                f"Dimensions: {image.size} | "
                f"Mode: {image.mode}"
            )

        # Save first image for visualisation
        sample_images[(cell_type, channel)] = files[0]

    # Check whether channel filenames match RGB filenames
    rgb_names = {
        f.stem for f in files_by_channel["rgb"]
    }

    print("\nFilename matching:")

    for channel in ["blue", "green", "red"]:

        channel_names = {
            f.stem.removesuffix(f"_{channel}")
            for f in files_by_channel[channel]
        }

        missing = rgb_names - channel_names
        extra = channel_names - rgb_names

        print(
            f"{channel}: "
            f"{len(rgb_names & channel_names)} matching | "
            f"{len(missing)} missing | "
            f"{len(extra)} extra"
        )

# Display example images
fig, axes = plt.subplots(4, 4, figsize=(12, 12))

for row, cell_type in enumerate(classes):

    for col, channel in enumerate(channels):

        image_path = sample_images[(cell_type, channel)]

        with Image.open(image_path) as image:
            image = image.copy()

        if channel == "rgb":
            axes[row, col].imshow(image.convert("RGB"))
        else:
            axes[row, col].imshow(
                image.convert("L"), cmap="gray"
            )

        axes[row, col].set_title(
            f"{cell_type} - {channel}"
        )
        axes[row, col].axis("off")

plt.tight_layout()
plt.show()

print("\nAnalysis complete.")
