
from pathlib import Path

# CHANGE THIS to the location of your main dataset folder
DATASET_PATH = Path(r"C:\Users\Tabby\PycharmProjects\IndividualProject\cell_antonija\40x")

# Expected dataset folders
classes = ["type1", "type2", "type3", "type4"]
channels = ["blue", "green", "red", "rgb"]

# Image formats to look for
image_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

print("CANCER CELL DATASET OVERVIEW")
print("=" * 45)

for cell_type in classes:

    print(f"\n{cell_type.upper()}")
    print("-" * 35)

    for channel in channels:

        folder = DATASET_PATH / cell_type / channel

        if not folder.exists():
            print(f"{channel}: FOLDER NOT FOUND")
            continue

        images = [
            file for file in folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in image_extensions
        ]

        print(f"{channel}: {len(images)} images")

        # Display a few example filenames
        for image in images[:3]:
            print(f"    {image.name}")

print("\nDataset inspection complete.")
