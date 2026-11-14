
from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_PATH = Path(r"C:\Users\Tabby\PycharmProjects\IndividualProject\cell_antonija\40x")

classes = ["type1", "type2", "type3", "type4"]
channels = ["blue", "green", "red", "rgb"]

extensions = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

print("IMAGE DIMENSION ANALYSIS")
print("=" * 55)

for cell_type in classes:

    print(f"\n{cell_type.upper()}")
    print("-" * 40)

    for channel in channels:

        folder = DATASET_PATH / cell_type / channel

        dimensions = Counter()
        modes = Counter()

        files = [
            f for f in folder.iterdir()
            if f.is_file()
            and f.suffix.lower() in extensions
        ]

        for file in files:

            with Image.open(file) as image:
                dimensions[image.size] += 1
                modes[image.mode] += 1

        print(f"\n{channel.upper()}")

        print(f"Total images: {len(files)}")
        print(f"Image modes: {dict(modes)}")
        print(f"Unique dimensions: {len(dimensions)}")

        for size, count in dimensions.most_common(10):
            print(f"  {size}: {count} images")

print("\nAnalysis complete.")
