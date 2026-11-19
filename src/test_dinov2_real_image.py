
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms
import matplotlib.pyplot as plt



#configure
DATASET_PATH = Path(
    r"C:\Users\Tabby\PycharmProjects\IndividualProject\cell_antonija\40x"
)

IMAGE_SIZE = 224

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

#load an image
image_folder = DATASET_PATH / "type1" / "rgb"

image_files = sorted(image_folder.glob("*.tif"))

image_path = image_files[0]

print("Selected image:", image_path.name)

image = Image.open(image_path).convert("RGB")

print("Original image dimensions:", image.size)


#preprocess image
preprocessing = transforms.Compose([

    transforms.Lambda(
        lambda img: ImageOps.pad(
            img,
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BICUBIC,
            color=(0, 0, 0)
        )
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

image_tensor = preprocessing(image)

# Add batch dimension
image_tensor = image_tensor.unsqueeze(0)

image_tensor = image_tensor.to(device)

print("Processed image shape:", image_tensor.shape)


#load dinov2
print("\nLoading DINOv2...")

model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
)

model = model.to(device)
model.eval()


#extract image features
print("\nExtracting image features...")

with torch.inference_mode():

    features = model(image_tensor)

print("Feature extraction complete!")


#examine features
print("\nFEATURE INFORMATION")
print("=" * 40)

print("Feature shape:", features.shape)

print("Number of features:", features.shape[1])

print("Feature data type:", features.dtype)

print("Feature vector norm:", features.norm().item())

print("First 10 features:")
print(features[0, :10].cpu().numpy())

print(
    "All features finite:",
    torch.isfinite(features).all().item()
)


# display image
plt.figure(figsize=(6, 6))

plt.imshow(image)

plt.title("Cancer Cell Image - Type 1")

plt.axis("off")

plt.show()


print("\nREAL IMAGE TEST COMPLETE!")
