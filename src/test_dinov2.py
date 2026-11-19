
import torch

#checking pytorch and available hardware
print("PYTORCH INFORMATION")
print("=" * 40)

print("PyTorch version:", torch.__version__)

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("GPU available:", torch.cuda.get_device_name(0))
else:
    device = torch.device("cpu")
    print("GPU available: No")
    print("Using CPU")

print("Selected device:", device)


#load dinov2
print("\nLOADING DINOV2")
print("=" * 40)

model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
)

model = model.to(device)
model.eval()

print("DINOv2 loaded successfully!")

#inspect model
print("\nMODEL INFORMATION")
print("=" * 40)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("Total parameters:", total_parameters)
print("Model architecture:", type(model).__name__)

#test with sample image
# Create a dummy image with the correct dimensions
sample_image = torch.randn(1, 3, 224, 224)

sample_image = sample_image.to(device)

with torch.no_grad():

    features = model(sample_image)

print("\nMODEL OUTPUT")
print("=" * 40)

print("Input shape:", sample_image.shape)
print("Output shape:", features.shape)

print("\nDINOv2 test complete!")
