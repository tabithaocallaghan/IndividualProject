import torch
import torchvision

print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU detected:", torch.cuda.get_device_name(0))

    x = torch.rand(3, 3, device="cuda")
    print("GPU tensor:")
    print(x)
else:
    print("GPU not available yet.")