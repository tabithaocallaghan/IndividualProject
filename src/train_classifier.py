
import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import TensorDataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from dataset import train_loader, val_loader, test_loader

#1. REPRODUCIBILITY AND CONFIGURATION

RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

EPOCHS = 500
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

# Number of augmented versions generated for each training image
AUGMENTATION_ROUNDS = 3

CLASS_NAMES = ["Type 1", "Type 2", "Type 3", "Type 4"]
NUM_CLASSES = len(CLASS_NAMES)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# 2. LOAD DINOV2

print("\nLoading DINOv2...")

dinov2 = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
)

dinov2 = dinov2.to(device)
dinov2.eval()

# Freeze DINOv2 parameters
for parameter in dinov2.parameters():
    parameter.requires_grad = False

print("DINOv2 loaded successfully.")


# 3. FEATURE EXTRACTION FUNCTION

def extract_features(loader, description):

    all_features = []
    all_labels = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)

            features = dinov2(images)

            all_features.append(features.cpu())
            all_labels.append(labels.cpu())

    features = torch.cat(all_features)
    labels = torch.cat(all_labels)

    print(
        f"{description}: extracted {len(features)} feature vectors."
    )

    return features, labels


# 4. EXTRACT AUGMENTED TRAINING FEATURES

print("\nExtracting augmented training features...")

train_feature_sets = []
train_label_sets = []

for round_number in range(AUGMENTATION_ROUNDS):

    print(
        f"\nAugmentation round "
        f"{round_number + 1}/{AUGMENTATION_ROUNDS}"
    )

    features, labels = extract_features(
        train_loader,
        f"Training round {round_number + 1}"
    )

    train_feature_sets.append(features)
    train_label_sets.append(labels)


# Combine all augmented training features
train_features = torch.cat(train_feature_sets)
train_labels = torch.cat(train_label_sets)

print("\nTotal training feature vectors:", len(train_features))



# 5. EXTRACT VALIDATION AND TEST FEATURES

print("\nExtracting validation features...")

val_features, val_labels = extract_features(
    val_loader,
    "Validation"
)

print("\nExtracting test features...")

test_features, test_labels = extract_features(
    test_loader,
    "Test"
)


# Move cached features and labels to the selected device
train_features = train_features.to(device)
train_labels = train_labels.to(device)

val_features = val_features.to(device)
val_labels = val_labels.to(device)

test_features = test_features.to(device)
test_labels = test_labels.to(device)


# 6. DEFINE LINEAR CLASSIFIER

classifier = nn.Linear(384, NUM_CLASSES).to(device)

print("\nLinear classifier created.")

# 7. CALCULATE CLASS WEIGHTS

class_counts = torch.bincount(
    train_labels,
    minlength=NUM_CLASSES
).float()

print("\nTraining class counts:")

for i, count in enumerate(class_counts):
    print(f"{CLASS_NAMES[i]}: {int(count)}")

class_weights = len(train_labels) / (
    NUM_CLASSES * class_counts
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

print("\nClass weights:")
print(class_weights)

# 8. DEFINE OPTIMISER

optimizer = optim.AdamW(
    classifier.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# 9. TRAIN CLASSIFIER

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

best_val_accuracy = 0.0

checkpoint_path = "experiment5_best_classifier_augmented.pth"

print("\nStarting classifier training...\n")

for epoch in range(EPOCHS):

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    classifier.train()

    outputs = classifier(train_features)

    train_loss = criterion(outputs, train_labels)

    optimizer.zero_grad()
    train_loss.backward()
    optimizer.step()

    train_predictions = torch.argmax(outputs, dim=1)

    train_accuracy = accuracy_score(
        train_labels.cpu().numpy(),
        train_predictions.detach().cpu().numpy()
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    classifier.eval()

    with torch.no_grad():

        val_outputs = classifier(val_features)

        val_loss = criterion(val_outputs, val_labels)

        val_predictions = torch.argmax(val_outputs, dim=1)

        val_accuracy = accuracy_score(
            val_labels.cpu().numpy(),
            val_predictions.cpu().numpy()
        )


    # --------------------------------------------------------
    # RECORD RESULTS
    # --------------------------------------------------------

    train_losses.append(train_loss.item())
    val_losses.append(val_loss.item())

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            classifier.state_dict(),
            checkpoint_path
        )


    # --------------------------------------------------------
    # DISPLAY PROGRESS
    # --------------------------------------------------------

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"| Train Loss: {train_loss.item():.4f} "
        f"| Train Acc: {train_accuracy:.4f} "
        f"| Val Loss: {val_loss.item():.4f} "
        f"| Val Acc: {val_accuracy:.4f}"
    )


# ============================================================
# 11. LOAD BEST CLASSIFIER
# ============================================================

print("\nTraining complete.")

classifier.load_state_dict(
    torch.load(checkpoint_path, map_location=device)
)

classifier.eval()

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)


# ============================================================
# 12. TEST EVALUATION
# ============================================================

with torch.no_grad():

    test_outputs = classifier(test_features)

    test_predictions = torch.argmax(test_outputs, dim=1)


test_accuracy = accuracy_score(
    test_labels.cpu().numpy(),
    test_predictions.cpu().numpy()
)

print("\n===================================")
print("EXPERIMENT 5 TEST RESULTS")
print("===================================")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


print("\nClassification Report:\n")

print(
    classification_report(
        test_labels.cpu().numpy(),
        test_predictions.cpu().numpy(),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    test_labels.cpu().numpy(),
    test_predictions.cpu().numpy()
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Experiment 5: Confusion Matrix")

plt.tight_layout()
plt.show()


# ============================================================
# 14. TRAINING AND VALIDATION LOSS
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Experiment 5: Training and Validation Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ============================================================
# 15. TRAINING AND VALIDATION ACCURACY
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(train_accuracies, label="Training Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Experiment 5: Training and Validation Accuracy")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
