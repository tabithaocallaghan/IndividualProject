
#1 imports
from pathlib import Path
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

#importing my loaders from dataset.py
from dataset import train_loader, val_loader, test_loader

#2 settings

RANDOM_STATE = 42

EPOCHS = 10

BACKBONE_LEARNING_RATE = 1E-5
CLASSIFIER_LEARNING_RATE = 1E-3

WEIGHT_DECAY = 0.01

CLASS_NAMES = ["Type 1", "Type 2", "Type 3", "Type 4"]
NUM_CLASSES = len(CLASS_NAMES)

FEATURE_DIM = 384

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nDevice: ", device)

#saving the model
CHECKPOINT_PATH = Path(__file__).resolve().parent / "dinov2_vits14_best_classifer.pth"

#3 load dinov2

print("\nLoading DINOv2...")

#loading model from repo
dinov2 = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vits14"
)

dinov2 = dinov2.to(device)#moving from cpu to gpu
dinov2.eval()#moving to eval mode

#freeze the backbone first
for parameter in dinov2.parameters():
    parameter.requires_grad = False

#unfreeze final two block for finetuning
for block in dinov2.blocks[-2:]:
    for parameter in block.parameters():
        parameter.requires_grad = True

#allow final normalisation layer to adapt
for parameter in dinov2.norm.parameters():
    parameter.requires_grad = True


#4 create classifer
classifer = nn.Linear(
    FEATURE_DIM,
    NUM_CLASSES,
).to(device)

#5 loss function
criterion = nn.CrossEntropyLoss()

#6 optimizer
optimizer = optim.AdamW([
    {
        'params': [
            parameter
            for parameter in dinov2.parameters()
            if parameter.requires_grad
        ],
        'lr': BACKBONE_LEARNING_RATE,
    },
    {
        'params': classifer.parameters(),
        'lr': CLASSIFIER_LEARNING_RATE
    },
],
    weight_decay=WEIGHT_DECAY,
)


#7 save name of trainable backbone layers
trainable_prefixes = [
    f"blocks.{index}."
    for index in range(
        len(dinov2.blocks) - 2,
        len(dinov2.blocks)
    )
]

trainable_prefixes.append("norm")

#8 training and validation
#store results from every epoch
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

#start with inf high val loss so frist epoch will be better
best_val_loss = float('inf')

print("\nTraining classifer...")

for epoch in range(EPOCHS):
    # Keep the frozen DINOv2 layers in evaluation mode
    dinov2.eval()

    # Put only the final two Transformer blocks in training mode
    for block in dinov2.blocks[-2:]:
        block.train()

    # Keep the final normalisation layer in evaluation mode
    dinov2.norm.eval()

    #train classifer
    classifer.train()

    total_train_loss = 0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        #clear gradients
        optimizer.zero_grad()

        #pass to dinov2
        features = dinov2(images)

        #pass dinov2 features through classifer
        outputs = classifer(features)

        #calculate how incorrect predictions are
        loss = criterion(outputs, labels)

        #calc gradients for trainable parameters
        loss.backward()

        #update dinov2 and classifer parameters
        optimizer.step()

        #record loss
        total_train_loss += loss.item()

        #calculate predictions
        predictions = torch.argmax(outputs, dim=1)

        correct_train += (
                predictions == labels
        ).sum().item()

        total_train += labels.size(0)

    #calculate average training results
    train_loss = total_train_loss / len(train_loader)

    train_accuracy = correct_train / total_train

    #validation
    dinov2.eval()
    classifer.eval()

    total_val_loss = 0
    correct_val = 0
    total_val = 0

    with torch.inference_mode():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            #extract features w/o updating model
            features = dinov2(images)

            outputs = classifer(features)

            loss = criterion(outputs, labels)

            total_val_loss += loss.item()

            predictions = torch.argmax(
                outputs, dim=1
            )

            correct_val +=(
                predictions == labels
            ).sum().item()

            total_val += labels.size(0)

    val_loss = total_val_loss / len(val_loader)

    val_accuracy = correct_val / total_val

    #store results

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)

    #saving the best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss

        backbone_state = {
            name: parameter.detach().cpu()
            for name, parameter in dinov2.state_dict().items()
            if any(
                name.startswith(prefix)
                for prefix in trainable_prefixes
            )
        }

        torch.save(
            {
                "backbone": backbone_state,
                "classifier": classifer.state_dict(),
                "class_names": CLASS_NAMES,
                "feature_dim": FEATURE_DIM,
                "backbone_name": "dinov2_vitb14",
                "best_val_loss": best_val_loss,
            },
            CHECKPOINT_PATH
        )

    #display the progress
    print(
        f"Epoch [{epoch + 1}/{EPOCHS}]"
        f"| Train Loss: {train_loss:.4f} "
        f"| Val Loss: {val_loss:.4f} "
        f"| Train Acc: {train_accuracy:.4f} "
        f"  | Val Acc: {val_accuracy:.4f}"
    )

#9 loading best classifer

print("\nTraining complete.")

#loading the checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

#takes saves weights and puts into classifer
dinov2.load_state_dict(
    checkpoint["backbone"],
    strict=False
)

classifer.load_state_dict(
    checkpoint["classifier"]
)

dinov2.eval()
classifer.eval() #set to eval mode

print(f"Best validation loss: {checkpoint['best_val_loss']:.4f}")
print(f"Best model saved to: {CHECKPOINT_PATH}")

#11 test evaluation

print("\nEvaluating test features...")

test_labels_all = []
test_predictions_all = []

with torch.inference_mode():
    for images, labels in test_loader:
        images = images.to(device)
        features = dinov2(images)
        outputs = classifer(features)

        predictions = torch.argmax(
            outputs,
            dim = 1
        )

        test_labels_all.extend(
            labels.numpy()
        )

        test_predictions_all.extend(
            predictions.cpu().numpy()
        )

#calculate test accuracy

test_accuracy = accuracy_score(
    test_labels_all,
    test_predictions_all
)

print(
    f"Test Accuracy: {test_accuracy * 100:.4f} %"
)

print("\nClassification Report:\n")

print(
    classification_report(
        test_labels_all,
        test_predictions_all,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )
)

#12 confusion matrix
cm = confusion_matrix(
    test_labels_all,
    test_predictions_all,
    labels=list(range(NUM_CLASSES))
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
plt.ylabel("True Class")
plt.title("Confusion Matrix")
plt.show()

plt.tight_layout()

