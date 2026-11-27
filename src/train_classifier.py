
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

EPOCHS = 60
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

AUGMENTATION_ROUNDS = 3 #pass training images through dataloader 3 times

CLASS_NAMES = ["Type 1", "Type 2", "Type 3", "Type 4"]
NUM_CLASSES = len(CLASS_NAMES)

FEATURE_DIM = 768

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#saving the model
CHECKPOINT_PATH = Path(__file__).resolve().parent / "dinov2_vitb14_best_classifer.pth"

#3 load dinov2

print("\nLoading DINOv2...")

#loading model from repo
dinov2 = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

dinov2 = dinov2.to(device)#moving from cpu to gpu
dinov2.eval()#moving to eval mode

#freeze parameters
for parameter in dinov2.parameters():
    parameter.requires_grad = False

#4 extract features
def extract_features(loader, description):

    feature_batches= []
    label_batches = []

    with torch.inference_mode(): #using model to make predictions, not train it
        for images, labels in loader: #loops through data loader
            images = images.to(device)#moves image tensor to same as dinov2

            features = dinov2(images)#actual feature extraction

            #moves results to cpu to store them
            feature_batches.append(features.cpu())
            label_batches.append(labels.cpu())

    if not feature_batches:
        raise ValueError(f"{description} loader did not return any images.")

    all_features = torch.cat(feature_batches, dim=0)
    all_labels = torch.cat(label_batches, dim=0)

    #checks that dinov2 is returning the correct number of features
    if all_features.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} features, but got {all_features.shape[1]}.")

    print(
        f"{description}: extracted {len(all_features)} feature vectors."
    )
    return all_features, all_labels

#5 extracting training features with augmentations
print("\nExtracting augmented training features...")

training_feature_rounds = []
training_label_rounds = []

for round_index in range(AUGMENTATION_ROUNDS):
    print(
        f"Augmentation round "
        f"{round_index + 1}/{AUGMENTATION_ROUNDS}"
    )

    round_features, round_labels = extract_features(
        train_loader,
        f"Training round {round_index + 1}"
    )

    training_feature_rounds.append(round_features)
    training_label_rounds.append(round_labels)

train_features = torch.cat(training_feature_rounds, dim=0)
train_labels = torch.cat(training_label_rounds, dim=0)

print(f"Total augmented training examples: {len(train_features)}")

#6 extracting validation features
print("\nExtracting validation features...")

val_features, val_labels = extract_features(
    val_loader,
    "Validation"
)

#move cached features to gpu
train_features = train_features.to(device)
train_labels = train_labels.to(device)
val_features = val_features.to(device)
val_labels = val_labels.to(device)

#7 creating linear classifer
#creates linear layer that takes 768 input features and outputs 4 output values
classifer = nn.Linear(FEATURE_DIM, NUM_CLASSES).to(device)

#8 loss function and optimiser
criterion = nn.CrossEntropyLoss() #measures how incorrect model's predictions are compared to true labels

optimizer = optim.AdamW(
    classifer.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)#updating classifer weights, only updates linear classifer

#9 training the classifer, main training loop

#store results from every epoch
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

#start with inf high val loss so frist epoch will be better
best_val_loss = float('inf')

print("\nTraining classifer...")

for epoch in range(EPOCHS):
    classifer.train()#tells pytorch classifer is in training mode

    train_outputs = classifer(train_features)#classifier makes predictions for all training feature vectors
    train_loss = criterion(train_outputs, train_labels)#compare predictions with correct for loss

    #update weights
    optimizer.zero_grad()#clear grads from previous epoch
    train_loss.backward()#calculates gradients
    optimizer.step()#updates classifer weights based on gradients

    #training accuracy
    train_predictions = torch.argmax(train_outputs.detach(), dim=1)

    train_accuracy = (
        (train_predictions == train_labels)
        .float().mean().item()
    )

    classifer.eval() #switches to evaluation mode

    with torch.inference_mode():
        #predicts validation examples
        val_outputs = classifer(val_features)
        val_loss = criterion(val_outputs, val_labels)

        val_predictions = torch.argmax(val_outputs, dim=1)

        #same as earlier but not to update weights
        val_accuracy = (
            (val_predictions == val_labels)
            .float().mean().item()
        )

    #recording results
    train_losses.append(train_loss.item())
    val_losses.append(val_loss.item())

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)

    #saving the best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            {
                "classifer.state_dict": classifer.state_dict(),
                "class_names": CLASS_NAMES,
                "feature_dim": FEATURE_DIM,
                "backbone": "dinov2_vitb14",
                "best_val_loss": best_val_loss,
            },
            CHECKPOINT_PATH
        )

    #display the progress
    print(
        f"Epoch [{epoch + 1}/{EPOCHS}]"
        f"| Train Loss: {train_loss.item():.4f} "
        f"| Val Loss: {val_loss.item():.4f} "
        f"| Train Acc: {train_accuracy:.4f} "
        f"  | Val Acc: {val_accuracy:.4f}"
    )

#10 loading best classifer

print("\nTraining complete.")

#loading the checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

#takes saves weights and puts into classifer
classifer.load_state_dict(
    checkpoint["classifer.state_dict"]
)

classifer.eval() #set to eval mode

print(f"Best validation loss: {checkpoint['best_val_loss']:.4f}")
print(f"Best model saved to: {CHECKPOINT_PATH}")

#11 test evaluation

print("\nEvaluating test features...")

test_features, test_labels = extract_features(
    test_loader,
    "Test"
)

test_features = test_features.to(device)
test_labels = test_labels.to(device)

with torch.inference_mode():
    test_outputs = classifer(test_features) #same feature extration as before
    test_predictions = torch.argmax(
        test_outputs, dim=1
    )

    test_labels_np = test_labels.cpu().numpy()
    test_predictions_np = test_predictions.cpu().numpy()

    test_accuracy = accuracy_score(
        test_labels_np,
        test_predictions_np
    )

    print(
        f"Test Accuracy: {test_accuracy * 100:.4f} %"
    )

    print("\nClassification Report:\n")

    print(
        classification_report(
            test_labels_np,
            test_predictions_np,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0
        )
    )

#12 confusion matrix
cm = confusion_matrix(
    test_labels_np,
    test_predictions_np,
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

