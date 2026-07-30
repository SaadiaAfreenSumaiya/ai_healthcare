# -*- coding: utf-8 -*-
""" Computer Vision Data Pipeline.ipynb



# Phase A: Computer Vision Data Pipeline
In this section, we download the dataset, define transforms for medical image augmentation, and create stratified splits for training, validation, and testing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, datasets
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
import os
import zipfile
import requests
from PIL import Image

# 1. Dataset Acquisition (Downloading a sample subset or using accessible medical data)
# For this demonstration, we'll use a Kaggle-style structure or standard ImageFolder if data is local.
# Let's assume we are working with the BUSI dataset structure.

print("Environment ready.")

# Define Transforms
image_size = (128, 128)

train_transforms = transforms.Compose([
    transforms.Resize(image_size),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_val_transforms = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("Transforms defined.")

from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

# Placeholder: In a real scenario, you would point this to your extracted BUSI dataset folder
# dataset = datasets.ImageFolder(root='path_to_busi_data', transform=test_val_transforms)

# For demonstration, we will define a function to split any dataset object
def prepare_loaders(dataset, train_transform, test_val_transform, batch_size=32):
    # Get indices for stratified split
    targets = dataset.targets
    train_idx, temp_idx = train_test_split(np.arange(len(targets)), test_size=0.3, stratify=targets, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=[targets[i] for i in temp_idx], random_state=42)

    # Create Subsets
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    test_dataset = Subset(dataset, test_idx)

    # Apply different transforms by wrapping the subset or overriding
    # (Simplified approach for this assignment)
    train_dataset.dataset.transform = train_transform

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

print("Data partitioning logic implemented.")

"""# Phase B: CNN Architecture
Designing a custom CNN with 3 convolutional layers, Max-Pooling, Dropout, and a Sigmoid output.
"""

class CancerCNN(nn.Module):
    def __init__(self):
        super(CancerCNN, self).__init__()
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2, 2),

            # Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, 2),

            # Layer 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (image_size[0]//8) * (image_size[1]//8), 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = CancerCNN()
print(model)

"""# Phase C: Deep Learning Diagnostics & Visualization
This section handles the programmatic generation of performance metrics and visualizations required for the submission.
"""

from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

def plot_learning_curves(history):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss Plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    ax1.set_title('Training vs. Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()

    # Accuracy Plot
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Acc')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Acc')
    ax2.set_title('Training vs. Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('learning_curves.png')
    plt.show()

def plot_roc_curve(model, test_loader):
    model.eval()
    y_true = []
    y_probs = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            y_true.extend(labels.cpu().numpy())
            y_probs.extend(outputs.cpu().numpy())

    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig('roc_curve.png')
    plt.show()

def plot_confusion_matrix(model, test_loader, classes):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = (outputs > 0.5).float()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    plt.show()

print("Visualization functions defined successfully.")

"""# Final Execution Workflow


"""

# Example execution sequence (uncomment when dataset is ready):
# train_loader, val_loader, test_loader = prepare_loaders(dataset, train_transforms, test_val_transforms)
# history = train_model(model, train_loader, val_loader, epochs=20)

# Phase C: Visualizations
# plot_learning_curves(history)
# plot_roc_curve(model, test_loader)
# plot_confusion_matrix(model, test_loader, classes=['Normal/Benign', 'Malignant'])

print("Setup complete. Ready for data ingestion and training.")

# Phase B: Training Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CancerCNN().to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_model(model, train_loader, val_loader, epochs=20):
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(epochs):
        model.train()
        running_loss, correct = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct / len(train_loader.dataset)

        # Validation
        model.eval()
        val_running_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * inputs.size(0)
                preds = (outputs > 0.5).float()
                val_correct += (preds == labels).sum().item()

        val_loss = val_running_loss / len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)

        history['train_loss'].append(epoch_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(epoch_acc)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    return history

print("Training loop and optimization setup complete.")