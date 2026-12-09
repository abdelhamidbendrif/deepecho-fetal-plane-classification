"""Shared data loading, model setup, and training from the notebook."""
import json

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

with open("results/class_to_idx.json", encoding="utf-8") as file:
    class_to_idx = json.load(file)
classes = sorted(class_to_idx, key=class_to_idx.get)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def loader(split, shuffle=False):
    rows = pd.read_csv("results/dataset_splits.csv")
    dataset = FetalDataset(rows[rows["Split"] == split], preprocess)
    return DataLoader(dataset, batch_size=32, shuffle=shuffle)


preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class FetalDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(f"Images/{row['Image_name']}.png") as image:
            image = self.transform(image.convert("RGB"))
        label = class_to_idx[row["Plane"]]
        return image, label


EPOCHS = 3
loss_fn = nn.CrossEntropyLoss()


def make_model(freeze_backbone=False):
    torch.manual_seed(42)   # same start every time
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)   # pretrained on ImageNet

    # Feature extraction: freeze all pretrained layers
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # New last layer with one output per class (it is always trainable)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    return model.to(device)

def evaluate(model, loader):
    # Returns the true labels and the predictions
    model.eval()
    true_labels = []
    predictions = []

    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device))
            predictions += outputs.argmax(dim=1).cpu().tolist()
            true_labels += labels.tolist()

    return true_labels, predictions

def train_model(model, optimizer, save_path, freeze_backbone=False):
    train_loader = loader("train", shuffle=True)
    val_loader = loader("validation")
    best_f1 = -1
    val_f1_list = []

    for epoch in range(EPOCHS):
        # Train on all training batches
        model.train()
        if freeze_backbone:
            model.eval()       # keep the frozen part fixed (BatchNorm)
            model.fc.train()   # only the last layer learns

        total_loss = 0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()              # clear old gradients
            outputs = model(images)            # forward
            loss = loss_fn(outputs, labels)    # how wrong are we
            loss.backward()                    # compute gradients
            optimizer.step()                   # update weights

            total_loss += loss.item() * labels.size(0)

            correct += (outputs.argmax(dim=1) == labels).sum().item()

            total += labels.size(0)

        # Score on validation
        val_true, val_pred = evaluate(model, val_loader)
        val_f1 = f1_score(val_true, val_pred, average="macro")
        val_f1_list.append(val_f1)
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {total_loss / total:.4f} | "
            f"Train accuracy: {correct / total:.4f} | "
            f"Validation macro-F1: {val_f1:.4f}"
        )

        # Save the model only if it is the best so far
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"model_state_dict": model.state_dict(), "class_names": classes}, save_path)

    return val_f1_list
