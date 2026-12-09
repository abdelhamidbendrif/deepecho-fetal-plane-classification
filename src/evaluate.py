"""Evaluate a checkpoint on the held-out test split."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torchvision.models import resnet18

from pipeline import classes, device, evaluate, loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best_model.pt"))
    parser.add_argument("--results", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint["class_names"] != classes:
        raise ValueError("Checkpoint class order differs from the dataset class order.")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    true, predictions = evaluate(model.to(device), loader("test"))
    labels = list(range(len(classes)))
    report = classification_report(true, predictions, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    metrics = pd.DataFrame(report).T
    matrix = pd.DataFrame(confusion_matrix(true, predictions, labels=labels),
                          index=classes, columns=classes)
    args.results.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.results / "test_metrics.csv")
    matrix.to_csv(args.results / "test_confusion_matrix.csv")
    print(metrics.round(4).to_string())


if __name__ == "__main__":
    main()
