"""Train either of the two notebook experiments."""
import argparse
from pathlib import Path

import torch

from pipeline import make_model, train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/retrained_model.pt"))
    args = parser.parse_args()
    model = make_model(freeze_backbone=args.freeze_backbone)
    parameters = model.fc.parameters() if args.freeze_backbone else model.parameters()
    learning_rate = 1e-3 if args.freeze_backbone else 1e-4
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    train_model(model, optimizer, args.checkpoint, freeze_backbone=args.freeze_backbone)


if __name__ == "__main__":
    main()
