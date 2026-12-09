"""Predict one image using the submitted ONNX model."""
import argparse
from pathlib import Path

import onnxruntime as ort
from PIL import Image

from pipeline import classes, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("results/fetal_planes.onnx"))
    args = parser.parse_args()
    with Image.open(args.image) as image:
        tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    logits = session.run(["logits"], {"image": tensor.numpy()})[0]
    print(classes[int(logits.argmax(axis=1)[0])])


if __name__ == "__main__":
    main()
