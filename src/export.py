"""Export a DeepEcho checkpoint and compare logits on the same validation images."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image
from torch import nn
from pipeline import preprocess
from torchvision.models import resnet18


def compare(reference, candidate, backend):
    difference = np.abs(reference - candidate)
    return {
        "reference": "PyTorch CPU FP32",
        "backend": backend,
        "images": len(reference),
        "top1_agreement": float(np.mean(reference.argmax(1) == candidate.argmax(1))),
        "mean_abs_logit_diff": float(difference.mean()),
        "max_abs_logit_diff": float(difference.max()),
    }


def run_tensorrt(onnx_path, images, num_classes):
    import tensorrt as trt

    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT comparison requires an NVIDIA GPU.")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(errors)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed.")

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT engine could not be loaded.")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("TensorRT execution context could not be created.")

    # Use PyTorch GPU tensors as the input and output buffers.
    input_buffer = torch.empty_like(images[0], device="cuda")
    output_buffer = torch.empty((1, num_classes), device="cuda", dtype=torch.float32)
    if not context.set_tensor_address("image", input_buffer.data_ptr()):
        raise RuntimeError("Could not bind the TensorRT input.")
    if not context.set_tensor_address("logits", output_buffer.data_ptr()):
        raise RuntimeError("Could not bind the TensorRT output.")

    stream = torch.cuda.current_stream()
    outputs = []
    for image in images:
        input_buffer.copy_(image)
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed.")
        outputs.append(output_buffer.cpu().numpy())

    onnx_path.with_suffix(".engine").write_bytes(bytes(plan))
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best_model.pt"))
    parser.add_argument("--splits", type=Path, default=Path("results/dataset_splits.csv"))
    parser.add_argument("--images", type=Path, default=Path("Images"))
    parser.add_argument("--results", type=Path, default=Path("reproduced"))
    parser.add_argument("--tensorrt", action="store_true")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    num_classes = len(checkpoint["class_names"])
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Use the same preprocessing as training and inference.
    rows = pd.read_csv(args.splits)
    validation = rows[rows["Split"] == "validation"]
    sample = validation.sample(n=min(32, len(validation)), random_state=42)
    if sample.empty:
        raise ValueError("The split file contains no validation images.")
    images = []
    for name in sample["Image_name"]:
        with Image.open(args.images / f"{name}.png") as image:
            images.append(preprocess(image.convert("RGB")).unsqueeze(0))

    args.results.mkdir(parents=True, exist_ok=True)
    onnx_path = args.results / "fetal_planes.onnx"
    # Export a single-image graph for frame-by-frame inference.
    torch.onnx.export(
        model, images[0], str(onnx_path), opset_version=17, dynamo=False,
        input_names=["image"], output_names=["logits"],
    )
    onnx.checker.check_model(str(onnx_path))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    with torch.inference_mode():
        reference = np.concatenate([model(image).numpy() for image in images])
    ort_outputs = np.concatenate([
        session.run(["logits"], {"image": image.numpy()})[0] for image in images
    ])

    comparisons = [compare(reference, ort_outputs, "ONNX Runtime CPU FP32")]
    table_path = args.results / "backend_agreement.csv"
    pd.DataFrame(comparisons).to_csv(table_path, index=False)
    print(pd.DataFrame(comparisons).to_string(index=False), flush=True)

    if args.tensorrt:
        trt_outputs = run_tensorrt(onnx_path, images, num_classes)
        comparisons.append(compare(reference, trt_outputs, "TensorRT GPU"))
        pd.DataFrame(comparisons).to_csv(table_path, index=False)
        print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
