# DeepEcho fetal ultrasound plane classification

The archive contains the trained ResNet18 checkpoint, fixed patient split, held-out test results,
backend comparison, exported model, Kaggle notebook, and two-page report.

## Results

ResNet18 achieved 94.5107% accuracy and 93.4579% macro-F1 on the 1,676-image test split.
Full fine-tuning achieved 0.947380 validation macro-F1 and feature extraction achieved 0.840262.
ONNX Runtime and TensorRT each agreed with PyTorch on all 32 sampled validation images.
The measured logit differences are in `results/backend_agreement.csv`.

## Reproduce from the project root

Extract the FETAL_PLANES_DB archive supplied with the assessment so the PNGs are in `Images/`.
The original dataset is also available on [Zenodo](https://doi.org/10.5281/zenodo.3904280).

```sh
conda env create -f environment.yml
conda activate deepecho
python src/evaluate.py
python src/inference.py path/to/an/image.png
python src/export.py
```

To reproduce training separately, run either command from the project root:

```sh
python src/train.py
python src/train.py --freeze-backbone --checkpoint outputs/retrained_feature_extraction.pt
```

The inference command takes the path of any PNG in the dataset. Training uses CUDA when
available. Evaluation uses the submitted checkpoint by default and writes to `reproduced/`.
For TensorRT, install the CUDA-compatible NVIDIA TensorRT package on the GPU machine and add
`--tensorrt` to the export command. The comparison used TensorRT 11.5.0.63 on a Tesla T4.
The notebook preserves the original Kaggle run and its outputs. Its export cells refer to a
Kaggle dataset mount. The commands above use the scripts included in this submission.
Training and evaluation use the supplied patient split. The shipped scripts share the notebook's
224 x 224 RGB preprocessing and ImageNet normalization. The environment uses Python 3.13,
matching Kaggle's Python minor version, with compatible dependency ranges.

## AI assistance

ChatGPT and Claude assisted with code, interpretation, and report drafting.
