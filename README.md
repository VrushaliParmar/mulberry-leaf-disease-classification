# 🌿 Mulberry Leaf Disease Classification Using MobileNetV2

<p align="center">
  <img src="Mulberry.png" alt="Mulberry Leaf Disease Classification" width="100%">
</p>

<p align="center">
  <b>Deep Learning | Computer Vision | Transfer Learning | Agricultural AI</b>
</p>

<p align="center">
  A deep learning system for classifying mulberry leaves into Disease Free, Leaf Rust, and Leaf Spot using MobileNetV2 transfer learning.
</p>

---

## 📌 Overview

This project focuses on automated **mulberry leaf disease classification** using deep learning and computer vision.

The system takes an image of a mulberry leaf as input and classifies it into one of three categories:

- 🌿 **Disease Free**
- 🟠 **Leaf Rust**
- 🟣 **Leaf Spot**

The machine learning component was developed using **TensorFlow/Keras** and **MobileNetV2** with ImageNet-pretrained weights.

The project includes:

- Dataset analysis
- Image preprocessing
- Stratified train/validation/test splitting
- Data augmentation
- Class imbalance handling
- Transfer learning
- Model training
- Model evaluation
- Confusion matrix analysis
- Error analysis
- Single-image inference

## How metrics are aggregated

- **Per-run mean +/- SD:** metrics are first computed separately for each seed/fold run, then summarized across runs.
- **Pooled across seeds:** probabilities are averaged across seeds for each unique test image, and metrics are computed once from those pooled image-level probabilities.
- **Per-image majority vote:** when seed predictions are reported by vote instead of pooled probabilities, each unique image receives the class selected by the most seeds.
- Bootstrap confidence intervals resample unique images, not repeated seed predictions. Wilson intervals are retained only for single-split proportions.

## Running on Kaggle/Colab

The reduced experiment plan is 50 group-aware runs (five models × five folds ×
two seeds) plus 10 plain-stratified MobileNetV2 runs. ConvNeXt-Tiny is marked
optional/GPU-only and skipped; loss ablations, OOD, robustness, and Grad-CAM
are outside this run plan. Use a GPU-backed Kaggle/Colab session for all runs
except the explicitly requested local MobileNetV2 plain-stratified batch.

### Prepare and attach the private dataset

On the machine containing the images and generated split/audit files:

```powershell
python prepare_kaggle_dataset.py --out .\kaggle_dataset_upload
```

By default this packages a resized `.npy` cache (about 164 MB for 1,091
224×224 RGB images) instead of copying the roughly 11.4 GB of original images,
plus portable labels, duplicate-cluster IDs, the requested-seed split
manifest/report, a metadata template, and SHA-256 checksums. Add
`--include-images` if you also want the originals; this enables cache
rebuilding if the cached array is absent. Review the generated
`dataset-metadata.json`, verify redistribution rights, and upload the folder
as a **PRIVATE Kaggle Dataset**. Do not select or publish a license unless the
image source permits it.

Make the repository code available in the notebook at
`/kaggle/working/mulberry-leaf-disease-classification`, attach the private
dataset, and substitute its input slug below. `run_on_kaggle.py` prints the GPU
name at startup, defaults outputs to `/kaggle/working/outputs`, and refuses
full training if it cannot detect an NVIDIA GPU. It accepts `--models`,
`--variants`, `--seeds`, `--folds`, and `--dry-run`; `--resume` skips completed
done-marked runs. If an attached `.npy` cache is absent, the runner rebuilds a
writable cache under the output directory when source images are attached; with
a cache-only package, keep `resized_224.npy` and `cache_paths.csv` together.

```bash
cd /kaggle/working/mulberry-leaf-disease-classification
python -m pip install -r requirements.txt
DATASET=/kaggle/input/<private-dataset-slug>
DATA_ROOT="$DATASET/images"
SPLITS="$DATASET/splits/split_manifest.csv"
CACHE="$DATASET/resized_224.npy"

python run_on_kaggle.py --data-root "$DATA_ROOT" --splits "$SPLITS" \
  --cache-path "$CACHE" --output-dir /kaggle/working/outputs \
  --models mobilenet_v2 mobilenet_v3_small mobilenet_v3_large efficientnet_b0 resnet50 \
  --variants group_aware plain_stratified --seeds 0 1 --folds 0 1 2 3 4 --dry-run
```

### Recommended batch order

Run and save a Kaggle output version after each session:

1. MobileNetV2 (`group_aware`; plain-stratified MobileNetV2 is run locally as requested)
2. MobileNetV3-Small
3. MobileNetV3-Large
4. EfficientNet-B0
5. ResNet50

Example GPU batch (repeat with the next model, seed, or fold filters):

```bash
python run_on_kaggle.py --data-root "$DATA_ROOT" --splits "$SPLITS" \
  --cache-path "$CACHE" --output-dir /kaggle/working/outputs \
  --models mobilenet_v2 --variants group_aware --seeds 0 --folds 0 1 2 3 4 --resume
python zip_outputs.py --source /kaggle/working/outputs \
  --archive /kaggle/working/mulberry-outputs.zip
```

Keep the output directory attached/persistent between sessions when possible.
Download or re-attach the ZIP when the session storage is temporary. The
notebook-ready cell sequence is in [kaggle_notebook.md](./kaggle_notebook.md).

---

## 🎯 Problem Statement

Mulberry leaves can be affected by different diseases that may impact plant health and agricultural productivity.

Manual identification of leaf diseases can be:

- Time-consuming
- Dependent on human expertise
- Difficult to perform consistently
- Challenging when symptoms have similar visual characteristics

This project explores the use of **computer vision and deep learning** to automatically classify mulberry leaf images into predefined disease categories.

---

## 🧠 Project Objective

The objective of the ML component is to develop an image classification model that can distinguish between:

| Class | Description |
|---|---|
| 🌿 Disease Free | Healthy mulberry leaf |
| 🟠 Leaf Rust | Mulberry leaf affected by leaf rust |
| 🟣 Leaf Spot | Mulberry leaf showing leaf spot symptoms |

The trained model is evaluated on a **held-out test set** that is not used during training.

---

# 📊 Dataset

The original dataset contains:

| Class | Number of Images |
|---|---:|
| Disease Free | 440 |
| Leaf Rust | 489 |
| Leaf spot | 162 |
| **Total** | **1,091** |

### Dataset characteristics

- Total images: **1,091**
- Image format: **JPEG**
- Number of classes: **3**
- Original image resolutions vary considerably.
- No corrupted images were found during dataset inspection.

Some of the original image resolutions included:

- 6000 × 4000
- 9280 × 6944
- and other varying resolutions

The model therefore performs image resizing before feeding images into the neural network.

> ⚠️ The original dataset is not included in this repository unless permission is available to redistribute it.

---

# 🔎 Dataset Analysis

Before training the model, the dataset was inspected to understand:

- Number of images
- Class distribution
- Image formats
- Image dimensions
- Corrupted images
- Class imbalance

One important issue discovered during the initial pipeline was an **invalid validation split**.

The initial automated directory split resulted in the validation set containing no **Disease Free** images.

This could produce a misleading validation accuracy because one of the three classes was not represented in validation.

### Initial issue

```text
Training:
Disease Free → 440
Leaf Rust    → 433

Validation:
Leaf Rust    → 56
Leaf spot    → 162

Disease Free → 0

# ✂️ Stratified Dataset Splitting

A custom **stratified splitting pipeline** was implemented to ensure that all three classes were represented in the training, validation, and test sets.

The final dataset split was:

| Dataset | Total | Disease Free | Leaf Rust | Leaf spot |
|---|---:|---:|---:|---:|
| Train | 763 | 308 | 342 | 113 |
| Validation | 163 | 66 | 73 | 24 |
| Test | 165 | 66 | 74 | 25 |
| **Total** | **1,091** | **440** | **489** | **162** |

### Split Ratio

```text
70% → Training
15% → Validation
15% → Testing

```markdown
# 🏗️ Model Architecture

The final model uses **MobileNetV2 with ImageNet-pretrained weights**.

### Architecture Flow

```text
Input Image
     │
     ▼
Resize to 224 × 224
     │
     ▼
Data Augmentation
     │
     ▼
MobileNetV2
(ImageNet Pretrained)
     │
     ▼
Global Average Pooling
     │
     ▼
Dropout (0.3)
     │
     ▼
Dense Layer
3 Output Classes
     │
     ▼
Softmax
     │
     ▼
Class Prediction
