# 🌿 Beyond Accuracy: A Reliability Benchmark for Mulberry Leaf Disease Classification
 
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



<p align="center">
  <strong>A reproducible, class-wise evaluation of deep learning models for mulberry leaf disease classification.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-Machine%20Learning-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Models-5-success" alt="Five models">
  <img src="https://img.shields.io/badge/Experiments-60-purple" alt="60 experiments">
  <img src="https://img.shields.io/badge/Focus-Model%20Reliability-brightgreen" alt="Model reliability">
</p>

---

## 📌 Project Overview

Can we trust a deep learning model simply because it reports high classification accuracy?

This project investigates that question through a systematic benchmark of deep learning models for **mulberry leaf disease classification**.

The project initially focuses on MobileNetV2 transfer learning for classifying mulberry leaves into three categories:

- Disease Free (Healthy)
- Leaf Rust
- Leaf Spot

It further extends this work into a broader reliability benchmark by comparing five ImageNet-pretrained CNN architectures under a common training and evaluation protocol.

While a model may achieve high overall accuracy, it may still perform poorly on minority classes, produce unreliable confidence scores, or incorrectly classify a diseased leaf as healthy.

To investigate these issues, this project goes beyond conventional accuracy-based evaluation. It examines classification performance, class-wise behaviour, confidence calibration, selective prediction, conformal prediction, and model quantization.

**The central objective is not simply to identify the most accurate model, but to understand how reliably each model makes predictions and what trade-offs exist between accuracy, model size, and prediction reliability.**

## 🎯 Research Objectives

The project addresses the following research questions:

1. **Model comparison:** How do lightweight and standard CNN architectures compare in overall and class-wise classification performance?
2. **Duplicate leakage:** Do exact and perceptual duplicate images influence evaluation results?
3. **Confidence reliability:** Are model confidence scores well calibrated, and can confidence-based abstention help identify risky predictions?
4. **Minority-class coverage:** Does conformal prediction provide adequate prediction-set coverage for the underrepresented Leaf Spot class?
5. **Deployment efficiency:** How do FP32, FP16, and INT8 TensorFlow Lite formats affect model size, inference latency, and prediction behaviour?

## 📊 Dataset

The project uses the **Mulberry Leaf Dataset**, publicly hosted on Kaggle by `nahiduzzaman13`.

🔗 **Dataset:** [Mulberry Leaf Dataset – Kaggle](https://www.kaggle.com/datasets/nahiduzzaman13/mulberry-leaf-dataset)

The dataset contains 1,091 field images collected in Bangladesh.

| Class | Number of images | Approximate distribution |
|---|---:|---:|
| Healthy / Disease Free | 440 | 40.3% |
| Leaf Rust | 489 | 44.8% |
| Leaf Spot | 162 | 14.8% |
| **Total** | **1,091** | **100%** |

### Dataset characteristics

- Images were collected from mulberry-growing locations in Bangladesh.
- The dataset description reports that images were captured using a high-resolution DSLR camera.
- Image annotations were performed by a sericulture expert, following consultation with researchers associated with the Bangladesh Sericulture Development Board.
- The original images have a resolution of approximately 4,000 × 6,000 pixels.
- Images were resized to 224 × 224 pixels for model training and evaluation.
- The dataset does not provide individual leaf or plant identifiers.

### Dataset licence and attribution

The Kaggle dataset listing identifies the dataset licence as **CC0 1.0 Universal (Public Domain Dedication)**.

The dataset is not duplicated in this repository. Please download the original images from the Kaggle source before running the experiments.

The dataset is associated with the following original publication:

> Nahiduzzaman et al. (2023). *Explainable Deep Learning Model for Automatic Mulberry Leaf Disease Classification.* Frontiers in Plant Science, 14, 1175515.

[https://doi.org/10.3389/fpls.2023.1175515](https://doi.org/10.3389/fpls.2023.1175515)

Please refer to the original dataset source and publication when using the images.

## 🧠 Deep Learning Architectures

Five ImageNet-pretrained convolutional neural network architectures were evaluated using a common training configuration.

| Architecture | Parameters (M) | FP32 model size (MB) |
|---|---:|---:|
| MobileNetV2 | 2.26 | 9.0 |
| MobileNetV3-Small | 0.94 | 3.8 |
| MobileNetV3-Large | 3.00 | 12.0 |
| EfficientNet-B0 | 4.05 | 16.2 |
| ResNet50 | 23.59 | 94.4 |

Each architecture uses a classification head consisting of:

- Global average pooling
- Dropout
- Three-class softmax classification layer

The purpose of evaluating different architectures under a shared training recipe is to understand their relative performance without introducing model-specific hyperparameter tuning.

## ⚙️ Experimental Methodology

### 1. Image preprocessing

- Original images are resized to 224 × 224 pixels.
- Processed images are cached for repeated experimentation.
- The same three-class classification task is used across all architectures.

### 2. Duplicate detection and leakage audit

To reduce the possibility of duplicate images appearing across training, validation, and test partitions, the dataset was audited using:

- File hashing for exact duplicate detection.
- Perceptual hashing for near-duplicate detection.
- ImageNet embedding similarity analysis as an exploratory check.

The audit identified:

- 17 exact duplicate pairs.
- 3 additional perceptual near-duplicate pairs.
- 20 duplicate clusters containing 40 images in total.

Duplicate-cluster identifiers were used as grouping information during group-aware splitting.

**Limitation:** The dataset does not contain leaf-level or plant-level identifiers. Therefore, different photographs of the same physical leaf cannot be reliably identified.

### 3. Data splitting

The primary evaluation uses stratified, group-aware five-fold cross-validation repeated with two random seeds.

| Setting | Configuration |
|---|---|
| Cross-validation | 5-fold |
| Random seeds | 0 and 1 |
| Runs per architecture | 10 |
| Architectures | 5 |
| Group-aware runs | 50 |
| Additional plain-stratified runs | 10 |
| **Total model runs** | **60** |

Within each training portion, approximately 15% of the images are used for validation.

The validation partition is used for checkpoint selection and the reliability procedures described below.

For MobileNetV2, additional plain-stratified experiments were conducted without duplicate-cluster grouping to investigate the effect of duplicate-aware splitting.

### 4. Training configuration

All five architectures use the same training configuration.

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Training strategy | Two-stage transfer learning |
| Stage 1 learning rate | 0.001 |
| Stage 2 learning rate | 0.00001 |
| Batch size | 32 |
| Dropout | 0.2 |
| Fine-tuning | Last 30 backbone layers |
| Batch normalization | Frozen during fine-tuning |
| Maximum epochs | 10 per stage |
| Early stopping | Patience of 4 epochs |
| Early-stopping monitor | Validation loss |
| Loss function | Categorical cross-entropy from logits |
| Label smoothing | Not applied in the selected training path |
| Data augmentation | Horizontal flip, vertical flip, rotation and zoom |

Mixed-precision float16 training was used when running on a compatible GPU.

## 📈 Evaluation Metrics and Reliability Analysis

The evaluation goes beyond overall accuracy to examine different aspects of model reliability.

### Classification performance

The following metrics are reported:

- Accuracy
- Macro-F1 score
- Class-wise precision
- Class-wise recall
- Class-wise F1 score
- Confusion matrices

### Confidence calibration

Model confidence is evaluated using:

- Expected Calibration Error (ECE)
- Negative Log-Likelihood (NLL)
- Brier Score
- Reliability diagrams
- Temperature scaling

Temperature scaling is fitted using validation data and then applied to test predictions.

### Selective prediction

Selective prediction investigates whether a model can avoid making predictions when its confidence is insufficient.

The analysis includes:

- Risk–coverage curves
- Area Under the Risk–Coverage Curve (AURC)
- Coverage-targeted thresholds
- Symmetric confidence-based abstention
- An asymmetric healthy-only abstention rule

The asymmetric rule focuses on a particularly important error: **classifying a diseased leaf as healthy**.

### Conformal prediction

Conformal prediction is used to study whether prediction sets can provide more reliable coverage, particularly for the minority Leaf Spot class.

The evaluated methods include:

- Least Ambiguous Classifier (LAC)
- Adaptive Prediction Sets (APS)
- Class-conditional (Mondrian) conformal prediction

Both overall and class-wise coverage are examined, together with average prediction-set size.

### Model quantization

One MobileNetV2 model was exported to TensorFlow Lite in three formats:

- FP32
- FP16
- INT8

The comparison considers:

- Model file size
- Median single-image CPU inference latency
- Accuracy
- Macro-F1
- ECE
- Prediction agreement with the FP32 model

## 🏆 Key Experimental Results

The following results are from the current benchmark experiments.

### 1. Overall model performance

| Model | Accuracy (%) | Macro-F1 (%) | Leaf Spot recall (%) |
|---|---:|---:|---:|
| MobileNetV2 | 97.11 ± 1.06 | 95.76 ± 1.57 | 89.9 ± 4.5 |
| MobileNetV3-Small | 95.92 ± 1.22 | 94.21 ± 1.72 | 84.6 ± 5.4 |
| MobileNetV3-Large | 97.39 ± 0.65 | 95.95 ± 1.04 | 87.1 ± 5.3 |
| EfficientNet-B0 | 97.57 ± 1.20 | 96.33 ± 1.80 | 89.9 ± 6.4 |
| ResNet50 | **98.30 ± 0.38** | **97.53 ± 0.54** | **94.8 ± 2.5** |

Values represent per-run mean ± standard deviation over 10 runs.

**Key observations:**

- ResNet50 achieved the highest mean accuracy and macro-F1.
- MobileNetV3-Large achieved 97.39% accuracy with a substantially smaller model than ResNet50.
- MobileNetV3-Small had the lowest model size but also the lowest mean accuracy among the five architectures.
- Leaf Spot remained the weakest class across the evaluated models.

### 2. Confidence-based error analysis

A particularly important error is a diseased leaf being predicted as healthy.

An asymmetric rule that abstains only on low-confidence healthy predictions was evaluated.

At a healthy-class confidence threshold of 0.90:

- The rule caught 27 of the 30 pooled diseased-called-healthy errors across the five architectures.
- This corresponds to approximately 83–100% of such errors per model.
- The proportion of correct predictions withheld ranged from 0.1% to 5.0%.

This demonstrates how class-specific abstention can help identify potentially risky predictions without rejecting every low-confidence prediction across all classes.

These results describe the evaluated test data and should not be treated as a validated deployment threshold.

### 3. Conformal prediction

At a nominal coverage level of 90%, standard LAC conformal prediction under-covered the minority Leaf Spot class.

Class-conditional LAC improved Leaf Spot coverage to approximately 96.9–99.1%, with mean prediction-set sizes of approximately 1.05–1.21 labels.

This highlights why overall coverage alone may not adequately represent reliability across imbalanced classes.

### 4. TensorFlow Lite quantization

The MobileNetV2 quantization experiment produced the following results:

| Format | Model size (MB) | Median latency (ms) | Accuracy (%) |
|---|---:|---:|---:|
| FP32 | 8.88 | 11.5 | 94.98 |
| FP16 | 4.47 | 11.9 | 94.98 |
| INT8 | 2.71 | 7.6 | 94.98 |

INT8 quantization:

- Reduced model size from 8.88 MB to 2.71 MB.
- Achieved approximately 3.3× model-size reduction.
- Reduced median CPU latency by approximately 34%.
- Maintained the same reported accuracy on the evaluated split.
- Produced 98.2% prediction agreement with the FP32 model.

These measurements are from a single MobileNetV2 model and test split, not a complete mobile-device deployment evaluation.

## 🔍 Main Findings

The experiments suggest several important observations:

1. High overall accuracy does not necessarily guarantee equally strong performance across all disease classes.
2. Leaf Spot remains a challenging minority class, even when overall accuracy is above 95%.
3. ResNet50 achieves the strongest classification performance in this benchmark, while MobileNetV3-Large offers a smaller-model alternative with competitive accuracy.
4. Raw softmax confidence was already reasonably calibrated in these experiments, and temperature scaling did not provide a consistent improvement.
5. Healthy-only abstention can target diseased-called-healthy errors more efficiently than a symmetric confidence threshold in the evaluated data.
6. Class-conditional conformal prediction improves minority-class coverage compared with standard LAC.
7. INT8 quantization provides a useful reduction in model size and CPU latency in the evaluated MobileNetV2 experiment.

## ⚠️ Limitations

The results should be interpreted in light of the following limitations:

- **Single-source dataset:** All images originate from one collection effort in Bangladesh. Independent external field validation has not been performed.
- **No leaf identifiers:** The dataset does not contain leaf or plant IDs, so photographs of the same leaf cannot be conclusively grouped.
- **Minority-class sample size:** Leaf Spot contains only 162 images, which limits the precision of class-wise estimates.
- **Shared hyperparameters:** All architectures use one common training recipe rather than individually optimized settings.
- **Validation-data reuse:** The validation split used for early stopping is also used for temperature scaling, abstention thresholds, and conformal calibration. This weakens the assumptions behind conformal coverage guarantees.
- **Repeated evaluation:** Pooled predictions average probabilities across two seeds and therefore behave like a two-model average. Per-run mean ± SD is the single-model performance summary.
- **Threshold selection:** Fixed-threshold analyses describe behaviour on the evaluated data; they do not establish a deployment-ready threshold.
- **Limited quantization evaluation:** TensorFlow Lite quantization was tested on one MobileNetV2 split using a laptop CPU, not on smartphone hardware.
- **No out-of-distribution evaluation:** Non-mulberry leaves and non-leaf images were not tested.
- **No quantitative explanation validation:** Explanation maps were not quantitatively validated.

The project therefore presents a protocol-aware reliability benchmark, not a claim of field-ready automated diagnosis.

## 🚀 Reproducibility and Repository Contents

This repository is intended to make the experimental workflow and reported results easier to inspect and reproduce.

It contains project configuration, experimental code, split information, prediction outputs, and model artifacts.

Important resources include:

| Resource | Purpose |
|---|---|
| `config.yaml` | Experiment and training configuration |
| Source code | Training, evaluation, and analysis workflows |
| Split indices | Reproducible data partition information |
| Prediction outputs | Per-image model predictions |
| `outputs/` | Generated experiment artifacts |
| `outputs/tflite/` | TensorFlow Lite model variants |

The exact contents may evolve as the project is updated.

### Getting started

**1. Clone the repository**

```bash
git clone https://github.com/VrushaliParmar/mulberry-leaf-disease-classification.git
cd mulberry-leaf-disease-classification
```

**2. Download the dataset**

Obtain the original images from:

[Mulberry Leaf Dataset – Kaggle](https://www.kaggle.com/datasets/nahiduzzaman13/mulberry-leaf-dataset)

Place the downloaded images in the dataset location expected by the project configuration.

**3. Set up the Python environment**

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the dependencies listed in the project's dependency file, if provided:

```bash
pip install -r requirements.txt
```

**4. Review the experiment configuration**

Before running experiments, review:

```text
config.yaml
```

Check the dataset paths, output locations, model settings, and experiment configuration.

**5. Run the appropriate training and evaluation workflow**

Use the training and evaluation scripts or notebooks included in the repository. Refer to their configuration and usage instructions before launching the full experiment suite.

> **Note:** The full benchmark involves 60 model runs. Running all experiments may require substantial compute time and a compatible GPU environment.

## 📁 Project Structure

The repository is organized around the following project components:

```text
mulberry-leaf-disease-classification/
│
├── config.yaml
│
├── src/
│   └── Training and evaluation source code
│
├── outputs/
│   ├── Experiment results
│   └── tflite/
│       └── TensorFlow Lite model variants
│
├── outputs_kaggle/
│   └── Experiment and prediction artifacts
│
├── README.md
└── ...
```

This is a conceptual overview of the main project areas; consult the repository for the complete and current directory structure.

## 📚 References

1. Nahiduzzaman, M., et al. (2023). Explainable Deep Learning Model for Automatic Mulberry Leaf Disease Classification. *Frontiers in Plant Science*, 14, 1175515. [https://doi.org/10.3389/fpls.2023.1175515](https://doi.org/10.3389/fpls.2023.1175515)

2. Salam, A., et al. (2024). Mulberry Leaf Disease Detection Using CNN-Based Smart Android Application. *IEEE Access*, 12, 83575–83588. [https://doi.org/10.1109/ACCESS.2024.3407153](https://doi.org/10.1109/ACCESS.2024.3407153)

3. Wen, C., et al. (2024). Recognition of Mulberry Leaf Diseases Based on Multi-Scale Residual Network Fusion SENet. *PLOS ONE*, 19(2), e0298700. [https://doi.org/10.1371/journal.pone.0298700](https://doi.org/10.1371/journal.pone.0298700)

4. Hasan, M. A., et al. (2025). Mulberry Leaf Disease Detection by CNN-ViT with XAI Integration. *PLOS ONE*, 20(6), e0325188. [https://doi.org/10.1371/journal.pone.0325188](https://doi.org/10.1371/journal.pone.0325188)

5. Xiang, K., Shi, D., and Zhu, X. (2026). Quantifying the Reliability Gap in Cross-Domain Plant Disease Classification: Benchmarking the Limited Efficacy of Standard Mitigation Techniques Under Controlled-to-Field Shift. *Frontiers in Plant Science*. [https://doi.org/10.3389/fpls.2026.1826962](https://doi.org/10.3389/fpls.2026.1826962)

## 👩‍💻 Project

**Repository:** [Mulberry Leaf Disease Classification](https://github.com/VrushaliParmar/mulberry-leaf-disease-classification)

**Research focus:** Deep learning, transfer learning, class-wise evaluation, model calibration, selective prediction, conformal prediction, and efficient inference.

---

<p align="center">
  <strong>Beyond accuracy. Towards more reliable predictions. 🌱</strong>
</p>
