# Kaggle notebook cells

Attach the prepared data and code uploads as Kaggle Datasets. The cells below
search recursively under `/kaggle/input`, so the data and code archives may have
extra nested folders such as `splits/splits` or `src/src`.

## 1. Discover files, copy code to working, and require a GPU

```python
from pathlib import Path
import shutil
import subprocess

DATASET_FOLDER = "mulberry-data"
CODE_DATASET_FOLDER = "mulberry-code"
INPUT_ROOT = Path("/kaggle/input")
PROJECT = Path("/kaggle/working/mulberry-leaf-disease-classification")

def discover_file(filename, dataset_folder):
    matches = sorted(
        path for path in INPUT_ROOT.rglob(filename)
        if path.is_file() and dataset_folder in path.parts
    )
    print(f"{filename} matches:")
    for path in matches:
        print(f"  {path}")
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} under /kaggle/input for dataset "
            f"{dataset_folder!r}. Check that the dataset is attached."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple {filename} files for {dataset_folder!r}; "
            "remove duplicate dataset versions or select the intended file."
        )
    return matches[0]

CACHE = discover_file("resized_224.npy", DATASET_FOLDER)
SPLITS = discover_file("split_manifest.csv", DATASET_FOLDER)
TRAINER_SOURCE = discover_file("run_experiments.py", CODE_DATASET_FOLDER)

RUNNER_SOURCE = discover_file("run_on_kaggle.py", CODE_DATASET_FOLDER)
CONFIG_SOURCE = discover_file("config.yaml", CODE_DATASET_FOLDER)
ZIPPER_SOURCE = discover_file("zip_outputs.py", CODE_DATASET_FOLDER)
REQUIREMENTS_SOURCE = discover_file("requirements.txt", CODE_DATASET_FOLDER)

PROJECT.mkdir(parents=True, exist_ok=True)
(PROJECT / "src" / "training").mkdir(parents=True, exist_ok=True)
shutil.copy2(RUNNER_SOURCE, PROJECT / "run_on_kaggle.py")
shutil.copy2(CONFIG_SOURCE, PROJECT / "config.yaml")
shutil.copy2(ZIPPER_SOURCE, PROJECT / "zip_outputs.py")
shutil.copy2(REQUIREMENTS_SOURCE, PROJECT / "requirements.txt")
shutil.copy2(
    TRAINER_SOURCE,
    PROJECT / "src" / "training" / "run_experiments.py",
)
print(f"Normalized code copied to {PROJECT}")

gpu_check = subprocess.run(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
    capture_output=True,
    text=True,
)
gpu_name = (
    next((line.strip() for line in gpu_check.stdout.splitlines() if line.strip()), None)
    if gpu_check.returncode == 0
    else None
)
if gpu_name is None:
    raise RuntimeError(
        "No NVIDIA GPU was detected. Enable a GPU-backed Kaggle session before training."
    )
print(f"GPU detected: {gpu_name}")
print(f"Data cache: {CACHE}")
print(f"Split manifest: {SPLITS}")
print(f"Trainer: {TRAINER_SOURCE}")
```

## 2. Install only missing runtime packages

Kaggle's installed TensorFlow is left unchanged. Only a genuinely missing
package used by the training code is installed.

```python
import importlib.util
import subprocess
import sys

packages = {
    "tensorflow": "tensorflow",
    "numpy": "numpy",
    "PIL": "Pillow",
    "yaml": "PyYAML",
}
missing = [
    package_name
    for import_name, package_name in packages.items()
    if importlib.util.find_spec(import_name) is None
]
if missing:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", *missing],
        check=True,
    )
else:
    print("All required packages are already installed.")
```

## 3. Dry-run the reduced plan (no training)

```python
%cd {PROJECT}
!python run_on_kaggle.py \
  --config {PROJECT / "config.yaml"} \
  --trainer {TRAINER_SOURCE} \
  --splits {SPLITS} \
  --cache-path {CACHE} \
  --output-dir /kaggle/working/outputs \
  --models mobilenet_v2 mobilenet_v3_small mobilenet_v3_large efficientnet_b0 resnet50 \
  --variants group_aware plain_stratified \
  --seeds 0 1 --folds 0 1 2 3 4 --dry-run
```

## 4. Run one bounded batch

Change the model, seed, or fold filters for subsequent batches. Keep the output
directory available between Kaggle sessions when possible.
Use `--gpus 0` or `--gpus 1` to pin separate processes to separate physical
GPUs; give parallel processes different output directories and timing logs.
`--gpus all` exposes every GPU, but does not enable multi-GPU distribution.

```python
%cd {PROJECT}
!python run_on_kaggle.py \
  --config {PROJECT / "config.yaml"} \
  --trainer {TRAINER_SOURCE} \
  --splits {SPLITS} \
  --cache-path {CACHE} \
  --output-dir /kaggle/working/outputs \
  --gpus 0 \
  --models mobilenet_v2 --variants group_aware \
  --seeds 0 --folds 0 1 2 3 4 --resume
```

## 5. Zip outputs

```python
%cd {PROJECT}
!python zip_outputs.py \
  --source /kaggle/working/outputs \
  --archive /kaggle/working/mulberry-outputs.zip
```
