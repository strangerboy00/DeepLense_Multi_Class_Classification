# DeepLense Common Test I

## Multi-class classification of gravitational lens images

This project uses PyTorch to classify simulated gravitational lens images into three classes — **no substructure** (`no`), **subhalo** (`sphere`) and **vortex** (`vort`). Four notebooks build on one another, starting with a convolutional neural network (CNN) and ending with a model that also examines the difference between each image and a smooth lens fit.

**V4 correctly classified 7,449 of 7,500 test images**, reaching **99.32% accuracy** and **0.99968 macro ROC-AUC**. Its main limitation is sensitivity to image alignment. Shifting validation images one pixel to the right reduced accuracy from 99.50% to 50.37%.

[Project structure](#project-folder-structure) · [Setup and training](#train-all-four-notebooks-from-scratch) · [Requirements](requirements.txt)

[Training metrics CSV](results/training_metrics.csv) · [Training log](results/training.log) · [One-pixel shift results](results/reload_and_shift.json)

## Training by version

Each version shows training loss and validation ROC-AUC first, followed by results on 7,500 test images. The [export script](helpers/plot_training.py) copies both figures directly from each [executed notebook](notebooks/).

**How to read the test plots.** On the left, each ROC curve shows how well the model separates one class from the other two across decision thresholds. Curves closer to the top-left corner indicate better separation. On the right, each row shows the actual class and each column shows the predicted class. The diagonal counts correct predictions.

**How to read the classification reports.** Precision tells you how often a predicted label was correct. Recall tells you how many of the actual examples of that class the model found. The F1-score is the harmonic mean of precision and recall. Support counts the test images in each class.

Each class has 2,500 images, so the macro and weighted averages are identical. The tables show the macro average, which gives each class equal weight.

### [V1 · Baseline CNN](notebooks/V1_Baseline.ipynb)

V1 starts with random weights and trains for 31 epochs across four stages. It runs 10 baseline epochs, 13 with random rotations, 3 with dropout and 5 of fine-tuning. During fine-tuning, validation averages four rotations per image.

![V1 training loss and validation ROC-AUC across four stages, ending at epoch 31](results/V1_training.png)

**Test accuracy 63.95%** · Macro ROC-AUC 0.83395 · [V1 training history](results/V1.json)

![V1 test ROC curves and confusion matrix showing 704 correct subhalo predictions out of 2,500](results/V1_roc_confusion.png)

Subhalos were the hardest class for V1 to distinguish (AUC 0.7686). It identified only **704 of 2,500 subhalos** correctly. It labeled 898 as having no substructure and 898 as vortices.

#### V1 classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No substructure | 0.6214 | 0.9244 | 0.7432 | 2,500 |
| Subhalo | 0.7326 | 0.2816 | 0.4068 | 2,500 |
| Vortex | 0.6316 | 0.7124 | 0.6695 | 2,500 |
| **Macro average** | 0.6618 | 0.6395 | 0.6065 | 7,500 |

When V1 predicted a subhalo, it was correct **73.26%** of the time. It found only **28.16%** of all subhalos, which explains the low subhalo F1-score.

### [V2 · Fine-tuning](notebooks/V2_Fine_Tuning.ipynb)

V2 loads the V1 checkpoint and adds random reflections. Five epochs of fine-tuning and one final epoch at half the learning rate produced the selected checkpoint at epoch 6.

![V2 training loss and validation ROC-AUC over six epochs, with epoch 6 selected](results/V2_training.png)

**Test accuracy 66.89%** · Macro ROC-AUC 0.84410 · [V2 training history](results/V2.json)

![V2 test ROC curves and confusion matrix showing 2,311 correct predictions for images with no substructure](results/V2_roc_confusion.png)

V2 separated images with no substructure best (AUC 0.9173), correctly identifying **2,311 of 2,500**. Its most frequent mistake was labeling 743 subhalos as having no substructure.

#### V2 classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No substructure | 0.6521 | 0.9244 | 0.7647 | 2,500 |
| Subhalo | 0.6355 | 0.5216 | 0.5729 | 2,500 |
| Vortex | 0.7363 | 0.5608 | 0.6367 | 2,500 |
| **Macro average** | 0.6746 | 0.6689 | 0.6581 | 7,500 |

V2 found **92.44%** of images with no substructure, but only **65.21%** of its predictions for that class were correct. It often assigned this label to images that contained substructure.

### [V3 · Feature correction](notebooks/V3_Feature_Correction.ipynb)

V3 freezes the V2 CNN and trains a small network to adjust its predictions using 233 features. Validation ROC-AUC peaked at epoch 84. Training stopped at epoch 99 after 15 epochs without improvement.

![V3 training loss and validation ROC-AUC over 99 epochs, with epoch 84 selected](results/V3_training.png)

**Test accuracy 74.31%** · Macro ROC-AUC 0.89458 · [V3 training history](results/V3.json)

![V3 test ROC curves and confusion matrix showing 551 subhalos labeled as vortices and 546 vortices labeled as subhalos](results/V3_roc_confusion.png)

V3 separated images with no substructure well (AUC 0.9579). Most errors came from confusing **subhalos and vortices**. It labeled 551 subhalos as vortices and 546 vortices as subhalos.

#### V3 classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No substructure | 0.7963 | 0.8976 | 0.8439 | 2,500 |
| Subhalo | 0.6787 | 0.6244 | 0.6504 | 2,500 |
| Vortex | 0.7422 | 0.7072 | 0.7243 | 2,500 |
| **Macro average** | 0.7391 | 0.7431 | 0.7395 | 7,500 |

V3 achieved its highest F1-score on images with no substructure (**0.8439**). Subhalos had the lowest F1-score (**0.6504**), with both precision and recall below 0.70.

### [V4 · Residual CNN](notebooks/V4_Residual_CNN.ipynb)

V4 loads the V3 checkpoint and trains a CNN on residual images. It completed 22 epochs. Among checkpoints with validation ROC-AUC above 0.90, epoch 18 achieved the highest validation accuracy at 99.50%.

![V4 training loss and validation ROC-AUC over 22 epochs, with epoch 18 selected by validation accuracy](results/V4_training.png)

**Test accuracy 99.32%** · Macro ROC-AUC 0.99968 · [V4 training history](results/V4.json)

![V4 test ROC curves near the top-left corner and confusion matrix showing 7,449 correct predictions](results/V4_roc_confusion.png)

All three ROC curves approach the top-left corner, with AUCs from 0.9994 to 0.9999. V4 made **51 errors**, including 38 cases where it confused subhalos and vortices.

#### V4 classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No substructure | 0.9952 | 0.9996 | 0.9974 | 2,500 |
| Subhalo | 0.9936 | 0.9860 | 0.9898 | 2,500 |
| Vortex | 0.9908 | 0.9940 | 0.9924 | 2,500 |
| **Macro average** | 0.9932 | 0.9932 | 0.9932 | 7,500 |

V4 achieved an F1-score above **0.98** for every class. Subhalos had the lowest recall at **98.60%**, meaning V4 missed 35 of the 2,500 subhalos.

### How V4 improved from 74.31% to 99.32%

V3 summarizes each image with 233 features. V4 adds a CNN that can also see **where the observed ring differs from a smooth lens fit**. Subtracting the fitted brightness makes subtle differences easier to see against the bright ring.

The [Matplotlib script](helpers/plot_examples.py) plots both V4 figures below using the original Common Test I simulation files, the V4 notebook’s numerical lens fit and saved predictions. Each example includes its source filename under `val/`.

The first figure shows one test image per class that V3 misclassified and V4 got right. Each row follows the same image from left to right. The first two columns share a brightness scale. In the residuals, red means brighter than the fit and blue means fainter.

![Three test images with V3 and V4 predictions, smooth lens fits, scaled residuals and smoothed residuals. The subhalo and vortex examples show distinct red and blue patches.](results/v4_lens_examples.png)

**What to look for in the last column**

- **No substructure** — The smooth fit captures most of the ring. The remaining differences are faint and scattered.
- **Subhalo** — Adjacent red and blue patches stand out near the top of the ring, with a second pair toward the lower left.
- **Vortex** — Two bright red bands flank a narrow blue streak on the right side of the ring.

These patterns are examples from individual images. [V4](notebooks/V4_Residual_CNN.ipynb) scales the residual by the expected noise and feeds the CNN three channels — the pooled residual, the smoothed residual and the fitted brightness. It learns how much weight to give the V3 correction head when combining their predictions.

Across all 7,500 test images, V4 corrected **1,888** V3 errors and missed **12** images that V3 had classified correctly. That gives **1,876 additional correct predictions**, a gain of **25.01 percentage points**. The examples illustrate what the new CNN can use. Measuring how much of the gain comes from subtraction alone would require a controlled comparison with the same CNN trained on the original images.

### Where V4 made mistakes

V4 misclassified **51 of 7,500 test images**. Most errors involved the two substructure classes. V4 labeled [23 subhalos as vortices and 15 vortices as subhalos](results/confusion_counts.json).

Each example pairs the original crop with the smoothed residual. The percentage is V4’s average probability for its predicted class across eight rotations and reflections. Red and blue have the same meaning and scale as in the smoothed residuals above.

![Four V4 mistakes, each with the original lens and smoothed residual. A and B confuse a subhalo with no substructure. C and D confuse a subhalo with a vortex.](results/v4_misclassified.png)

| Example | Actual label | V4 prediction | What may explain the mistake |
|---|---|---|---|
| A · `no/1002.npy` | No substructure | Subhalo (61.7%) | Faint patches may resemble a weak subhalo. Four views favored each class, but the average probability favored subhalo. |
| B · `sphere/1267.npy` | Subhalo | No substructure (99.8%) | The smooth fit leaves little visible structure in the residual. All eight views favored no substructure, even though the image contains a subhalo. |
| C · `sphere/1020.npy` | Subhalo | Vortex (69.3%) | The residual shows a red patch above a blue band. The residual CNN favored vortex strongly enough to outweigh the correction head’s preference for subhalo. |
| D · `vort/1614.npy` | Vortex | Subhalo (52.2%) | The red and blue patches resemble the subhalo example above. The views split evenly, and the final probabilities were nearly tied at 52.2% for subhalo and 47.8% for vortex. |

We checked the predictions and individual views using the saved V4 weights. The visual explanations are hypotheses. The images alone cannot establish which pixels drove each decision.

## Dataset and evaluation

[Download the Common Test I dataset from Google Drive](https://drive.google.com/file/d/1ZEyNMEO43u3qhJAwJeBZxFBEYc_pVYZQ/view)

The dataset contains 37,500 grayscale NumPy images. Each file has shape `(1, 150, 150)` with pixel values in `[0, 1]`. The project ZIP excludes the dataset.

| Split | Source | Images per class | Total |
|---|---|---:|---:|
| Training | 90% of `train/` | 9,000 | 27,000 |
| Validation | 10% of `train/` | 1,000 | 3,000 |
| Test | Original `val/` folder | 2,500 | 7,500 |

V1 creates a stratified split with seed 42. All later stages reuse the saved indices. The [pixel audit](results/input_audit.json) found no exact duplicate images across splits at float32 precision. The final evaluation averages predictions across four rotations and their reflections. ROC-AUC is the unweighted mean of the three one-vs-rest class scores.

## Project folder structure

```text
DeepLense_Full_Run/
├── .gitignore
├── .gitattributes
├── README.md
├── requirements.txt
├── dataset/                   # Download separately, ignored by Git
├── notebooks/
│   ├── V1_Baseline.ipynb
│   ├── V2_Fine_Tuning.ipynb
│   ├── V3_Feature_Correction.ipynb
│   └── V4_Residual_CNN.ipynb
├── helpers/
│   ├── deeplense_common.py     # Models, data loaders, evaluation and checkpoints
│   ├── audit_data.py           # Input checks and optional pixel cache
│   ├── run_training.py         # Full training and prediction export
│   ├── verify_weights.py       # Checkpoints and alignment test
│   ├── plot_training.py        # Notebook plot export
│   └── plot_examples.py        # Lens fits and misclassified examples
├── weights/
│   ├── current.txt            # Name of the active run
│   └── <run_name>/
│       ├── split.json          # Relative filenames and split indices
│       ├── V1.pth
│       ├── V2.pth
│       ├── V3.pth
│       └── V4.pth
└── results/                    # Recorded metrics, predictions, logs and figures
```

This repository includes the full training run. You can inspect the saved plots and metrics without downloading the dataset. To train again, start at V1. It creates a new folder under `weights/` and leaves the recorded checkpoints intact.

## Train all four notebooks from scratch

### 1. Create a Python environment

Open a terminal in the folder containing `requirements.txt`. The recorded run used Python 3.12.13, PyTorch 2.8.0 with CUDA 12.6 and an NVIDIA GeForce RTX 3050 Laptop GPU with 6 GB of memory.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

On Windows or Linux with a compatible NVIDIA driver, install the CUDA 12.6 build first to match the recorded run. Skip this command for the default PyTorch build.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

Install the pinned notebook dependencies and the JupyterLab interface. If you already have a notebook editor, you can omit `"jupyterlab>=4,<5"` and select the new environment as its kernel.

```bash
python -m pip install -r requirements.txt "jupyterlab>=4,<5"
python -m pip check
```

The notebooks use CUDA when available and otherwise run on the CPU. Full training on a CPU can take substantially longer.

### 3. Connect the dataset

[Download the Common Test I dataset](https://drive.google.com/file/d/1ZEyNMEO43u3qhJAwJeBZxFBEYc_pVYZQ/view) and extract it. Google Drive may show a large-file warning. Place the folder containing `train/` and `val/` at `dataset/` alongside `notebooks/`. Check the directory layout after extraction. Each class folder contains NumPy files.

```text
dataset/
├── train/
│   ├── no/       # 10,000 files
│   ├── sphere/   # 10,000 files
│   └── vort/     # 10,000 files
└── val/
    ├── no/       # 2,500 files
    ├── sphere/   # 2,500 files
    └── vort/     # 2,500 files
```

If the files are elsewhere, set `DEEPLENSE_DATASET` in the terminal **before launching JupyterLab**. Use the absolute path of the folder containing both splits. These examples assume the data folder is named `CommonTestI` and sits next to the project folder.

**Windows PowerShell**

```powershell
$env:DEEPLENSE_DATASET = (Resolve-Path "../CommonTestI").Path
```

**macOS or Linux**

```bash
export DEEPLENSE_DATASET="$PWD/../CommonTestI"
```

Start JupyterLab from the project root with `python -m jupyterlab`, or open the notebooks in your editor using the same environment. Leave `ROOT = dl.dataset_root()` and `QUICK_CHECK = False` in V1 for full training.

For a practice run, set `QUICK_CHECK = True` in V1. It checks the full folder counts, then uses 108 training, 12 validation and 30 test images. To switch to full training, set it back to `False` and start again at V1.

### 4. Run V1 → V2 → V3 → V4

Select the new Python environment. Open each notebook in order, restart its kernel and run all cells through the checkpoint export. Wait for each notebook to finish before starting the next one.

| Step | Notebook | Starting point | Output |
|---|---|---|---|
| 1 | [V1 · Baseline](notebooks/V1_Baseline.ipynb) | Random initialization, seed 42 | `split.json`, `V1.pth` and `weights/current.txt` |
| 2 | [V2 · Fine-tuning](notebooks/V2_Fine_Tuning.ipynb) | V1 CNN weights | `V2.pth` |
| 3 | [V3 · Feature correction](notebooks/V3_Feature_Correction.ipynb) | Frozen V2 CNN | `V3.pth` with correction head and features |
| 4 | [V4 · Residual CNN](notebooks/V4_Residual_CNN.ipynb) | V3 checkpoint and features | `V4.pth` |

V1 starts a new run even when older checkpoints exist. V2–V4 follow `weights/current.txt` and reuse the same split. Keep all four checkpoints and their original `split.json` together. To move the dataset, change `DEEPLENSE_DATASET` and restart Jupyter. If you retrain a stage, rerun every stage after it.

### 5. Check the run

Open the run folder named in `weights/current.txt`. It should contain `split.json` and all four `.pth` files. For a full run, check for **27,000 training, 3,000 validation and 7,500 test images** in the notebook output. Each notebook displays its own scores and plots. Scores can vary with hardware and numerical precision even with the same seed.

## Use the saved checkpoints

The bundled checkpoints load on the CPU first. The notebooks then move the models to the available device. The loader verifies the split and the IDs of earlier stages. The split contains relative file names, class labels and indices. Editing `split.json` invalidates that check.

To check the published run without training or downloading images, run this command from the project root after installing the dependencies.

```bash
python helpers/verify_weights.py --checkpoints-only
```

With the original dataset connected and the recorded run active, `python helpers/verify_weights.py` checks 96 test predictions per model and repeats the one-pixel validation shift. It refreshes `results/reload_and_shift.json`. To reselect the published run after training, set the single line in `weights/current.txt` to `full_20261231_132119_302041`.

Git ignores the local dataset, environments, caches and new run folders. The notebooks and `weights/current.txt` are tracked. Review changes to those files before committing a new run.

## Review the recorded results

The full project includes [executed notebooks](notebooks/) with plots and scores. Running cells interactively updates the notebook outputs and checkpoints. The files in [results](results/) describe the recorded run and do not update automatically.

To export the saved figures without retraining, use an untouched copy of the full project. Run `python helpers/plot_training.py` for the training and test plots. For the two V4 examples, run `python helpers/plot_examples.py --root "path/to/dataset"` with the original dataset folder containing `val/`.

## Overfitting and robustness

- **Overfitting.** V3 showed the largest training–validation accuracy gap at 7.10 percentage points. V4 scored 99.72% on training and 99.50% on validation, a gap of 0.22 points. These comparisons use the same selected weights with dropout disabled.
- **Image alignment.** In the [one-pixel shift experiment](results/reload_and_shift.json), V4 lost 49.13 percentage points on the same 3,000 validation images. The small training–validation gap therefore gives limited information about performance on misaligned images.

The test set has been evaluated during earlier development. These scores describe performance on the Common Test I benchmark. Assessing generalization to other simulations or real observations would require independent data.
