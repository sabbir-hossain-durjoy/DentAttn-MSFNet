# DentAttn-MSFNet


## 1. Overview

DentAttn-MSFNet is a compact CNN for automated dental diagnosis from single-tooth intraoral radiographs. It uses a MobileNetV3-Small backbone and adds four lightweight modules on top of the last three feature stages:

| Module | Role |
|---|---|
| **FEM** (Frequency Enhancement Module) | Depthwise high-frequency residual branch with a channel gate, to sharpen fine structural detail |
| **Coordinate Attention** | Encodes direction-aware (H / W) positional information |
| **ECA** (Efficient Channel Attention) | Cheap channel re-weighting |
| **BiFPN-style weighted fusion** | Learnable-weight fusion of the three scales, followed by avg + max pooling and a linear classifier |

Training uses class-inverse-frequency weighted cross-entropy with label smoothing, AdamW with warm-up + cosine schedule, mixed precision, and best-model selection by **validation macro-F1**.

> Patient IDs are not available in the dataset. To reduce leakage between train and test, near-duplicate / same-patient images are grouped by embedding similarity (hierarchical clustering) and kept in the same fold using `StratifiedGroupKFold`.

---

## 2. Highlights

- Lightweight backbone (`mobilenetv3_small_100`) suitable for low-resource deployment
- Leakage-aware **5-fold stratified group cross-validation**
- Class-imbalance handling (inverse-frequency class weights, macro-F1 model selection)
- Full evaluation: per-class metrics (Accuracy, TPR, FNR, FPR, TNR, Precision, F1, Error rate), confusion matrices, one-vs-rest ROC-AUC, t-SNE
- Resumable-friendly outputs: best checkpoint per fold saved to disk
- Model export to `.pth` (state dict + config), full-model `.pth`, and TorchScript `.pt`

---

## 3. Datasets

### 3.1 Primary dataset: DentIRO

> **DentIRO: A High-Quality Multi-Class Single-Tooth Intraoral Radiograph Dataset for Automated Dental Diagnosis**

- DOI: <https://doi.org/10.6084/m9.figshare.32086377>
- 4 classes, ~5,300 single-tooth intraoral radiographs


### 3.2 External validation datasets

| Dataset | Link |
|---|---|
| Dental Diseases (Mohamed Mahmoud) | <https://www.kaggle.com/datasets/mohamedmahmoud153/dental-diseases> |
| Oral Diseases (Salman Sajid) | <https://www.kaggle.com/datasets/salmansajid05/oral-diseases> |


---

## 4. Repository Structure

```text
DentAttn-MSFNet/
├── DentAttn-MSFNet.ipynb     
├── requirements.txt          
└── README.md
```

The notebook is organised into sequential cells:

| Cell | Purpose |
|---|---|
| 1 | Imports, global config (`CFG`), seeding, output directory |
| 2 | Load dataset (class folders → grayscale, resize to 256×256, CLAHE) |
| 3 | Similarity grouping + `StratifiedGroupKFold` (5 outer folds, 8 inner splits for validation) |
| 4 | Dataset class + train / eval transforms |
| 5 | Model definition, training loop, 5-fold CV, metrics, curves |
| 6 | Export helpers (`export_model`, `load_proposed`, `load_full`, `load_torchscript`) |
| 7 | Export the best fold's model and verify the three formats match |
| 8 | Post-training plots: confusion matrices, ROC-AUC, t-SNE |

---

## 5. Environment and Requirements

| Item | Requirement |
|---|---|
| Python | **3.10 or newer** |
| GPU | Recommended: any CUDA GPU (e.g. Kaggle T4 / P100). CPU works but is slow. |
| RAM | ~4 GB free (all images are cached in memory as 256×256 grayscale, ≈350 MB for 5,300 images) |
| Disk | ~1 GB for dataset + outputs |

### Install

```bash
git clone https://github.com/<your-username>/DentAttn-MSFNet.git
cd DentAttn-MSFNet

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### `requirements.txt`

```text
torch>=2.0
torchvision>=0.15
timm>=0.9
numpy
pandas
opencv-python
scipy
scikit-learn
matplotlib
seaborn
tqdm
pillow
jupyter
```

> Install the PyTorch build that matches your CUDA version from <https://pytorch.org/get-started/locally/> if the default wheel does not detect your GPU.


---

## 6. Dataset Preparation

1. Download DentIRO from <https://doi.org/10.6084/m9.figshare.32086377> and extract it.
2. Make sure the images are arranged **one folder per class**:

```text
DentIRO/
├── <class_1>/
│   ├── img_0001.png
│   └── ...
├── <class_2>/
├── <class_3>/
└── <class_4>/
```

Supported extensions: `.png`, `.jpg`, `.jpeg`, `.bmp`. Class names are **auto-detected from the folder names** (sorted alphabetically), so no label file is needed.

3. Point the code to your dataset folder (Cell 2):

```python
DATA_ROOT = "/path/to/DentIRO"
```

On Kaggle, upload the dataset as a Kaggle Dataset (or add it via *Add Input*) and use its path, for example:

```python
DATA_ROOT = "/kaggle/input/<your-dataset-slug>"
```

---

## 7. How to Run

### Option A: Kaggle (recommended)

1. Create a new Kaggle notebook and upload `DentAttn-MSFNet.ipynb` (*File → Import Notebook*).
2. In the sidebar, **Add Input** → add the DentIRO dataset.
3. Set **Accelerator** to **GPU** (T4 ×1 or P100) and turn **Internet ON** (needed once to download the ImageNet-pretrained timm weights).
4. Edit `DATA_ROOT` in Cell 2 to the path shown for your input dataset.
5. Run all cells in order (*Run All*).

Outputs are written to `/kaggle/working/output`.

### Option B: Local machine / other cloud

```bash
jupyter notebook DentAttn-MSFNet.ipynb
```

1. Edit `DATA_ROOT` in Cell 2 to your local dataset path.
2. Run all cells in order. Outputs are written to `./output` automatically when `/kaggle/working` does not exist.

### Typical run time

5-fold CV with 40 epochs per fold takes a few hours on a single Kaggle GPU. If you only want a quick test, set `epochs=5` and `folds_to_run=[0]` in the config.

---

## 8. Configuration

All main hyper-parameters are in the `CFG` dictionary (Cell 1 and the head of Cell 5):

| Parameter | Default | Description |
|---|---|---|
| `backbone` | `mobilenetv3_small_100` | timm backbone |
| `use_coord_attn` / `use_eca` / `use_fem` / `use_bifpn` | `True` | Toggle each module (used for ablation) |
| `img_size` | 256 | Input resolution used for training |
| `batch_size` | 48 | Batch size |
| `epochs` | 40 | Max epochs per fold |
| `lr` | 3e-4 | Backbone LR (head LR = 3× this) |
| `weight_decay` | 1e-4 | AdamW weight decay |
| `label_smoothing` | 0.1 | Cross-entropy label smoothing |
| `dropout` | 0.3 | Dropout before classifier |
| `warmup_epochs` | 3 | Linear warm-up epochs |
| `n_folds` | 5 | Number of CV folds |
| `folds_to_run` | `[0,1,2,3,4]` | Which folds to run |
| `sim_threshold` | 0.05 | Distance threshold for similarity grouping |
| `seed` | 42 | Random seed |



---


## 10. Contact

**Sabbir Hossain Durjoy**<br>
Health Informatics Research Lab (HIRL)<br>
Department of CSE<br>
Daffodil International University, Bangladesh<br>
Email: [hossain15-4724@diu.edu.bd](mailto:hossain15-4724@diu.edu.bd)
