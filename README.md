# Lung nodule malignancy classification on LIDC-IDRI (DL project, group 5)

We classify 3D lung nodule patches from chest CT scans as **benign ("good")** or **malignant ("bad")**, and compare three 3D convolutional networks:

| Model | File | Idea |
|---|---|---|
| Baseline CNN | [baselineModel.py](baselineModel.py) | Small 3D CNN (two conv blocks + two fully connected layers) trained from scratch, based on [arXiv:1811.01424](https://arxiv.org/abs/1811.01424) |
| 3D U-Net (encoder–decoder) | [unetModel.py](unetModel.py) | 3D version of [U-Net](https://arxiv.org/abs/1505.04597) ([3D U-Net](https://arxiv.org/abs/1606.06650)) with skip connections, followed by global average pooling and a linear classification head |
| MedicalNet ResNet-10 | [mednet.py](mednet.py) | 3D [ResNet](https://arxiv.org/abs/1512.03385)-10 from [MedicalNet](https://github.com/Tencent/MedicalNet), pretrained on 23 medical datasets ([Med3D](https://arxiv.org/abs/1904.00625)) and fine-tuned with a new classification head |

Models are compared on **AUPRC** (area under the precision–recall curve), with 95% confidence intervals from a patient-level bootstrap. The trained weights are available as a [GitHub release](#trained-weights).

## Dataset

[LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) (The Cancer Imaging Archive): 1,018 thoracic CT scans, in which up to four radiologists annotated nodules and gave each a malignancy score from 1 to 5.

- **Label:** the mean malignancy score across the radiologists for a nodule. `label = 1` (malignant) if the mean is ≥ 3, otherwise `label = 0`.
- **Size after preprocessing:** 2,651 nodule patches from 875 patients (1,286 positive, 1,365 negative).
- **Ambiguous nodules:** 1,370 nodules have a mean score between 2.5 and 3.5. These are removed from the **training** set only (see [Results](#results)).

The raw scans and the generated patches are not in this repository because of GitHub's file size limits. However, we provide details on how to make the data needed to train the different models.

## Repository structure

```
.
├── Preprocessing.ipynb        # CT scans -> 3D patches (.npy) + metadata.csv
├── FinalBase_Train_Test.ipynb # train + test the baseline CNN
├── UNet_Train_Test.ipynb      # train + test the 3D U-Net
├── MedNet_Train_Test.ipynb    # fine-tune + test MedicalNet ResNet-10
├── Compare_Models.ipynb       # paired bootstrap comparison of two models
├── baselineModel.py           # baseline 3D CNN
├── unetModel.py               # 3D U-Net classifier
├── mednet.py                  # ResNet-10 (MedicalNet layout, classification head)
├── bootstrap.py               # patient-level bootstrap for AUPRC (CI + paired difference)
├── metadata.csv               # one row per patch: patient, path, label, malignancy, centers
├── pretrain_mednet/
│   └── resnet_10_23dataset.pth  # MedicalNet pretrained weights
├── results/                   # test predictions (.npz), loss curves and cluster logs of our runs
│   ├── withoutfiltering/      # full test set
│   └── withfiltering/         # ambiguous nodules also removed from the test set
└── requirements.txt
```

## Pipeline

### 1. Preprocessing ([Preprocessing.ipynb](Preprocessing.ipynb))

For every scan, using [`pylidc`](https://pylidc.github.io/):

1. Load the volume in Hounsfield units (`scan.to_volume()`).
2. **Resample** to an isotropic 1 × 1 × 1 mm voxel spacing (linear interpolation), so the same physical distance has the same size in every scan.
3. **Clip** to [−1000, 400] HU (lung tissue up to soft tissue/nodules) and min–max scale to [0, 1].
4. Transpose to (Z, Y, X) = (depth, height, width), the layout `Conv3d` expects.
5. Cluster the annotations per nodule, take the mean centroid of all annotations, and cut out a **36 × 48 × 48** patch centered on the nodule (edge padding at the scan border).
6. Save each patch as `data/patches/<patient>_{pos|neg}_<i>.npy` and write one row to `metadata.csv`.

### 2. Training ([FinalBase](FinalBase_Train_Test.ipynb), [UNet](UNet_Train_Test.ipynb), [MedNet](MedNet_Train_Test.ipynb))

All three notebooks use the same setup, so the comparison is fair:

- **Patient-level split** (no data leakage between nodules of the same patient): 15% of patients for test, then 15% of the remaining patients for validation. `random_state = 12`.
- **Normalization:** one global z-score (mean/std computed on the training set only), as used for MedicalNet's pretraining.
- **Loss:** `BCEWithLogitsLoss`, one logit per patch.
- **Optimizer:** AdamW (weight decay 1e-2), learning rate 1e-4, `ReduceLROnPlateau` scheduler, 100 epochs, batch size 16.
  MedicalNet uses a 10× higher learning rate (1e-3) for the new classification head than for the pretrained backbone.
- **Model selection:** the epoch with the best validation AUPRC is kept.
- **Augmentation:** random flips along each axis and random 90° rotations in the axial plane.
- **Decision threshold:** chosen on the validation set by maximizing F1, then applied to the test set.

### 3. Evaluation ([bootstrap.py](bootstrap.py), [Compare_Models.ipynb](Compare_Models.ipynb))

- Each notebook reports test AUPRC, accuracy, the confusion matrix and a classification report, and saves `y_true`, `y_prob` and `patient_ids` to `logits/<model>.npz`. The predictions of our own runs are stored under `results/`.
- `bootstrap_auprc` resamples **patients** (not nodules) with replacement 1000 times, which gives a 95% CI for the test AUPRC.
- `compare_auprc` is a **paired** bootstrap: both models are scored on the same resampled patients each round. If the 95% CI of the difference contains 0, the difference is not significant.

## Results

Test AUPRC with 95% patient-level bootstrap CI, recomputed from the `.npz` files in `results/`.

**`withoutfiltering`: full test set** (ambiguous nodules only removed from training). n = 464 patches, 48.9% positive.

| Model | AUPRC | 95% CI |
|---|---|---|
| Baseline CNN (no augmentation) | 0.755 | 0.694 – 0.814 |
| MedicalNet ResNet-10 | 0.753 | 0.699 – 0.808 |
| 3D U-Net | 0.736 | 0.673 – 0.797 |
| Baseline CNN + random flips (`randomflips`) | 0.765 |  |
| Baseline CNN + random 90° rotations (`rotate`) | 0.763 |  |

## Getting started

### Install

Python 3 with the pinned packages:

```bash
pip install -r requirements.txt
```

The notebooks pick CUDA, Apple Silicon (MPS) or CPU automatically.

### Data

1. Download LIDC-IDRI (DICOM) from [TCIA](https://www.cancerimagingarchive.net/collection/lidc-idri/).
2. Point `pylidc` to the download folder in `~/.pylidcrc`:
   ```ini
   [dicom]
   path = /path/to/LIDC-IDRI
   warn = True
   ```
3. Create the output folder and run [Preprocessing.ipynb](Preprocessing.ipynb). This writes `data/patches/*.npy` and `metadata.csv`.
   ```bash
   mkdir -p data/patches
   ```

### Pretrained MedicalNet weights

`MedNet_Train_Test.ipynb` loads `pretrain_mednet/resnet_10_23dataset.pth`. This file comes from the [Tencent/MedicalNet](https://github.com/Tencent/MedicalNet) release (`MedicalNet_pytorch_files2/pretrain/`).

### Run

1. Run one or more training notebooks top to bottom. The last cell saves the test predictions to `logits/<model>.npz`.
2. In [Compare_Models.ipynb](Compare_Models.ipynb), set the two `.npz` paths (from `logits/` or `results/`) and run it to get the paired difference in AUPRC.

## Trained weights

The final weights of the three models are attached to the GitHub release **[Final model weights](https://github.com/MielBreugelmans/dl_project_group5_2627/releases/latest)**:

| File | Model | Code | 
|---|---|---|
| `baseline_best.pt` | Baseline 3D CNN | [baselineModel.py](baselineModel.py) |
| `unet_best.pt` | 3D U-Net | [unetModel.py](unetModel.py) |
| `mednet_best.pt` | MedicalNet ResNet-10 (fine-tuned) | [mednet.py](mednet.py) | 

Each checkpoint is a dict with:

- `model_state_dict`: the model weights
- `threshold`: the decision threshold chosen on the validation set (max F1)
- `train_mean` and `train_std`: the z-score statistics of the training set, needed to normalize new patches
- `best_epoch` and `best_val_auprc`: the selected epoch and its validation AUPRC

To use a model on a preprocessed patch from [Preprocessing.ipynb](Preprocessing.ipynb):

```python
import torch
from unetModel import UNet  # or: from mednet import ResNet10 / from baselineModel import BaselineModel
device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load("unet_best.pt", map_location=device, weights_only=False)
model = UNet(n_class=1)     # ResNet10() / BaselineModel()
model.load_state_dict(ckpt["model_state_dict"])
model.to(device).eval()

threshold  = ckpt["threshold"]  
train_mean = ckpt["train_mean"]
train_std  = ckpt["train_std"]
best_epoch = ckpt["best_epoch"]
best_auprc = ckpt["best_val_auprc"]
print(f"Best epoch {ckpt['best_epoch']}, val AUPRC {ckpt['best_val_auprc']:.4f}")
```

## References

**Dataset**

- Armato III, S. G., et al. (2011). *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans.* Medical Physics, 38(2).

**MedicalNet (ResNet-10)**

- Chen, S., Ma, K., & Zheng, Y. (2019). *Med3D: Transfer Learning for 3D Medical Image Analysis.* [arXiv:1904.00625](https://arxiv.org/abs/1904.00625).
- Code and pretrained weights: [Tencent/MedicalNet](https://github.com/Tencent/MedicalNet). [mednet.py](mednet.py) follows `models/resnet.py` from this repository.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).

**U-Net**

- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).
- Çiçek, Ö., Abdulkadir, A., Lienkamp, S. S., Brox, T., & Ronneberger, O. (2016). *3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation.* MICCAI 2016. [arXiv:1606.06650](https://arxiv.org/abs/1606.06650).
- Our implementation ([unetModel.py](unetModel.py)) is based on [Cook your first U-Net in PyTorch](https://medium.com/data-science/cook-your-first-u-net-in-pytorch-b3297a844cf3).

**Other**

- Baseline CNN based on [arXiv:1811.01424](https://arxiv.org/abs/1811.01424).
- Parts of the code were written with help of Claude (Anthropic). This is marked in the code comments.
