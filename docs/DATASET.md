# Dataset

**Brain Tumor Classification (MRI)** by Sartaj Bhuvaji et al., Kaggle ([link](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)). The notebook reads it from `/kaggle/input/brain-tumor-classification-mri`.

| Class | Folder | Training | Testing | Total |
|---|---|---:|---:|---:|
| Glioma | `glioma_tumor` | 826 | 100 | 926 |
| Meningioma | `meningioma_tumor` | 822 | 115 | 937 |
| No tumor | `no_tumor` | 395 | 105 | 500 |
| Pituitary | `pituitary_tumor` | 827 | 74 | 901 |
| **Total** | | **2,870** | **394** | **3,264** |

The notebook loads all **3,264** images (its printed array shape is `(3264, 150, 150, 3)`).

## How the notebook uses it
1. Every image is read with OpenCV (BGR, 3 channels) and resized to **150 × 150**.
2. **Training and Testing folders are merged**, shuffled (`random_state=101`) and re-split **90 / 10**. This gives 2,937 training and 327 test images.
3. Keras `validation_split=0.1` holds out the last 10 % of the training array (~294 images) for validation during training.

| Split | Images |
|---|---:|
| Train (fit) | ~2,643 |
| Validation | ~294 |
| Test | 327 |

Test-set class counts (from the confusion matrix): glioma 93, meningioma 95, no tumor 52, pituitary 87.

## Example
<p align="center"><img src="../results/figures/sample_prediction.png" width="320" alt="Coronal T1 MRI from the pituitary_tumor class"></p>

A coronal MRI slice from the `pituitary_tumor` class. The model predicts index 3 (**pituitary**) for it. Note that this image comes from the Training folder, so it is not an unseen test case.
