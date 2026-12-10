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
