# Data

The MRI images are **not** committed. Download them with `make data` (Kaggle CLI) or manually from
[Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) into:

```
data/brain-tumor-classification-mri/
├── Training/{glioma_tumor,meningioma_tumor,no_tumor,pituitary_tumor}/
└── Testing/{glioma_tumor,meningioma_tumor,no_tumor,pituitary_tumor}/
```

See [`docs/DATASET.md`](../docs/DATASET.md).
