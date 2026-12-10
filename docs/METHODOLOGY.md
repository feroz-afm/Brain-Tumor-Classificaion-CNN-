# Methodology

```
MRI images (4 folders) ─▶ OpenCV read + resize 150×150 ─▶ merge Training+Testing
   ─▶ shuffle (seed 101) ─▶ 90/10 split ─▶ one-hot labels
   ─▶ CNN (Adam, categorical cross-entropy, 50 epochs, batch 32, val_split 0.1)
   ─▶ save braintumor.h5 ─▶ curves ─▶ confusion matrix on 327 test images ─▶ single-image prediction
```

## 1. Preprocessing
- `cv2.imread` → BGR uint8, `cv2.resize` to 150×150.
- Labels are mapped to indices in the order `glioma, meningioma, no_tumor, pituitary`, then one-hot encoded (`to_categorical`).
- No pixel scaling and no augmentation are applied. Raw 0–255 values go into the network (see [LIMITATIONS.md](LIMITATIONS.md)).

## 2. Training
| Setting | Value |
|---|---|
| Optimizer | Adam (Keras defaults, lr = 0.001) |
| Loss | Categorical cross-entropy |
| Epochs | 50 |
| Batch size | 32 (Keras default, 83 steps/epoch) |
| Validation | `validation_split=0.1` |
| Hardware | Kaggle, Tesla P100-16GB (≈2 s/epoch) |

## 3. Evaluation
- Accuracy and loss curves from `history`.
- `argmax` predictions on the 327-image test split → confusion matrix → precision, recall and F1 per class ([`src/brain_tumor/metrics.py`](../src/brain_tumor/metrics.py)).
- A single-image demo on `Training/pituitary_tumor/p (100).jpg`.
