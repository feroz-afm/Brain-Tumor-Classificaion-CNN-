# Results

From the notebook run on Kaggle (Tesla P100). Raw files: [`results/`](../results/).

## Headline

| Metric | Value |
|---|---:|
| **Test accuracy** (327 images) | **89.0 %** (291 / 327) |
| Macro F1 | 0.892 |
| Weighted F1 | 0.889 |
| Final train accuracy (epoch 50) | 94.85 % |
| Final validation accuracy (epoch 50) | 89.46 % |
| Best validation accuracy | 92.86 % (epoch 43) |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Glioma | 0.900 | 0.774 | 0.832 | 93 |
| Meningioma | 0.817 | 0.895 | 0.854 | 95 |
| No tumor | 0.860 | 0.942 | 0.899 | 52 |
| Pituitary | **0.988** | **0.977** | **0.983** | 87 |

## Confusion matrix

<p align="center"><img src="../results/figures/confusion_matrix.png" width="480" alt="Confusion matrix"></p>

| True ↓ / Pred → | glioma | meningioma | no_tumor | pituitary |
|---|---:|---:|---:|---:|
| glioma | **72** | 17 | 4 | 0 |
| meningioma | 6 | **85** | 4 | 0 |
| no_tumor | 0 | 2 | **49** | 1 |
| pituitary | 2 | 0 | 0 | **85** |

## Training curves

| Accuracy | Loss |
|:---:|:---:|
| ![acc](../results/figures/accuracy_curve.png) | ![loss](../results/figures/loss_curve.png) |

## What the numbers say
- **Pituitary tumors are almost perfectly recognised** (F1 0.98). They sit in a distinctive location (the sella turcica), which makes them visually easy.
- **Glioma is the hardest class** (recall 0.77). 17 of 93 gliomas were predicted as meningioma. That is the main error in the whole matrix. Both are intra-cranial masses that can look alike on a single 2-D slice.
- **No-tumor recall is high (0.94)**, but 8 tumors (4 glioma and 4 meningioma) were called "no tumor". These false negatives matter most clinically.
- **Overfitting appears after ~epoch 30.** Training loss keeps falling (to 0.15), while validation loss stops improving and fluctuates between 0.27 and 0.55. The saved model is the epoch-50 model, not the best epoch (43). Early stopping would likely add 1 to 3 points.
- With 327 test images, the 95 % confidence interval for 89.0 % accuracy is roughly **±3.4 points**.
