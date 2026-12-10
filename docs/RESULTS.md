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
