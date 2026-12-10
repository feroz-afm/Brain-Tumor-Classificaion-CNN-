# Model Architecture

A plain `Sequential` CNN trained from scratch: 8 convolutional layers, 5 max-pooling layers, 6 dropout layers and 3 dense layers. It has **1,283,716** trainable parameters (4.90 MB).

```
Input 150×150×3
│
├─ Conv2D 64  3×3 ReLU → 148×148×64 ─ MaxPool 2×2 → 74×74 ─ Dropout 0.3
├─ Conv2D 64  3×3 ReLU → 72×72×64   ─ Dropout 0.3
├─ Conv2D 64  3×3 ReLU → 70×70×64   ─ MaxPool → 35×35
├─ Conv2D 128 3×3 ReLU → 33×33×128
├─ Conv2D 128 3×3 ReLU → 31×31×128  ─ MaxPool → 15×15 ─ Dropout 0.3
├─ Conv2D 128 3×3 ReLU → 13×13×128
├─ Conv2D 128 3×3 ReLU → 11×11×128  ─ MaxPool → 5×5   ─ Dropout 0.3
├─ Conv2D 256 3×3 ReLU → 3×3×256    ─ MaxPool → 1×1   ─ Dropout 0.3
├─ Flatten → 256
├─ Dense 512 ReLU
├─ Dense 512 ReLU ─ Dropout 0.3
└─ Dense 4 Softmax → [glioma, meningioma, no_tumor, pituitary]
```

| Layer | Output | Params |
|---|---|---:|
| conv2d (64) | 148×148×64 | 1,792 |
| conv2d_1 (64) | 72×72×64 | 36,928 |
| conv2d_2 (64) | 70×70×64 | 36,928 |
| conv2d_3 (128) | 33×33×128 | 73,856 |
| conv2d_4 (128) | 31×31×128 | 147,584 |
| conv2d_5 (128) | 13×13×128 | 147,584 |
| conv2d_6 (128) | 11×11×128 | 147,584 |
| conv2d_7 (256) | 3×3×256 | 295,168 |
| dense (512) | 512 | 131,584 |
| dense_1 (512) | 512 | 262,656 |
| dense_2 (4) | 4 | 2,052 |
| **Total** | | **1,283,716** |

Full Keras summary: [`results/model_summary.txt`](../results/model_summary.txt). The same network is defined in [`src/brain_tumor/model.py`](../src/brain_tumor/model.py), and a test checks that the parameter count matches.

## Design notes
- **Valid padding** everywhere, so each 3×3 conv shrinks the map by 2 pixels. After the last pooling the map is 1×1, which is why `Flatten` gives only 256 features.
- **Dropout 0.3** after most blocks fights overfitting on a ~3k-image dataset.
- The two 512-unit dense layers hold ~31 % of the parameters.
