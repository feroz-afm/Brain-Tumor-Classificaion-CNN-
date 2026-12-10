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
