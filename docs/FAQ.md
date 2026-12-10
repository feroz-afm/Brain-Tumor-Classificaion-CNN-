# FAQ

**Can I use this model to diagnose patients?**
No. It is a research and learning baseline trained on a small public dataset. See [LIMITATIONS.md](LIMITATIONS.md).

**Why 150 × 150 images?**
It is a common compromise: small enough to train quickly on ~3k images, large enough to keep tumor shape and position visible.

**Why is glioma the hardest class?**
Gliomas vary a lot in size, shape and intensity. On a single 2-D slice, many look like meningiomas. 17 of the 93 test gliomas were confused with meningioma.

**How can accuracy be improved?**
Normalise inputs (`/255`), add augmentation, use early stopping, and try transfer learning (ResNet, EfficientNet). Evaluate on the untouched Testing folder (`--keep-official-test`) for an honest number.

**Do I need a GPU?**
For training, yes, practically speaking. Prediction on a few images runs fine on a CPU, and the tests run without TensorFlow.

**Where are the trained weights?**
Not committed (~15 MB). Run `make train`, or download `braintumor.h5` from the Kaggle notebook output.
