# Limitations & Honest Notes

1. **Official test folder not kept separate.** The notebook merges `Training/` and `Testing/` and re-splits them randomly. Scans from the same patient or near-duplicate slices may therefore appear in both train and test, which can inflate the test score. A stricter protocol is available with `scripts/train.py --keep-official-test`.
2. **No pixel normalisation.** Images are fed as raw 0–255 values (no `/255`). The model still converges, but scaling usually makes training faster and more stable.
3. **No augmentation, no early stopping.** The epoch-50 weights are saved, although validation accuracy peaked at epoch 43 (92.86 %) and the loss curves show overfitting after ~30 epochs.
4. **Single run, unseeded TensorFlow.** Only the split is seeded (`random_state=101`). Weight initialisation and GPU kernels are not, so a re-run will give slightly different numbers.
5. **Small test set.** 327 images gives about ±3.4 % uncertainty on accuracy.
6. **The demo prediction is in-sample.** The single-image example uses a file from `Training/`, which the model may have seen during training.
7. **2-D slices, 4 classes only.** Real diagnosis uses full 3-D volumes, several MRI sequences (T1, T1c, T2, FLAIR), patient history and many more tumor types (WHO CNS5 lists dozens).
8. **Not a medical device.** This is a research and learning project. It must not be used to diagnose or treat patients.
