# Limitations & Honest Notes

1. **Official test folder not kept separate.** The notebook merges `Training/` and `Testing/` and re-splits them randomly. Scans from the same patient or near-duplicate slices may therefore appear in both train and test, which can inflate the test score. A stricter protocol is available with `scripts/train.py --keep-official-test`.
2. **No pixel normalisation.** Images are fed as raw 0–255 values (no `/255`). The model still converges, but scaling usually makes training faster and more stable.
