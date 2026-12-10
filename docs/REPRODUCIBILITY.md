# Reproducing the Results

```bash
git clone https://github.com/feroz-afm/Brain-Tumor-Classificaion-CNN-
cd Brain-Tumor-Classificaion-CNN-
python -m venv .venv && source .venv/bin/activate
make install      # TensorFlow, OpenCV, scikit-learn, …
make data         # Kaggle CLI → data/brain-tumor-classification-mri
make train        # 50 epochs → models/braintumor.h5, outputs/*.png, outputs/training_history.csv
make evaluate     # confusion matrix + metrics.json on the 10 % test split
python scripts/predict.py "data/brain-tumor-classification-mri/Testing/pituitary_tumor/image(1).jpg"
```

- A GPU is strongly recommended. On a P100, an epoch takes ~2 s. On a CPU, expect minutes per epoch.
- Expect small differences from the recorded numbers (see [LIMITATIONS.md](LIMITATIONS.md) §4).
- To re-run on Kaggle, open [`notebooks/brain-tumor-classification-cnn.ipynb`](../notebooks/brain-tumor-classification-cnn.ipynb), attach the dataset and enable the GPU.
- Tests run without TensorFlow: `make dev && make test`.
