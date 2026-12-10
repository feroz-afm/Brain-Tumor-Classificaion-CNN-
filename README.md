<p align="center">
  <img src="assets/banner.jpg" alt="Brain Tumor Classification (CNN)" width="100%">
</p>

<h1 align="center">🧠 Brain Tumor Classification with CNN</h1>

<p align="center">
  <b>Four-class brain MRI classification (glioma · meningioma · pituitary · no tumor) with a convolutional neural network trained from scratch</b>
</p>

<p align="center">
  <a href="https://github.com/feroz-afm/Brain-Tumor-Classificaion-CNN-/actions/workflows/ci.yml"><img src="https://github.com/feroz-afm/Brain-Tumor-Classificaion-CNN-/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Test%20accuracy-89.0%25-16a34a" alt="Accuracy">
  <img src="https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="License"></a>
</p>

## 📌 Overview

Brain tumors are diagnosed from MRI scans read by specialist radiologists, and the tumor **type** decides the treatment. This project trains a compact **8-layer CNN (1.28 M parameters)** on 3,264 MRI slices. It sorts each image into **glioma, meningioma, pituitary tumor or no tumor**, and reaches **89.0 % accuracy** on a held-out test split. Pituitary tumors are recognised almost perfectly (F1 0.98).

The original Kaggle notebook has been turned into a clean, tested Python package with scripts to **train, evaluate and predict**, plus full documentation of the data, the model, the results and their limits.

## 💡 Why This Project

- **Clinical need**: distinguishing glioma, meningioma and pituitary tumors early guides surgery and therapy, but expert radiologists are scarce in many regions.
- **Triage & second opinion**: a fast classifier can prioritise suspicious scans and flag possible misses.
- **A strong baseline**: a from-scratch CNN shows how far simple deep learning gets before transfer learning or segmentation.
- **Learning by building**: end-to-end practice with medical imaging, from preprocessing to honest evaluation.

More: [`docs/MOTIVATION.md`](docs/MOTIVATION.md)

## 📊 Results

| Metric | Value |
|---|---:|
| **Test accuracy** (327 images) | **89.0 %** |
| Macro F1 | 0.892 |
| Best validation accuracy | 92.86 % (epoch 43) |
| Final train / val accuracy | 94.85 % / 89.46 % |
| Parameters | 1,283,716 |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Glioma | 0.900 | 0.774 | 0.832 |
| Meningioma | 0.817 | 0.895 | 0.854 |
| No tumor | 0.860 | 0.942 | 0.899 |
| **Pituitary** | **0.988** | **0.977** | **0.983** |

<table>
<tr>
<td width="50%"><img src="results/figures/accuracy_curve.png" alt="Accuracy curve"><p align="center"><sub>Training vs validation accuracy</sub></p></td>
<td width="50%"><img src="results/figures/loss_curve.png" alt="Loss curve"><p align="center"><sub>Training vs validation loss</sub></p></td>
</tr>
<tr>
<td><img src="results/figures/confusion_matrix.png" alt="Confusion matrix"><p align="center"><sub>Confusion matrix on the 327-image test split</sub></p></td>
<td><img src="results/figures/sample_prediction.png" alt="Sample MRI"><p align="center"><sub>Sample MRI (pituitary) → predicted <b>pituitary</b></sub></p></td>
</tr>
</table>

**Key findings**
- The main error is **glioma → meningioma** (17 of 93 gliomas). Both are intracranial masses that look alike on a single 2-D slice.
- **Overfitting after ~30 epochs**: validation loss plateaus while training loss keeps falling. Early stopping would keep the epoch-43 model (92.9 % val).
- 8 tumors were predicted as *no tumor*. These clinically important false negatives are the first target for improvement.

Full analysis: [`docs/RESULTS.md`](docs/RESULTS.md)

## 🔬 Methodology

```
MRI (4 classes) → OpenCV read + resize 150×150 → shuffle (seed 101) → 90/10 split → one-hot
      → CNN: 8×Conv2D(3×3, ReLU) + MaxPool + Dropout 0.3 → Dense 512 → Dense 512 → Softmax(4)
      → Adam · categorical cross-entropy · 50 epochs · validation_split 0.1
      → accuracy/loss curves · confusion matrix · per-class precision/recall/F1
```

| Stage | Details |
|---|---|
| Data | 3,264 MRI images, resized to 150×150×3 |
| Split | 2,937 train (10 % used for validation) / 327 test |
| Model | 8 conv layers (64→64→64→128→128→128→128→256), 2 dense layers of 512 |
| Training | Adam (lr 1e-3), batch 32, 50 epochs, Tesla P100 (~2 s/epoch) |

Details: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## 🗂️ Dataset

[Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) on Kaggle:

| Glioma | Meningioma | No tumor | Pituitary | Total |
|---:|---:|---:|---:|---:|
| 926 | 937 | 500 | 901 | **3,264** |

The notebook merges the original Training/Testing folders and re-splits them 90/10. See [`docs/DATASET.md`](docs/DATASET.md).

## 📁 Project Structure

```
Brain-Tumor-Classificaion-CNN-/
├── notebooks/          # original Kaggle notebook with outputs
├── src/brain_tumor/    # reusable package
│   ├── config.py       #   settings from the notebook run
│   ├── data.py         #   load, resize, encode, split
│   ├── model.py        #   CNN architecture (+ parameter counter)
│   ├── metrics.py      #   confusion matrix, precision/recall/F1
│   ├── plots.py        #   training curves, confusion matrix
│   └── predict.py      #   single-image inference
├── scripts/            # download_data.sh · train.py · evaluate.py · predict.py · plot_results.py
├── configs/            # default.yaml
├── results/            # metrics.json · classification_report.md · training_history.csv · figures/
├── docs/               # motivation, dataset, methodology, architecture, results, limitations, …
├── tests/              # pytest suite (runs without TensorFlow)
├── data/  models/      # dataset and weights go here (not committed)
└── assets/             # banner and author photo
```

## 🚀 Quick Start

```bash
git clone https://github.com/feroz-afm/Brain-Tumor-Classificaion-CNN-
cd Brain-Tumor-Classificaion-CNN-
pip install -r requirements.txt
make data        # download the Kaggle dataset (needs the Kaggle CLI)
make train       # train 50 epochs → models/braintumor.h5
make evaluate    # confusion matrix + metrics on the test split
python scripts/predict.py path/to/mri.jpg
```

```python
from tensorflow import keras
from brain_tumor.predict import predict_image

model = keras.models.load_model("models/braintumor.h5")
print(predict_image(model, "mri.jpg"))
# {'class': 'pituitary', 'confidence': 0.99, 'probabilities': {...}}
```

Or run the [notebook](notebooks/brain-tumor-classification-cnn.ipynb) on Kaggle with a GPU. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
make test    # data loading, label encoding, split, architecture size, metrics, plots
make lint
```

CI runs Ruff and pytest on Python 3.10 and 3.12. TensorFlow-only tests are skipped automatically when TensorFlow is not installed.

## ⚠️ Limitations

- Training and Testing folders are merged before splitting, so near-duplicate slices may leak into the test set. Use `scripts/train.py --keep-official-test` for a stricter check.
- There is no pixel normalisation, augmentation or early stopping, and results come from a single run.
- The test set is small (327 images, about ±3.4 % uncertainty), and the model works on 2-D slices only.
- **This is a research and learning project, not a diagnostic tool.**

Details: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)

## 🛣️ Future Work

- [ ] Normalise inputs, add augmentation (flip, rotate, zoom) and early stopping
- [ ] Transfer learning with ResNet50 / EfficientNet / DenseNet
- [ ] Patient-level splits and k-fold cross-validation
- [ ] Grad-CAM heatmaps to show *where* the model looks
- [ ] A small web demo (Streamlit or Gradio) for drag-and-drop prediction

## 📚 Related Work

- Cheng et al. (2015), *PLoS ONE*: tumor region augmentation, and the figshare brain-tumor dataset
- Swati et al. (2019), *Comput. Med. Imaging Graph.*, and Deepak & Ameer (2019), *Comput. Biol. Med.*: transfer learning for brain-tumor MRI
- Simonyan & Zisserman (2015), VGG: stacked 3×3 convolutions · Srivastava et al. (2014): dropout · Kingma & Ba (2015): Adam
- Louis et al. (2021): WHO CNS5 classification of brain tumors

Full list: [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md)

## 👨‍💻 Author

<table>
<tr>
<td width="150" valign="top"><img src="assets/author.jpg" alt="Md Feroz Ahmed" width="140"></td>
<td valign="top">

**Md Feroz Ahmed**<br>
AI Engineer & Researcher · CSE, Pundra University of Science & Technology, Bogura, Bangladesh

🌐 **Portfolio:** [feroz-portfolio-h82y.vercel.app](https://feroz-portfolio-h82y.vercel.app/)<br>
✉️ **Email:** [ferozahmedafm@gmail.com](mailto:ferozahmedafm@gmail.com)<br>
💼 **LinkedIn:** [md-feroz-ahmed](https://www.linkedin.com/in/md-feroz-ahmed-8126b53aa/)<br>
📊 **Kaggle:** [mdferozahmedafm](https://www.kaggle.com/mdferozahmedafm)<br>
🐙 **GitHub:** [@feroz-afm](https://github.com/feroz-afm)

</td>
</tr>
</table>

## 📝 Citation

```bibtex
@software{ahmed2026braintumorcnn,
  author = {Ahmed, Md Feroz},
  title  = {Brain Tumor Classification with CNN},
  year   = {2026},
  url    = {https://github.com/feroz-afm/Brain-Tumor-Classificaion-CNN-}
}
```

## 🤝 Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## 📄 License

[Apache License 2.0](LICENSE). The MRI dataset belongs to its Kaggle authors and follows its own license.

<p align="center"><sub>If this project helped you, consider giving it a ⭐</sub></p>
