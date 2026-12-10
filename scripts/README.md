# Scripts

| Script | What it does |
|---|---|
| `download_data.sh` | Downloads the Kaggle dataset into `data/` |
| `train.py` | Trains the CNN, saves `models/braintumor.h5`, history CSV, curves and test score |
| `evaluate.py` | Confusion matrix, precision/recall/F1 → `outputs/metrics.json` |
| `predict.py` | Class and probabilities for one or more images |
| `plot_results.py` | Re-draws the figures from the recorded files in `results/` |

All scripts accept `--config configs/<file>.yaml`.
