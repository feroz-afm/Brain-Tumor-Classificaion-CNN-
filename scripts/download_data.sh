#!/usr/bin/env bash
# Download the Brain Tumor Classification (MRI) dataset into data/.
# Requires the Kaggle CLI and an API token (~/.kaggle/kaggle.json).
set -euo pipefail
mkdir -p data/brain-tumor-classification-mri
kaggle datasets download -d sartajbhuvaji/brain-tumor-classification-mri \
  -p data/brain-tumor-classification-mri --unzip
ls data/brain-tumor-classification-mri
