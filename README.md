# AeroVision AI – Verifiable UAV & Remote-Sensing Intelligence Platform

[![Platform](https://img.shields.io/badge/Platform-PyTorch%20%7C%20Flask%20%7C%20TailwindCSS-brightgreen)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](#)
[![CUDA](https://img.shields.io/badge/CUDA-Enabled%20(RTX%202050)-orange)](#)
[![License](https://img.shields.io/badge/License-Academic%20Research-lightgrey)](#)

AeroVision AI is an end-to-end aerial intelligence and verifiable deep learning platform designed for unmanned aerial vehicle (UAV) and satellite remote-sensing scene classification. It provides rigorous data deduplication, isolated sequential training across multiple architectures, automated statistical evaluation on held-out test data, Grad-CAM visual explainability, and edge deployment screening.

---

## 1. System Architecture & Capabilities

### Supported Architectures
- **ResNet50:** Residual deep architecture with identity shortcut mapping; feature extraction through 2048-dim bottleneck blocks.
- **VGG16:** Deep convolutional network with stacked $3 \times 3$ filters and high representational density.
- **EfficientNet-B0:** Compound-scaled neural network optimizing depth, width, and resolution for edge-constrained UAV systems.

### Remote-Sensing Benchmark Datasets
- **UC Merced Land Use:** 21 land-use classes, 2,100 high-resolution aerial images, 70/15/15 stratified partition.
- **NWPU-RESISC45:** 45 scene categories, 31,500 images ($256 \times 256$), benchmark 20/10/70 split protocol.
- **AID (Aerial Image Dataset):** 30 classes, multi-source aerial imagery across varying flight altitudes and seasons.

### Zero Data Leakage Guarantee
Dataset partitions are clustered using connected components over **exact MD5** and **perceptual 64-bit difference hashes (dHash)**. All duplicate image groups are strictly contained within a single partition, eliminating optimistic test leakage.

---

## 2. Benchmark Verification Results (`EXP_20261107_234810`)

Evaluated on untouched test split (315 images across 21 classes) under identical hardware:

| Architecture | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Latency (Mean) | Throughput (FPS) | Model Size | Checkpoint Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | **98.41%** | 98.50% | 98.41% | **98.40%** | **6.98 ms** | **143.3 FPS** | 90.2 MB | **VERIFIED** |
| **VGG16** | **97.78%** | 97.99% | 97.78% | **97.77%** | 98.60 ms | 10.1 FPS | 512.5 MB | **VERIFIED** |
| **EfficientNet-B0** | **98.41%** | 98.47% | 98.41% | **98.40%** | **9.12 ms** | **109.7 FPS** | **15.7 MB** | **VERIFIED** |

*All results recorded from real checkpoints stored under `models/` and `metrics/`.*

---

## 3. Directory Structure

```text
Aerial/
├── datasets/
│   ├── manifests/              # Partition manifests and data quality reports
│   │   ├── uc_merced/          # train_manifest.csv, val_manifest.csv, test_manifest.csv
│   │   └── nwpu_resisc45/      # Deduplicated 20/10/70 split manifests
│   └── uc_merced/              # Extracted raw images
├── models/
│   └── <dataset>/<exp_id>/<architecture>/
│       ├── best_model.pth      # Top checkpoint saved by early stopping
│       ├── last_checkpoint.pth # Final training state
│       ├── model_metadata.json # Parameters, layers, receptive field
│       └── class_to_index.json # Label mappings
├── metrics/
│   └── <dataset>/<exp_id>/
│       ├── <architecture>/     # Per-model evaluation reports and plots
│       │   ├── classification_report.csv / .txt
│       │   ├── confusion_matrix.csv / .png
│       │   ├── training_history.csv / .png
│       │   └── benchmark_summary.json
│       └── comparison/         # Multi-model aggregated exports
│           ├── all_models_comparison.csv / .json / .txt
│           ├── comparison_radar_chart.png
│           └── best_model_summary.json
├── reports/                    # Publication-grade PDF benchmark reports
├── ml/                         # PyTorch model definitions, datasets, Grad-CAM, training engine
├── agents/                     # Deterministic ML pipeline coordinator agents
├── services/                   # Hardware inspection, PDF generator, artifact manager
├── storage/                    # aerovision.db (SQLite WAL-mode registry)
├── templates/                  # 14 Jinja2 HTML templates styled with Tailwind CSS
├── static/                     # Static assets and uploads
├── tests/                      # Automated test suite (26 unit & integration tests)
├── train.bat                   # Standalone training pipeline execution script
├── run.bat                     # Flask web platform launcher script
└── app.py                      # Flask web application & research workspace
```

---

## 4. Execution & Quickstart

### A. Launching the Web Application
The web platform runs completely decoupled from training. It loads existing checkpoints and evaluation results:

```cmd
run.bat
```
*or:*
```cmd
python app.py
```
Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.

### B. Executing the Model Training Pipeline
To train architectures on a dataset (sequential execution with CUDA cache flushing):

```cmd
train.bat
```

Custom arguments:
```cmd
train.bat --dataset uc_merced --epochs 20 --batch_size 32 --architectures ResNet50,VGG16,EfficientNet-B0
```

Smoke test (pipeline verification only):
```cmd
train.bat smoke
```

### C. Running the Automated Test Suite
Run all 26 unit and integration tests across data preparation, model registry, metrics, artifact saving, and web routes:

```cmd
python -m unittest discover -s tests
```

---

## 5. Web Platform Pages & Navigation

### Public Platform
1. **Home (`/`):** Platform overview, research highlights, workflow diagram, UAV application domains, and verified results.
2. **About (`/about`):** Detailed research methodology, architecture diagrams, benchmark datasets, and performance comparison table.
3. **Classification (`/classify`):** Drag-and-drop image upload, model selector, prediction confidence distribution, top-5 alternative classes, and interactive Grad-CAM heatmap visualization.
4. **Contact (`/contact`):** Collaboration and academic enquiry form with SQLite database persistence.

### Research Workspace
5. **Dashboard (`/dashboard`):** System KPI cards, host compute hardware detection, recommended deployment profile, and recent benchmark runs.
6. **Dataset Explorer (`/datasets`):** Inspected dataset cards with class counts, split ratios, and duplicate analysis.
7. **Dataset Detail (`/datasets/<id>`):** Granular class breakdowns and direct manifest downloads.
8. **Experiment Explorer (`/experiments`):** Multi-model benchmark runs with execution statuses.
9. **Experiment Detail (`/experiments/<id>`):** Three-architecture side-by-side comparative table, loss/accuracy curves, confusion matrices, and model weight downloads.
10. **Model Library (`/models`):** Neural weight checkpoints catalog with parameter sizes and direct `best_model.pth` download links.
11. **Metrics Explorer (`/metrics`):** Model selector, precision/recall/F1 breakdowns, raw confusion matrices, and calibration data.
12. **Agent Activity Center (`/agents`):** Status and execution logs for the 6 deterministic ML workflow agents.
13. **Reports (`/reports`):** One-click ReportLab PDF publication download and tabular CSV/JSON metric exports.

