# AeroVision AI - IEEE Research Paper LaTeX Package

This directory contains the complete, publication-ready IEEE conference research paper package conforming to official IEEE formatting standards.

## Authors & Affiliation
- **Ms. K. Ghamya** (Assistant Professor, Dept. of CSE)
- **Potluru Pravallika**, **A. Sharanika**, **Manthena Vivek Varma**, **Kollu Ajay** (Undergraduate Researchers, Dept. of CSE)
- **Institution**: Mohan Babu University, Tirupati, Andhra Pradesh, India

---

## Directory Structure
- `main.tex`: Master LaTeX document (IEEEtran conference template).
- `references.bib`: BibTeX database with 20 peer-reviewed, verified literature citations.
- `IEEEtran.cls`: Official IEEE conference class file (v1.8b).
- `compile.bat`: One-click Windows compilation script (runs pdflatex + bibtex and launches PDF).
- `figures/`: High-resolution figures and benchmark plots referenced in `main.tex`:
  - `fig_performance_comparison.png`
  - `fig_inference_speed.png`
  - `fig_model_size.png`
  - `fig_training_time.png`
  - `fig_effnet_confusion_matrix.png`
  - `fig_resnet_confusion_matrix.png`
  - `fig_effnet_accuracy_curve.png`
  - `fig_gradcam_sample.png`
  - `fig_gradcam_agri21.png`
  - `fig_gradcam_residential.png`
  - `fig_gradcam_freeway.png`

---

## How to Compile

### Option 1: Overleaf (Recommended)
1. Zip this `latex/` folder (or select `main.tex`, `references.bib`, `IEEEtran.cls`, and `figures/`).
2. Go to [Overleaf](https://www.overleaf.com), click **New Project** $\rightarrow$ **Upload Project**, and upload the `.zip`.
3. Set the compiler to **pdfLaTeX** and click **Recompile**.

### Option 2: Local TeX Live / MiKTeX
Open a terminal in this `latex/` directory and run:
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
Or using `latexmk`:
```bash
latexmk -pdf main.tex
```
