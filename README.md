#  News Topic Classifier Using BERT

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/-Transformers-yellow)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Internship Task 1** — Fine-tune `bert-base-uncased` on the AG News dataset for multi-class news headline classification.

---

##  Objective

Build an end-to-end NLP pipeline that:
1. Loads and preprocesses the **AG News** dataset from Hugging Face.
2. Fine-tunes **BERT** (`bert-base-uncased`) for 4-class sequence classification.
3. Evaluates the model using **Accuracy** and **macro F1-Score**.
4. Deploys the model with a **Gradio** web interface for live interaction.

---

##  Project Structure

```
news-topic-classifier/
├── notebooks/
│   └── news_classifier_bert.ipynb   # Full end-to-end Jupyter notebook
├── src/
│   ├── train.py                     # Training script (CLI)
│   ├── evaluate.py                  # Evaluation & visualisation script
│   └── predict.py                   # Standalone inference utility
├── app/
│   └── gradio_app.py                # Gradio web UI for deployment
├── models/                          # Saved model weights (git-ignored)
├── results/                         # Plots & evaluation reports
├── data/                            # (empty — dataset fetched via HF)
├── requirements.txt
├── .gitignore
└── README.md
```

---

##  Dataset — AG News

| Split | Samples | Categories |
|-------|---------|------------|
| Train | 120,000 | 4          |
| Test  |   7,600 | 4          |

**Categories:** `World` · `Sports` · `Business` · `Sci/Tech`

Source: [Hugging Face — ag_news](https://huggingface.co/datasets/ag_news)

---

##  Methodology / Approach

### 1. Data Preprocessing
- Load AG News via `datasets.load_dataset("ag_news")`.
- Tokenize headlines with `BertTokenizerFast` (max length = 128 tokens).
- Pad / truncate to a fixed sequence length for batch efficiency.

### 2. Model Architecture
- **Base model:** `bert-base-uncased` (110M parameters, 12 transformer layers).
- **Classification head:** Linear layer on top of the `[CLS]` token embedding, projecting to 4 output logits.
- Fine-tuning updates **all** model weights (full fine-tune, not adapter-only).

### 3. Training Configuration
| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Warmup Ratio | 10% |
| Batch Size | 32 |
| Epochs | 3 |
| Scheduler | Linear decay with warmup |
| Mixed Precision | fp16 (if GPU available) |
| Early Stopping | Patience = 2 epochs |

### 4. Evaluation Metrics
- **Accuracy** — fraction of correctly classified samples.
- **Macro F1-Score** — unweighted mean of per-class F1, handles class balance.
- **Classification Report** — per-class precision, recall, F1, and support.
- **Confusion Matrix** — visualises class-wise prediction errors.

---

##  Key Results

> Results obtained with 10,000 training samples (subset for faster demo).  
> Full dataset (120K) typically yields **Accuracy ≈ 94–95%, F1 ≈ 0.94**.

| Metric | Value (subset) |
|--------|---------------|
| Accuracy | ~91–93% |
| Macro F1 | ~0.91–0.93 |

### Observations
- **Sports** and **Business** are the easiest categories — very distinct vocabulary.
- **World** and **Sci/Tech** show minor confusion due to overlapping terminology (e.g., "NASA budget cuts" → World + Sci/Tech).
- Training on the full 120K samples closes that gap significantly.
- `fp16` mixed-precision training reduces GPU memory usage by ~40% with no accuracy drop.

---

##  Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/<your-username>/news-topic-classifier.git
cd news-topic-classifier
pip install -r requirements.txt
```

### 2. Train the Model
```bash
# Quick demo — 10,000 samples, 3 epochs
python src/train.py

# Full training on all 120,000 samples
python src/train.py --max_samples -1 --epochs 4
```

### 3. Evaluate
```bash
python src/evaluate.py --model_dir models/bert-ag-news-final
```

### 4. Predict a Single Headline
```bash
python src/predict.py --text "Apple unveils M4 chip with record performance"
```

### 5. Launch Gradio App
```bash
python app/gradio_app.py
# With public share link:
python app/gradio_app.py --share
```

### 6. Run the Jupyter Notebook
```bash
jupyter notebook notebooks/news_classifier_bert.ipynb
```

---

##  Skills Demonstrated

| Skill | How |
|---|---|
| NLP with Transformers | BERT tokenization, attention masks, `[CLS]` pooling |
| Transfer Learning | Fine-tuning pre-trained `bert-base-uncased` |
| Hugging Face Ecosystem | `datasets`, `transformers`, `Trainer` API |
| Evaluation Metrics | Accuracy, Macro F1, confusion matrix, classification report |
| Visualisation | Matplotlib / Seaborn plots saved as PNG |
| Model Deployment | Gradio web UI with live inference |
| Code Quality | CLI scripts, docstrings, type hints, reproducibility seeds |

---

##  Output Files

After running the pipeline, the `results/` folder contains:

| File | Description |
|------|-------------|
| `eda_plots.png` | Class distribution + text length histogram |
| `confusion_matrix.png` | Raw + normalised confusion matrices |
| `per_class_metrics.png` | Precision / Recall / F1 per category |
| `training_loss.png` | Train vs eval loss across epochs |
| `classification_report.txt` | Full text evaluation report |

---

##  Dependencies

See `requirements.txt`. Key packages:
- `torch` ≥ 2.0
- `transformers` ≥ 4.40
- `datasets` ≥ 2.18
- `gradio` ≥ 4.25
- `scikit-learn` ≥ 1.4

---

##  License

MIT — see [LICENSE](LICENSE).
