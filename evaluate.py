"""
evaluate.py
───────────
Load a fine-tuned BERT model and produce a full evaluation report
with confusion matrix and per-class metrics.

Usage:
    python src/evaluate.py --model_dir models/bert-ag-news-final
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from datasets import load_dataset
from transformers import BertTokenizerFast, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix,
    precision_recall_fscore_support,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",   default="models/bert-ag-news-final")
    parser.add_argument("--max_length",  type=int, default=128)
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--output_dir",  default="results")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load tokenizer & model ────────────────────────────────────────────────
    print(f" Loading model from: {args.model_dir}")
    tokenizer = BertTokenizerFast.from_pretrained(args.model_dir)
    model     = BertForSequenceClassification.from_pretrained(args.model_dir)
    model.to(device)

    label_names = list(model.config.id2label.values())
    num_labels  = len(label_names)
    print(f"   Labels: {label_names}")

    # ── Load & tokenize test set ──────────────────────────────────────────────
    print("\n📂 Loading test data...")
    raw = load_dataset("ag_news")
    test_ds = raw["test"].shuffle(seed=42).select(range(args.max_samples))

    def tokenize(batch):
        return tokenizer(
            batch["text"], padding="max_length",
            truncation=True, max_length=args.max_length,
        )

    test_ds = test_ds.map(tokenize, batched=True)
    test_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    # ── Predict ───────────────────────────────────────────────────────────────
    print("\n🔍 Running predictions...")
    training_args = TrainingArguments(
        output_dir="tmp_eval",
        per_device_eval_batch_size=args.batch_size,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args)
    output  = trainer.predict(test_ds)

    y_pred = np.argmax(output.predictions, axis=-1)
    y_true = output.label_ids

    # ── Metrics ───────────────────────────────────────────────────────────────
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro")
    print(f"\n Accuracy  : {acc:.4f}")
    print(f"   F1 (macro): {f1:.4f}")
    print("\n Classification Report:")
    print(classification_report(y_true, y_pred, target_names=label_names))

    # ── Save report ───────────────────────────────────────────────────────────
    report_path = os.path.join(args.output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Accuracy : {acc:.4f}\nF1 Macro : {f1:.4f}\n\n")
        f.write(classification_report(y_true, y_pred, target_names=label_names))
    print(f"\n Report saved: {report_path}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names, ax=axes[0])
    axes[0].set_title("Confusion Matrix (Counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
                xticklabels=label_names, yticklabels=label_names, ax=axes[1])
    axes[1].set_title("Confusion Matrix (Normalized)", fontweight="bold")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")

    plt.tight_layout()
    cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f" Confusion matrix saved: {cm_path}")

    # ── Per-class bar chart ───────────────────────────────────────────────────
    precision, recall, f1_scores, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(num_labels))
    )
    x = np.arange(num_labels); w = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - w, precision, w, label="Precision", color="#4C72B0")
    ax.bar(x,     recall,    w, label="Recall",    color="#55A868")
    ax.bar(x + w, f1_scores, w, label="F1",        color="#DD8452")
    ax.set_xticks(x); ax.set_xticklabels(label_names, fontsize=11)
    ax.set_ylim(0, 1.1); ax.set_title("Per-Class Metrics", fontweight="bold")
    ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    bar_path = os.path.join(args.output_dir, "per_class_metrics.png")
    plt.savefig(bar_path, dpi=150)
    plt.close()
    print(f" Per-class chart saved: {bar_path}")


if __name__ == "__main__":
    main()
