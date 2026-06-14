"""
train.py
────────
Fine-tune bert-base-uncased on the AG News dataset.

Usage:
    python src/train.py --epochs 3 --batch_size 32 --max_samples 10000
"""

import argparse
import os
import random
import numpy as np
import torch

from datasets import load_dataset
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ── Helpers ──────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    """Return accuracy and macro F1 from trainer predictions."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1":       f1_score(labels, preds, average="macro"),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune BERT on AG News")
    parser.add_argument("--model_name",   default="bert-base-uncased")
    parser.add_argument("--max_length",   type=int, default=128)
    parser.add_argument("--epochs",       type=int, default=3)
    parser.add_argument("--batch_size",   type=int, default=32)
    parser.add_argument("--lr",           type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_samples",  type=int, default=10_000,
                        help="Set to -1 to use full dataset (~120K train)")
    parser.add_argument("--output_dir",   default="models/bert-ag-news-final")
    return parser.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Device: {device}")
    print(f"🔧 Config: {vars(args)}\n")

    # ── 1. Load dataset ───────────────────────────────────────────────────────
    print(" Loading AG News dataset...")
    raw = load_dataset("ag_news")
    label_names = raw["train"].features["label"].names
    num_labels  = len(label_names)
    print(f"   Labels: {label_names}")

    train_ds = raw["train"]
    test_ds  = raw["test"]

    if args.max_samples > 0:
        train_ds = train_ds.shuffle(seed=SEED).select(range(args.max_samples))
        test_ds  = test_ds.shuffle(seed=SEED).select(range(min(2000, len(test_ds))))

    print(f"   Train: {len(train_ds)} | Test: {len(test_ds)}")

    # ── 2. Tokenize ───────────────────────────────────────────────────────────
    print("\n Tokenizing...")
    tokenizer = BertTokenizerFast.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=args.max_length,
        )

    train_ds = train_ds.map(tokenize, batched=True)
    test_ds  = test_ds.map(tokenize,  batched=True)

    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    test_ds.set_format("torch",  columns=["input_ids", "attention_mask", "label"])

    # ── 3. Model ──────────────────────────────────────────────────────────────
    print(f"\n Loading {args.model_name}...")
    model = BertForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        id2label={i: n for i, n in enumerate(label_names)},
        label2id={n: i for i, n in enumerate(label_names)},
    )
    model.to(device)

    # ── 4. Training ───────────────────────────────────────────────────────────
    print("\n Starting training...")
    training_args = TrainingArguments(
        output_dir                  = args.output_dir,
        num_train_epochs            = args.epochs,
        per_device_train_batch_size = args.batch_size,
        per_device_eval_batch_size  = args.batch_size,
        learning_rate               = args.lr,
        weight_decay                = args.weight_decay,
        warmup_ratio                = 0.1,
        evaluation_strategy         = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "f1",
        greater_is_better           = True,
        logging_dir                 = "results/logs",
        logging_steps               = 50,
        fp16                        = torch.cuda.is_available(),
        report_to                   = "none",
        seed                        = SEED,
    )

    trainer = Trainer(
        model           = model,
        args            = training_args,
        train_dataset   = train_ds,
        eval_dataset    = test_ds,
        compute_metrics = compute_metrics,
        callbacks       = [EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    # ── 5. Save ───────────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # ── 6. Final evaluation ───────────────────────────────────────────────────
    results = trainer.evaluate()
    print("\n Final Evaluation:")
    print(f"   Accuracy  : {results['eval_accuracy']:.4f}")
    print(f"   F1 (macro): {results['eval_f1']:.4f}")
    print(f"\n Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
