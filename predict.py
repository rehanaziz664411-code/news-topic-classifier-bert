"""
predict.py
──────────
Standalone inference utility for the fine-tuned BERT news classifier.

Usage:
    python src/predict.py --text "NASA launches new Mars rover"
    python src/predict.py --file headlines.txt
"""

import argparse
from transformers import pipeline
import torch


def load_classifier(model_dir: str):
    """Return a Hugging Face text-classification pipeline."""
    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline(
        "text-classification",
        model=model_dir,
        tokenizer=model_dir,
        device=device,
        return_all_scores=True,   # return probabilities for all classes
    )
    return clf


def predict_one(clf, text: str) -> dict:
    """Predict the category of a single headline."""
    scores = clf(text)[0]                         # list of {label, score}
    best   = max(scores, key=lambda x: x["score"])
    return {
        "text":       text,
        "predicted":  best["label"],
        "confidence": best["score"],
        "all_scores": {s["label"]: round(s["score"], 4) for s in scores},
    }


def main():
    parser = argparse.ArgumentParser(description="Classify news headlines")
    parser.add_argument("--model_dir", default="models/bert-ag-news-final")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Single headline to classify")
    group.add_argument("--file", type=str, help="Text file with one headline per line")
    args = parser.parse_args()

    print(f"Loading model from {args.model_dir}...")
    clf = load_classifier(args.model_dir)
    print("Model ready.\n")

    headlines = []
    if args.text:
        headlines = [args.text]
    else:
        with open(args.file) as f:
            headlines = [line.strip() for line in f if line.strip()]

    print(f"{'─'*70}")
    for headline in headlines:
        result = predict_one(clf, headline)
        print(f"  Headline   : {result['text']}")
        print(f"  Prediction : {result['predicted']}  ({result['confidence']:.2%})")
        print(f"  All scores : {result['all_scores']}")
        print(f"{'─'*70}")


if __name__ == "__main__":
    main()
