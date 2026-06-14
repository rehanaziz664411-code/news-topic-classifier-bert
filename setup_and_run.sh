#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup_and_run.sh
# One-shot script: install deps → train → evaluate → launch Gradio
# ─────────────────────────────────────────────────────────────────────────────
set -e

echo "=========================================="
echo "  News Topic Classifier — Setup & Run"
echo "=========================================="

# 1. Install dependencies
echo -e "\n Installing dependencies..."
pip install -r requirements.txt -q

# 2. Train
echo -e "\n Training BERT (10K samples, 3 epochs)..."
python src/train.py --epochs 3 --batch_size 32 --max_samples 10000

# 3. Evaluate
echo -e "\n Evaluating model..."
python src/evaluate.py --model_dir models/bert-ag-news-final

# 4. Quick inference test
echo -e "\n Running inference test..."
python src/predict.py --text "SpaceX successfully lands Falcon 9 rocket for the 100th time"
python src/predict.py --text "Wall Street plunges as investors fear Fed rate hike"

# 5. Launch Gradio (comment out if running headless)
echo -e "\n Launching Gradio app on http://localhost:7860 ..."
python app/gradio_app.py --port 7860
