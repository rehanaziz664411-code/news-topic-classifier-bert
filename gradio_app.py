"""
gradio_app.py
─────────────
Gradio web UI for the fine-tuned BERT News Topic Classifier.

Run:
    python app/gradio_app.py
    # Or with a public share link:
    python app/gradio_app.py --share
"""

import argparse
import os
import torch
import gradio as gr
from transformers import pipeline

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_DIR  = os.getenv("MODEL_DIR", "models/bert-ag-news-final")
DEVICE     = 0 if torch.cuda.is_available() else -1

# Category descriptions shown in the UI
CATEGORY_INFO = {
    "World":    "🌍  International news, politics, conflicts, and global affairs.",
    "Sports":   "⚽  Athletes, games, tournaments, and sporting events.",
    "Business": "📈  Markets, companies, economy, and financial news.",
    "Sci/Tech": "🔬  Science discoveries, technology, and innovation.",
}

# Example headlines for the demo
EXAMPLES = [
    "NASA's Artemis mission prepares for next Moon landing attempt",
    "Federal Reserve raises interest rates amid rising inflation concerns",
    "Manchester City wins Champions League final in dramatic penalty shootout",
    "UN Security Council convenes emergency session over border tensions",
    "Apple unveils next-generation chips built on 2nm process technology",
    "Amazon reports record quarterly profits driven by cloud services",
]

# ── Load model (once at startup) ──────────────────────────────────────────────
print(f"Loading model from: {MODEL_DIR}")
clf = pipeline(
    "text-classification",
    model=MODEL_DIR,
    tokenizer=MODEL_DIR,
    device=DEVICE,
    return_all_scores=True,
)
print("Model loaded ")


# ── Prediction function ───────────────────────────────────────────────────────
def classify_headline(headline: str):
    """Classify a news headline and return formatted results."""
    if not headline.strip():
        return "⚠️ Please enter a headline.", {}

    scores_list = clf(headline)[0]              # [{label, score}, ...]
    scores_dict = {s["label"]: s["score"] for s in scores_list}
    best_label  = max(scores_dict, key=scores_dict.get)
    confidence  = scores_dict[best_label]

    # ── Build output text ─────────────────────────────────────────────────────
    info       = CATEGORY_INFO.get(best_label, "")
    output_md  = (
        f"##  Predicted Category: **{best_label}**\n\n"
        f"**Confidence:** {confidence:.2%}\n\n"
        f"{info}"
    )

    # Return scores as a labelled dict for the bar chart component
    chart_data = {label: round(score, 4) for label, score in scores_dict.items()}
    return output_md, chart_data


# ── Build Gradio UI ───────────────────────────────────────────────────────────
with gr.Blocks(
    title=" News Topic Classifier",
    theme=gr.themes.Soft(primary_hue="blue"),
) as demo:

    gr.Markdown(
        """
        #  News Topic Classifier — BERT Fine-tuned on AG News
        Enter a news headline and the model will classify it into one of four categories:
        **World**, **Sports**, **Business**, or **Sci/Tech**.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            headline_input = gr.Textbox(
                label="News Headline",
                placeholder="e.g. NASA launches new Mars rover mission ...",
                lines=3,
            )
            classify_btn = gr.Button("🔍 Classify", variant="primary")

        with gr.Column(scale=3):
            result_md    = gr.Markdown(label="Prediction")
            scores_label = gr.Label(label="All Category Scores", num_top_classes=4)

    gr.Examples(
        examples=EXAMPLES,
        inputs=headline_input,
        label=" Try these examples",
    )

    gr.Markdown(
        """
        ---
        **Model:** `bert-base-uncased` fine-tuned on [AG News](https://huggingface.co/datasets/ag_news)  
        **Task:** Multi-class text classification (4 categories)
        """
    )

    # ── Wire events ───────────────────────────────────────────────────────────
    classify_btn.click(
        fn=classify_headline,
        inputs=headline_input,
        outputs=[result_md, scores_label],
    )
    headline_input.submit(
        fn=classify_headline,
        inputs=headline_input,
        outputs=[result_md, scores_label],
    )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share",  action="store_true", help="Create public share link")
    parser.add_argument("--port",   type=int, default=7860)
    parser.add_argument("--server", default="0.0.0.0")
    args = parser.parse_args()

    demo.launch(
        server_name=args.server,
        server_port=args.port,
        share=args.share,
    )
