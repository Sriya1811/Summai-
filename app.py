import csv
from pathlib import Path

from flask import Flask, render_template, request
from models.extractive_model import summarize_text
from models.bart_model import summarize_with_bart

app = Flask(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent


def load_evaluation_results():
    csv_path = PROJECT_ROOT / "evaluation" / "multi_article_rouge_results.csv"

    if not csv_path.exists():
        return []

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@app.route("/", methods=["GET", "POST"])
def index():
    summary = ""
    original_text = ""
    error = ""
    method = "textrank"

    if request.method == "POST":
        original_text = request.form.get("article", "").strip()
        method = request.form.get("method", "textrank")

        if not original_text:
            error = "Please enter some text to summarize."
        else:
            try:
                if method == "bart":
                    summary = summarize_with_bart(original_text)
                else:
                    summary = summarize_text(original_text, num_sentences=3)
            except Exception as e:
                error = f"Summarization failed: {e}"

    results = load_evaluation_results()

    return render_template(
        "index.html",
        summary=summary,
        original_text=original_text,
        error=error,
        method=method,
        results=results
    )


@app.route("/evaluation")
def evaluation():
    results = load_evaluation_results()
    return render_template("evaluation.html", results=results)


if __name__ == "__main__":
    app.run(debug=True)

