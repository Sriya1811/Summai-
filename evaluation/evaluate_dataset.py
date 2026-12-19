import sys
import csv
from pathlib import Path
from statistics import mean

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.extractive_model import summarize_text
from models.bart_model import summarize_with_bart
from evaluation.rouge_evaluation import evaluate_summary

print("Loading 5 CNN/DailyMail test articles...")
dataset = load_dataset(
    "cnn_dailymail",
    "3.0.0",
    split="test[:20]"
)

all_scores = {
    "TextRank": {"rouge1": [], "rouge2": [], "rougeL": []},
    "BART": {"rouge1": [], "rouge2": [], "rougeL": []}
}

for index, example in enumerate(dataset, start=1):
    article = example["article"]
    reference = example["highlights"]

    print(f"\nEvaluating article {index}/{len(dataset)}...")

    textrank_summary = summarize_text(article, num_sentences=3)
    bart_summary = summarize_with_bart(article)

    summaries = {
        "TextRank": textrank_summary,
        "BART": bart_summary
    }

    for model_name, generated_summary in summaries.items():
        scores = evaluate_summary(reference, generated_summary)

        for metric in ["rouge1", "rouge2", "rougeL"]:
            all_scores[model_name][metric].append(
                scores[metric]["f1"]
            )

        print(f"{model_name} evaluation completed.")

output_file = PROJECT_ROOT / "evaluation" / "multi_article_rouge_results.csv"

with output_file.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Model",
        "Articles Evaluated",
        "ROUGE-1 F1",
        "ROUGE-2 F1",
        "ROUGE-L F1"
    ])

    for model_name, metrics in all_scores.items():
        writer.writerow([
            model_name,
            len(dataset),
            round(mean(metrics["rouge1"]), 4),
            round(mean(metrics["rouge2"]), 4),
            round(mean(metrics["rougeL"]), 4)
        ])

print("\nMulti-article evaluation completed!")
print(f"Results saved to: {output_file}")

for model_name, metrics in all_scores.items():
    print(f"\n{model_name}:")
    for metric, values in metrics.items():
        print(f"  {metric.upper()} F1: {mean(values):.4f}")
