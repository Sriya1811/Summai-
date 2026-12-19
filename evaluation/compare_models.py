import sys
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.extractive_model import summarize_text
from models.bart_model import summarize_with_bart
from evaluation.rouge_evaluation import evaluate_summary

article = """
TechNova Technologies reported a 24% increase in annual revenue,
reaching $480 million compared with $387 million in the previous
financial year. The company's growth was driven by increased demand
for cloud computing services, artificial intelligence solutions,
and enterprise software. Its customer base expanded by 18%, with
significant growth in international markets.

The company announced plans to invest $75 million in research and
development over the next two years. The investment will focus on
generative AI, cybersecurity, and automation technologies.
Management also plans to expand its operations into Southeast Asian
markets and recruit approximately 1,200 employees.

Despite strong revenue growth, the company faces challenges from
rising operational costs and increasing competition. Executives
stated that improving operational efficiency and strengthening
customer relationships will remain key priorities in the coming
financial year.
"""

reference = (
    PROJECT_ROOT / "evaluation" / "reference_summary.txt"
).read_text(encoding="utf-8")

textrank_summary = summarize_text(article, num_sentences=3)
bart_summary = summarize_with_bart(article)

models = {
    "TextRank": textrank_summary,
    "BART": bart_summary
}

output_file = PROJECT_ROOT / "evaluation" / "rouge_results.csv"

with output_file.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Model",
        "ROUGE-1 F1",
        "ROUGE-2 F1",
        "ROUGE-L F1"
    ])

    for model_name, summary in models.items():
        scores = evaluate_summary(reference, summary)

        writer.writerow([
            model_name,
            scores["rouge1"]["f1"],
            scores["rouge2"]["f1"],
            scores["rougeL"]["f1"]
        ])

print("Evaluation completed.")
print(f"Results saved to: {output_file}")
