from rouge_score import rouge_scorer


def evaluate_summary(reference_summary, generated_summary):
    if not reference_summary.strip() or not generated_summary.strip():
        raise ValueError("Both reference and generated summaries are required.")

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    scores = scorer.score(reference_summary, generated_summary)

    results = {}

    for metric, score in scores.items():
        results[metric] = {
            "precision": round(score.precision, 4),
            "recall": round(score.recall, 4),
            "f1": round(score.fmeasure, 4)
        }

    return results
