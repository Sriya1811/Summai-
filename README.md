
# SummAI – Business Summarization

An AI-powered text summarization application that generates concise summaries using TextRank (Extractive) and BART (Abstractive) models.

## Live Demo

🚀 **Try SummAI:**  
https://huggingface.co/spaces/Hyndhavichakka/summ-ai-business-summarizer

## Project Overview

SummAI is designed to simplify lengthy business articles, reports, and other text by converting them into shorter, meaningful summaries.

It provides two summarization approaches:

- **TextRank:** Extracts the most important sentences from the input text using sentence similarity and PageRank.
- **BART:** Generates fluent, concise summaries using the pretrained `facebook/bart-large-cnn` model.

## Features

- Extractive and abstractive summarization.
- User-selectable summarization methods.
- Interactive Gradio interface.
- ROUGE-based model evaluation.
- Public cloud deployment using Hugging Face Spaces and ZeroGPU.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Extractive Summarization | TextRank, TF-IDF, PageRank |
| Abstractive Summarization | BART |
| Deep Learning | PyTorch, Transformers |
| Machine Learning | Scikit-learn |
| Graph Processing | NetworkX |
| Evaluation | ROUGE-1, ROUGE-2, ROUGE-L |
| Interface | Flask (original application), Gradio (deployed version) |
| Deployment | Hugging Face Spaces, ZeroGPU |

## Model Evaluation

The models were evaluated using 20 articles from the CNN/DailyMail test dataset.

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---:|---:|---:|
| TextRank | 0.2756 | 0.0938 | 0.1825 |
| BART | 0.3938 | 0.1860 | 0.3121 |

BART achieved higher average ROUGE F1 scores across all three metrics in this evaluation.

"Note: These are preliminary results from a 20-article general-news sample, not a definitive evaluation of business-domain performance."

## Project Structure

```text
SummAI/
├── app.py
├── requirements.txt
├── models/
│   ├── extractive_model.py
│   └── bart_model.py
├── utils/
│   └── text_preprocessing.py
├── templates/
│   ├── index.html
│   └── evaluation.html
├── static/
│   └── css/
│       └── style.css
└── evaluation/
    ├── rouge_evaluation.py
    ├── compare_models.py
    ├── evaluate_dataset.py
    ├── reference_summary.txt
    ├── rouge_results.csv
    └── multi_article_rouge_results.csv
```

## Installation and Local Setup

1. Clone the repository:

```bash
git clone https://github.com/Sriya1811/Summai-.git
cd Summai-
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run the Flask application:

```bash
python app.py
```

6. Open the application:

```text
http://127.0.0.1:5000/
```

## Deployment

The deployed Gradio application runs on Hugging Face Spaces using ZeroGPU for BART inference.

**Live Application:**  
https://huggingface.co/spaces/Hyndhavichakka/summ-ai-business-summarizer

## Future Enhancements

- Improve summarization quality for business-specific documents.
- Support PDF and document uploads.
- Add multilingual summarization.
- Improve evaluation using a larger business-domain dataset.

## Author

"Hyndhavi Chakka"

- GitHub: https://github.com/Sriya1811
