import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "facebook/bart-large-cnn"

tokenizer = None
model = None


def load_bart_model():
    global tokenizer, model

    if tokenizer is None or model is None:
        print("Loading BART model. Please wait...")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME
        )

        model.eval()

        print("BART model loaded successfully.")

    return tokenizer, model


def summarize_with_bart(text):
    if not text or not text.strip():
        return ""

    tokenizer, model = load_bart_model()

    inputs = tokenizer(
        text,
        max_length=1024,
        truncation=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=130,
            min_length=30,
            num_beams=2,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary
