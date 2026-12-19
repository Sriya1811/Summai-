import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords

def preprocess_text(text):
    if not text or not text.strip():
        return []

    sentences = sent_tokenize(text)
    stop_words = set(stopwords.words("english"))

    cleaned_sentences = []

    for sentence in sentences:
        words = sentence.lower().split()
        filtered_words = [
            word for word in words
            if word.isalpha() and word not in stop_words
        ]
        cleaned_sentences.append(" ".join(filtered_words))

    return sentences, cleaned_sentences
