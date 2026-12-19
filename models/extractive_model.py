import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.text_preprocessing import preprocess_text


def summarize_text(text, num_sentences=3):
    """
    Generate an extractive summary using the TextRank algorithm.
    """

    if not text or not text.strip():
        return ""

    sentences, cleaned_sentences = preprocess_text(text)

    if not sentences:
        return ""

    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    # Convert sentences into TF-IDF vectors
    try:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(cleaned_sentences)
    except ValueError:
        return " ".join(sentences[:num_sentences])

    # Calculate sentence similarity
    similarity_matrix = cosine_similarity(tfidf_matrix)

    # Build a weighted sentence graph
    graph = nx.from_numpy_array(similarity_matrix)

    # Apply PageRank to rank sentence importance
    scores = nx.pagerank(graph, weight="weight")

    # Select the highest-ranked sentences
    ranked_sentences = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    selected_indices = sorted(
        index for index, score in ranked_sentences[:num_sentences]
    )

    # Preserve the original sentence order
    summary = " ".join(sentences[index] for index in selected_indices)

    return summary
