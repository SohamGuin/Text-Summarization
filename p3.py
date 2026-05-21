import numpy as np
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer


def load_text_dataset(path: str, document_col: str = "article", summary_col: str = "highlights") -> pd.DataFrame:
    """Load a text dataset from CSV or JSON and return the document/summary columns."""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    elif path.lower().endswith(".json"):
        df = pd.read_json(path, lines=True)
    else:
        raise ValueError("Unsupported file format. Use a CSV or JSON file.")

    missing_cols = [col for col in (document_col, summary_col) if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")

    return df[[document_col, summary_col]].copy()


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation heuristics."""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return []

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def extract_summary_tfidf(text: str, num_sentences: int = 2) -> str:
    """Summarize a document by ranking sentences with TF-IDF and selecting top sentences."""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""

    sentences = split_into_sentences(text)
    if len(sentences) <= num_sentences:
        return text

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(sentences)
        sentence_scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
        top_indices = np.argsort(sentence_scores)[-num_sentences:]
        top_indices.sort()
        return " ".join([sentences[i] for i in top_indices])
    except ValueError:
        return " ".join(sentences[:num_sentences])


def main():
    # Replace this with the path to your actual CNN/DailyMail dataset file if needed.
    # path = "cnn_dailymail/train.csv"
    # path = "cnn_dailymail/validation.csv"
    # path = "cnn_dailymail/test.csv"
    path = "cnn_dailymail/train.csv"

    df = load_text_dataset(path, document_col="article", summary_col="highlights")
    df = df.rename(columns={"article": "clean_document", "highlights": "clean_summary"})
    print(f"Loaded CNN/DailyMail dataset from: {path}")

    df["generated_baseline"] = df["clean_document"].apply(lambda x: extract_summary_tfidf(x, num_sentences=2))

    print("\n--- Extractive Summarization Results ---")
    for idx, row in df.iterrows():
        print(f"Document {idx + 1}:")
        print(row["clean_document"])
        print("\nGenerated Baseline Summary:")
        print(row["generated_baseline"])
        print("\nHuman Target Summary:")
        print(row["clean_summary"])
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
