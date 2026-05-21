import pandas as pd
import re

CONTRACTION_MAP = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot", "can't've": "cannot have",
    "could've": "could have", "couldn't": "could not", "didn't": "did not", "doesn't": "does not",
    "don't": "do not", "hadn't": "had not", "hasn't": "has not", "haven't": "have not",
    "he'd": "he would", "he'll": "he will", "he's": "he is", "how'd": "how did",
    "how'll": "how will", "how's": "how is", "i'd": "i would", "i'll": "i will",
    "i'm": "i am", "i've": "i have", "isn't": "is not", "it'd": "it would",
    "it'll": "it will", "it's": "it is", "let's": "let us", "ma'am": "madam",
    "mayn't": "may not", "might've": "might have", "mightn't": "might not",
    "must've": "must have", "mustn't": "must not", "needn't": "need not",
    "oughtn't": "ought not", "shan't": "shall not", "sha'n't": "shall not",
    "she'd": "she would", "she'll": "she will", "she's": "she is", "should've": "should have",
    "shouldn't": "should not", "that'd": "that would", "that's": "that is",
    "there'd": "there would", "there's": "there is", "they'd": "they would",
    "they'll": "they will", "they're": "they are", "they've": "they have",
    "wasn't": "was not", "we'd": "we would", "we'll": "we will", "we're": "we are",
    "we've": "we have", "weren't": "were not", "what'll": "what will",
    "what're": "what are", "what's": "what is", "what've": "what have",
    "where's": "where is", "who'll": "who will", "who's": "who is",
    "won't": "will not", "wouldn't": "would not", "you'd": "you would",
    "you'll": "you will", "you're": "you are", "you've": "you have"
}


def load_text_dataset(path: str, document_col: str = "article", summary_col: str = "highlights") -> pd.DataFrame:
    """Load a text dataset from CSV or JSON and return only document and summary columns."""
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


def expand_contractions(text: str, mapping: dict = CONTRACTION_MAP) -> str:
    """Expand common English contractions to full text."""
    if not isinstance(text, str):
        return ""
    pattern = re.compile(r"\b(" + "|".join(re.escape(key) for key in mapping.keys()) + r")\b")

    def replace(match):
        return mapping[match.group(0).lower()]

    return pattern.sub(replace, text)


def clean_text(text: str) -> str:
    """Clean text for summarization by normalizing, removing noise, and expanding contractions."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\([^)]*\)', '', text)
    text = re.sub(r'\[[^]]*\]', '', text)
    text = expand_contractions(text)
    text = re.sub(r'[^a-z0-9\s\.,!?]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def preprocess_dataset(df: pd.DataFrame, document_col: str = "document", summary_col: str = "summary") -> pd.DataFrame:
    """Apply cleaning and token analysis to the dataset."""
    df = df.copy()
    df[document_col] = df[document_col].astype(str)
    df[summary_col] = df[summary_col].astype(str)

    df["clean_document"] = df[document_col].apply(clean_text)
    df["clean_summary"] = df[summary_col].apply(clean_text)
    df["token_count"] = df["clean_document"].apply(lambda x: len(re.findall(r"\w+", x)))

    return df


def main():
    # Replace this path with your actual CNN/DailyMail dataset file if needed.
    # path = "cnn_dailymail/train.csv"
    # path = "cnn_dailymail/validation.csv"
    # path = "cnn_dailymail/test.csv"
    path = "cnn_dailymail/train.csv"

    if path is None:
        raise RuntimeError("Please set the path in main() to a valid CNN/DailyMail CSV file.")

    df = load_text_dataset(path, document_col="article", summary_col="highlights")
    df = df.rename(columns={"article": "document", "highlights": "summary"})
    print(f"Loaded CNN/DailyMail dataset from: {path}")

    df = preprocess_dataset(df)

    print("\n--- Preprocessing Complete ---")
    print(df[["clean_document", "token_count"]])


if __name__ == "__main__":
    main()
