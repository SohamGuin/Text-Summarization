import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def load_text_dataset(path: str, document_col: str = "article", summary_col: str = "highlights") -> pd.DataFrame:
    """Load a text dataset from CSV or JSON and ensure required columns exist."""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    elif path.lower().endswith(".json"):
        df = pd.read_json(path, lines=True)
    else:
        raise ValueError("Unsupported file format. Use a CSV or JSON file.")

    for col in (document_col, summary_col):
        if col not in df.columns:
            raise KeyError(f"Missing required column: '{col}'")

    return df[[document_col, summary_col]].copy()


def extract_text_features(df: pd.DataFrame, document_col: str = "document", summary_col: str = "summary") -> pd.DataFrame:
    """Add basic statistical features for documents and summaries."""
    df = df.copy()
    df[document_col] = df[document_col].astype(str)
    df[summary_col] = df[summary_col].astype(str)

    df["doc_char_count"] = df[document_col].apply(len)
    df["sum_char_count"] = df[summary_col].apply(len)
    df["doc_word_count"] = df[document_col].apply(lambda text: len(text.split()))
    df["sum_word_count"] = df[summary_col].apply(lambda text: len(text.split()))
    df["compression_ratio"] = df["sum_word_count"] / df["doc_word_count"].replace(0, np.nan)

    return df


def plot_text_statistics(df: pd.DataFrame) -> None:
    """Plot word count and compression ratio distributions."""
    plt.figure(figsize=(12, 5))
    sns.histplot(df["doc_word_count"], color="skyblue", label="Document", kde=True, element="step")
    sns.histplot(df["sum_word_count"], color="salmon", label="Summary", kde=True, element="step")
    plt.title("Distribution of Word Counts: Documents vs. Summaries", fontsize=14, pad=15)
    plt.xlabel("Number of Words", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    sns.boxplot(x=df["compression_ratio"], color="#9b59b6", fliersize=5)
    plt.title("Distribution of Compression Ratios", fontsize=14, pad=15)
    plt.xlabel("Compression Ratio (Summary Words / Document Words)", fontsize=12)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.regplot(data=df, x="doc_word_count", y="sum_word_count", color="teal", marker="o")
    plt.title("Relationship Between Document and Summary Lengths", fontsize=14, pad=15)
    plt.xlabel("Document Word Count", fontsize=12)
    plt.ylabel("Summary Word Count", fontsize=12)
    plt.tight_layout()
    plt.show()


def main():
    # Replace this with the path to your actual dataset file if needed.
    # path = "cnn_dailymail/train.csv"
    # path = "cnn_dailymail/validation.csv"
    # path = "cnn_dailymail/test.csv"
    path = "cnn_dailymail/train.csv"

    if path is None:
        raise RuntimeError("Please set `path` in main() to a valid CNN/DailyMail CSV file.")

    df = load_text_dataset(path, document_col="article", summary_col="highlights")
    df = df.rename(columns={"article": "document", "highlights": "summary"})
    print(f"Loaded CNN/DailyMail dataset from: {path}")

    df = extract_text_features(df)

    print("--- Dataset Sample ---")
    print(df.head(), end="\n\n")

    print("--- Dataset Statistical Summary ---")
    print(df[["doc_word_count", "sum_word_count", "compression_ratio"]].describe(), end="\n\n")

    plot_text_statistics(df)


if __name__ == "__main__":
    main()
