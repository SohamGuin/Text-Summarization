import os
from typing import Literal

import pandas as pd


CNN_DAILYMAIL_DIR = os.path.join(os.path.dirname(__file__), "cnn_dailymail")


def load_cnn_dailymail_split(
    split: Literal["train", "validation", "test"],
    data_dir: str = CNN_DAILYMAIL_DIR,
    document_col: str = "article",
    summary_col: str = "highlights",
) -> pd.DataFrame:
    """Load one split of the CNN/DailyMail dataset from the local folder."""
    filename = f"{split}.csv"
    path = os.path.join(data_dir, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, usecols=["id", document_col, summary_col])
    df = df.rename(columns={document_col: "document", summary_col: "summary"})
    return df


def load_all_splits(data_dir: str = CNN_DAILYMAIL_DIR) -> dict[str, pd.DataFrame]:
    """Load train, validation, and test splits from the local CNN/DailyMail folder."""
    return {
        "train": load_cnn_dailymail_split("train", data_dir),
        "validation": load_cnn_dailymail_split("validation", data_dir),
        "test": load_cnn_dailymail_split("test", data_dir),
    }


if __name__ == "__main__":
    print("Loading CNN/DailyMail dataset splits from:", CNN_DAILYMAIL_DIR)
    splits = load_all_splits()

    for split_name, df in splits.items():
        print(f"\n=== {split_name.upper()} ===")
        print("Rows:", len(df))
        print(df.head(2).to_string(index=False))
