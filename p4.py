import pandas as pd
import torch
from transformers import BartForConditionalGeneration, BartTokenizer


def load_text_dataset(path: str, document_col: str = "article") -> pd.DataFrame:
    """Load a text dataset from CSV or JSON and return the document column."""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    elif path.lower().endswith(".json"):
        df = pd.read_json(path, lines=True)
    else:
        raise ValueError("Unsupported file format. Use a CSV or JSON file.")

    if document_col not in df.columns:
        raise KeyError(f"Missing required column: {document_col}")

    return df[[document_col]].copy()


def get_device() -> str:
    """Return the best available compute device for PyTorch."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def initialize_model(model_name: str = "facebook/bart-large-cnn", device: str = "cpu"):
    """Load BART tokenizer and model onto the selected device."""
    tokenizer = BartTokenizer.from_pretrained(model_name)
    model = BartForConditionalGeneration.from_pretrained(model_name).to(device)
    return tokenizer, model


def generate_abstractive_summary(text: str, tokenizer, model, device: str, max_summary_len: int = 60, min_summary_len: int = 20) -> str:
    """Generate an abstractive summary using BART-large-cnn."""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""

    inputs = tokenizer(
        text,
        max_length=1024,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            num_beams=4,
            min_length=min_summary_len,
            max_length=max_summary_len,
            early_stopping=True
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def main():
    # Replace this path with your actual CNN/DailyMail dataset file
    # path = "cnn_dailymail/train.csv"
    # path = "cnn_dailymail/validation.csv"
    # path = "cnn_dailymail/test.csv"
    path = "cnn_dailymail/train.csv"

    df = load_text_dataset(path, document_col="article")
    df = df.rename(columns={"article": "clean_document"})
    print(f"Loaded CNN/DailyMail dataset from: {path}")

    device = get_device()
    print(f"Using compute device: {device.upper()}")

    tokenizer, model = initialize_model(device=device)
    print("Model and tokenizer loaded.")

    df["generated_abstractive"] = df["clean_document"].apply(
        lambda text: generate_abstractive_summary(text, tokenizer, model, device)
    )

    print("\n=== Abstractive Summarization Results ===")
    for idx, row in df.iterrows():
        print(f"Document {idx + 1}:")
        print(row["clean_document"])
        print("\nGenerated Summary:")
        print(row["generated_abstractive"])
        print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()
