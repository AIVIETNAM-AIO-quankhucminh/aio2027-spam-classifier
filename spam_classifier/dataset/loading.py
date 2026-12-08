import json
import pandas as pd
from datasets import load_dataset
from .email_message import Email
from pathlib import Path

ENRON_DATA_PATH = "data/raw/enron_spam_data.csv"
SPAMASSASSIN_DATASET_NAME = "talby/spamassassin"

def load_emails_from_csv(path: str) -> list[Email]:
    # Load emails from a CSV file and return a list of Email objects.
    df = pd.read_csv(path)
    # Convert NaN values to None for consistency
    df = df.astype(object).where(df.notna(), None)
    # Create Email objects from the DataFrame rows
    emails = [
        Email(subject=row["Subject"] or "", message=row["Message"] or "", is_spam=row["Spam/Ham"] == "spam", date=row.get("Date") or "", id=row.get("Message ID") or 0)
        for row in df.to_dict("records")
    ]

    return deduplicate_emails(emails)

def load_emails_from_enron() -> list[Email]:
    if not Path(ENRON_DATA_PATH).is_file():
        raise FileNotFoundError(
            "Email CSV not found. Download and extract the Enron-Spam CSV to "
            "data/raw/enron_spam_data.csv, as described in README.md."
        )
    return load_emails_from_csv(ENRON_DATA_PATH)

def load_emails_from_spamassasin_dataset() -> list[Email]:

    dataset = load_dataset(SPAMASSASSIN_DATASET_NAME, revision="refs/convert/parquet", data_dir="text")["train"]
    # label is a ClassLabel with names ["spam", "ham"], so 0 means spam; resolve by name, not number
    spam_label = dataset.features["label"].str2int("spam")
    # Each "text" is a JSON-encoded string holding only the email body (no subject or date)
    emails = [
        Email(message=json.loads(row["text"]), is_spam=row["label"] == spam_label, id=i)
        for i, row in enumerate(dataset)
    ]

    return deduplicate_emails(emails)

def deduplicate_emails(emails: list[Email]) -> list[Email]:
    """Deduplicate emails based on subject and message, keeping the first occurrence."""
    seen = set()
    unique_emails = []
    for email in emails:
        identifier = email.get_text()  # Use the combined subject and message as the identifier
        if identifier not in seen:
            seen.add(identifier)
            unique_emails.append(email)
    return unique_emails

def split_emails(emails: list[Email], test_ratio: float = 0.2, seed: int = 42) -> tuple[list[Email], list[Email]]:
    """Shuffle with the seed, then return (train_emails, test_emails).

    The same seed always gives the same split.
    """
    # Create a DataFrame from the list of Email objects
    df = pd.DataFrame({"is_spam": [e.is_spam for e in emails]})
    # Shuffle the DataFrame and split it into training and testing sets
    train_idx = (df.groupby("is_spam",group_keys=False)
                .sample(frac=1 - test_ratio, random_state=seed)
                .sample(frac=1, random_state=seed) # Shuffle again to ensure randomness
                .index
                )
    # Convert the indices back to lists of Email objects
    train_emails = [emails[i] for i in train_idx]
    test_emails = [emails[i] for i in df.index if i not in train_idx]
    return train_emails, test_emails
    

