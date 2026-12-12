"""Clean the records and turn them into searchable text documents."""
from dataclasses import dataclass

import pandas as pd

from src.data_loader import DatasetError

MAX_WORDS = 150   # longer answers are split so the embedding model does not truncate them
OVERLAP = 30


@dataclass(frozen=True)
class Document:
    record_id: str    # reference back to the original dataset row
    category: str
    question: str
    answer: str       # full original answer
    text: str         # the text that gets embedded


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows with an empty question or answer, then drop duplicate records."""
    data = frame.copy()
    if "id" not in data.columns:
        data["id"] = range(1, len(data) + 1)
    if "category" not in data.columns:
        data["category"] = ""
    for column in ("id", "category", "question", "answer"):
        data[column] = (data[column].fillna("").astype(str)
                        .str.replace(r"\s+", " ", regex=True).str.strip())

    total = len(data)
    data = data[(data["question"] != "") & (data["answer"] != "")]
    after_missing = len(data)
    # Compare case-insensitively, but keep the original wording of the first copy.
    keys = data[["question", "answer"]].apply(lambda s: s.str.casefold())
    data = data[~keys.duplicated()].reset_index(drop=True)

    if data.empty:
        raise DatasetError("No usable records remain after cleaning.")
    report = {"rows_read": total, "removed_missing": total - after_missing,
              "removed_duplicates": after_missing - len(data), "rows_kept": len(data)}
    return data, report


def _chunks(text: str) -> list[str]:
    words = text.split()
    if len(words) <= MAX_WORDS:
        return [text]
    step = MAX_WORDS - OVERLAP
    return [" ".join(words[i:i + MAX_WORDS]) for i in range(0, len(words) - OVERLAP, step)]


def build_documents(data: pd.DataFrame) -> list[Document]:
    """One document per record, or several when the answer is long."""
    return [
        Document(row.id, row.category, row.question, row.answer,
                 f"Question: {row.question} Answer: {chunk}")
        for row in data.itertuples(index=False)
        for chunk in _chunks(row.answer)
    ]
