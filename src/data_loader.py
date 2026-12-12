"""Read a CSV or JSON dataset with Pandas."""
from pathlib import Path

import pandas as pd


class DatasetError(Exception):
    """Raised when the dataset is missing or unusable."""


def load_dataset(path) -> pd.DataFrame:
    """Load the file and check that it has 'question' and 'answer' columns."""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Dataset not found: {path}")
    try:
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        elif path.suffix.lower() == ".json":
            frame = pd.read_json(path, dtype=False)
        else:
            raise DatasetError("Only .csv and .json datasets are supported.")
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(f"Could not read {path.name}: {exc}") from exc

    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = {"question", "answer"} - set(frame.columns)
    if missing:
        raise DatasetError(f"Dataset is missing column(s): {', '.join(sorted(missing))}")
    return frame
