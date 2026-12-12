"""FAISS index that is saved to disk and rebuilt only when the data or model changes."""
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np


def fingerprint(model_name: str, texts: list[str]) -> str:
    payload = json.dumps([model_name, texts], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_index(vectors: np.ndarray) -> faiss.Index:
    """Exact inner-product search over normalised vectors (cosine similarity)."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def load_or_build(embedder, texts: list[str], index_dir) -> faiss.Index:
    index_dir = Path(index_dir)
    index_file, meta_file = index_dir / "faq.faiss", index_dir / "meta.json"
    key = fingerprint(embedder.model_name, texts)

    if index_file.is_file() and meta_file.is_file():
        try:
            if json.loads(meta_file.read_text())["fingerprint"] == key:
                # serialise/deserialise through Python so non-ASCII paths work on Windows
                return faiss.deserialize_index(np.frombuffer(index_file.read_bytes(), dtype="uint8"))
        except Exception:
            pass  # damaged cache: rebuild below

    index = build_index(embedder.encode(texts))
    try:
        index_dir.mkdir(parents=True, exist_ok=True)
        index_file.write_bytes(faiss.serialize_index(index).tobytes())
        meta_file.write_text(json.dumps({"fingerprint": key}))
    except OSError:
        pass  # a read-only folder only costs us the cache
    return index
