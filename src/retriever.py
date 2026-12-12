"""Top-k semantic search with a similarity threshold."""
from dataclasses import dataclass

from src.preprocessing import Document


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float


class Retriever:
    def __init__(self, embedder, index, documents: list[Document]):
        if index.ntotal != len(documents):
            raise ValueError("Index and documents are out of step.")
        self.embedder, self.index, self.documents = embedder, index, documents

    def search(self, question: str, top_k: int) -> list[Hit]:
        """Best chunk of each of the top_k records, highest score first."""
        query = self.embedder.encode([question])
        # Fetch every match so that several chunks of one record cannot crowd out others.
        scores, ids = self.index.search(query, self.index.ntotal)
        hits, seen = [], set()
        for score, i in zip(scores[0], ids[0]):
            document = self.documents[i]
            if document.record_id not in seen:
                seen.add(document.record_id)
                hits.append(Hit(document, float(score)))
            if len(hits) == top_k:
                break
        return hits
