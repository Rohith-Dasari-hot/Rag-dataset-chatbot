"""The RAG pipeline: retrieve, check relevance, generate, ground."""
import os
import re
from dataclasses import dataclass, field

from src import config
from src.data_loader import load_dataset
from src.llm import GroqLLM
from src.preprocessing import build_documents, clean_dataset
from src.retriever import Hit, Retriever

MAX_QUESTION_CHARS = 500


@dataclass
class Answer:
    text: str
    sources: list[Hit] = field(default_factory=list)  # filled only for real answers
    used_llm: bool = False


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class Chatbot:
    def __init__(self, retriever, llm_factory, top_k=config.TOP_K,
                 threshold=config.SIMILARITY_THRESHOLD):
        self.retriever, self.llm_factory = retriever, llm_factory
        self.top_k, self.threshold = top_k, threshold
        self._llm = None

    def relevant_hits(self, question: str) -> list[Hit]:
        return [h for h in self.retriever.search(question, self.top_k) if h.score >= self.threshold]

    def ask(self, question: str) -> Answer:
        question = " ".join((question or "").split())[:MAX_QUESTION_CHARS]
        if not question:
            return Answer(config.FALLBACK)
        hits = self.relevant_hits(question)
        if not hits:  # nothing relevant: refuse without calling the LLM
            return Answer(config.FALLBACK)
        if self._llm is None:
            self._llm = self.llm_factory()
        text = self._llm.generate(question, hits)
        if _normalise(config.FALLBACK) in _normalise(text):
            return Answer(config.FALLBACK, used_llm=True)  # always the exact required wording
        return Answer(text, sources=hits, used_llm=True)


def build_chatbot(embedder=None) -> tuple[Chatbot, dict]:
    """Wire everything together. Returns the chatbot and the cleaning report."""
    from src.embeddings import Embedder
    from src.vector_store import load_or_build

    data, report = clean_dataset(load_dataset(config.DATA_PATH))
    documents = build_documents(data)
    embedder = embedder or Embedder(config.EMBEDDING_MODEL)
    index = load_or_build(embedder, [d.text for d in documents], config.INDEX_DIR)
    retriever = Retriever(embedder, index, documents)

    def llm_factory():
        return GroqLLM(os.getenv("GROQ_API_KEY", ""), config.GROQ_MODEL)

    return Chatbot(retriever, llm_factory), report
