"""Offline unit tests (no model download, no API key).   python -m pytest"""
from types import SimpleNamespace

import numpy as np
import pytest

from src import config
from src.chatbot import Chatbot
from src.data_loader import DatasetError, load_dataset
from src.llm import GroqLLM, LLMError, build_messages
from src.preprocessing import build_documents, clean_dataset
from src.retriever import Retriever
from src.vector_store import load_or_build

WORDS = ["course", "hostel", "fee", "weather"]


class FakeEmbedder:
    """Bag of words over a tiny vocabulary: predictable similarity for tests."""
    model_name = "fake"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        v = np.array([[t.lower().count(w) for w in WORDS] + [0.01] for t in texts], dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate(self, question, hits):
        self.calls += 1
        return self.reply


def write(tmp_path, text, name="d.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def make_bot(tmp_path, reply):
    path = write(tmp_path, "question,answer\nWhich course?,B.Tech course\nIs there a hostel?,Yes hostel\n")
    docs = build_documents(clean_dataset(load_dataset(path))[0])
    embedder = FakeEmbedder()
    index = load_or_build(embedder, [d.text for d in docs], tmp_path / "idx")
    llm = FakeLLM(reply)
    return Chatbot(Retriever(embedder, index, docs), lambda: llm, top_k=2, threshold=0.5), llm


def test_cleaning_removes_missing_and_duplicates(tmp_path):
    path = write(tmp_path, "Question,Answer\nA?,x\n a? ,X\nB?,\n,y\n")
    data, report = clean_dataset(load_dataset(path))
    assert len(data) == 1
    assert (report["removed_missing"], report["removed_duplicates"]) == (2, 1)


def test_json_dataset_loads(tmp_path):
    path = write(tmp_path, '[{"question": "A?", "answer": "x"}, {"question": "B?", "answer": null}]', "d.json")
    assert len(clean_dataset(load_dataset(path))[0]) == 1


@pytest.mark.parametrize("text", ["", "name,value\n1,2\n"])
def test_bad_dataset_is_rejected(tmp_path, text):
    with pytest.raises(DatasetError):
        load_dataset(write(tmp_path, text))


def test_long_answers_are_chunked_and_deduplicated_in_results(tmp_path):
    path = write(tmp_path, f"question,answer\nCourse?,{'course ' * 400}\nHostel?,hostel\n")
    docs = build_documents(clean_dataset(load_dataset(path))[0])
    assert len(docs) > 2
    embedder = FakeEmbedder()
    index = load_or_build(embedder, [d.text for d in docs], tmp_path / "idx")
    hits = Retriever(embedder, index, docs).search("course", 2)
    assert [h.document.record_id for h in hits] == ["1", "2"]


def test_index_is_reused_and_rebuilt_when_data_changes(tmp_path):
    embedder = FakeEmbedder()
    load_or_build(embedder, ["course"], tmp_path)
    load_or_build(embedder, ["course"], tmp_path)
    assert embedder.calls == 1
    load_or_build(embedder, ["hostel"], tmp_path)
    assert embedder.calls == 2


def test_irrelevant_question_is_refused_without_calling_llm(tmp_path):
    bot, llm = make_bot(tmp_path, "should not appear")
    answer = bot.ask("weather")
    assert answer.text == config.FALLBACK and llm.calls == 0 and not answer.sources


def test_relevant_question_returns_answer_with_sources(tmp_path):
    bot, _ = make_bot(tmp_path, "Yes, there is a hostel.")
    answer = bot.ask("hostel?")
    assert answer.text == "Yes, there is a hostel." and answer.sources


def test_llm_refusal_is_normalised_to_exact_wording(tmp_path):
    bot, _ = make_bot(tmp_path, '"I could not find this information in the provided dataset"')
    answer = bot.ask("hostel fee")
    assert answer.text == config.FALLBACK and not answer.sources


def test_blank_question(tmp_path):
    bot, llm = make_bot(tmp_path, "x")
    assert bot.ask("   ").text == config.FALLBACK and llm.calls == 0


def test_prompt_contains_required_instruction():
    system = build_messages("q", [])[0]["content"]
    assert "Answer using only the retrieved context." in system
    assert config.FALLBACK in system and "Do not invent facts." in system


def client_returning(content=None, error=None):
    def create(**kwargs):
        if error:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_missing_key_and_api_failures_give_readable_errors():
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        GroqLLM("", "m")
    error = Exception("boom")
    error.status_code = 429
    with pytest.raises(LLMError, match="rate limit"):
        GroqLLM("k", "m", client_returning(error=error)).generate("q", [])
    with pytest.raises(LLMError, match="empty"):
        GroqLLM("k", "m", client_returning(content="")).generate("q", [])
