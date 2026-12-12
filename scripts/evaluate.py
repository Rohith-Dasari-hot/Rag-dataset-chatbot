"""Run the test questions and write test_report.md.   python scripts/evaluate.py

Without GROQ_API_KEY, retrieval is still tested, and questions that need the LLM are
marked NOT RUN. Nothing in the report is filled in by hand.
"""
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.chatbot import build_chatbot  # noqa: E402
from src.llm import LLMError  # noqa: E402


def numbers(text):
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*", text)}


def evaluate(bot, case, records, have_key):
    hits = bot.relevant_hits(case["question"])
    wanted = case["record"]
    if wanted:
        retrieved = "Pass" if any(h.document.question == wanted for h in hits) else "Fail"
        expected = records[wanted]
    else:
        retrieved = f"{len(hits)} above threshold" if hits else "Nothing above threshold"
        expected = config.FALLBACK

    if hits and not have_key:
        return expected, retrieved, "NOT RUN (no API key)", "Not checked", "Pending"
    try:
        answer = bot.ask(case["question"])
    except LLMError as exc:
        return expected, retrieved, f"ERROR: {exc}", "Not checked", "Fail"

    if not wanted:
        ok = answer.text == config.FALLBACK
        return expected, retrieved, answer.text, "Yes" if ok else "No", "Pass" if ok else "Fail"
    context = " ".join(h.document.text for h in answer.sources)
    grounded = bool(answer.sources) and numbers(answer.text) <= numbers(context + " " + case["question"])
    complete = all(w.lower() in answer.text.lower() for w in case["must_include"])
    ok = retrieved == "Pass" and grounded and complete
    return (expected, retrieved, answer.text, "Yes" if grounded else "No",
            "Pass" if ok else "Review")


def main():
    cases = json.loads((ROOT / "scripts" / "test_cases.json").read_text(encoding="utf-8"))
    bot, report = build_chatbot()
    records = {d.question: d.answer for d in bot.retriever.documents}
    have_key = bool(os.getenv("GROQ_API_KEY"))
    cell = lambda t: str(t).replace("|", "\\|").replace("\n", " ")

    rows, statuses = [], []
    for i, case in enumerate(cases, 1):
        expected, retrieved, actual, grounded, status = evaluate(bot, case, records, have_key)
        top = bot.retriever.search(case["question"], 1)[0]
        statuses.append(status)
        rows.append("| " + " | ".join(map(cell, [
            i, case["type"], case["question"], expected, actual,
            f"{retrieved} ({top.score:.2f})", grounded, status])) + " |")
        print(f"{i:2} {status:8} {case['question']}")
        if have_key:
            time.sleep(2)  # stay inside free-tier rate limits

    in_data = [c for c in cases if c["record"]]
    found = sum(any(h.document.question == c["record"] for h in bot.relevant_hits(c["question"]))
                for c in in_data)
    summary = ", ".join(f"{s}: {statuses.count(s)}" for s in sorted(set(statuses)))
    note = "" if have_key else (
        "\n**The LLM answers have not been generated yet.** Set `GROQ_API_KEY` in `.env` and run "
        "`python scripts/evaluate.py` to replace this file with the completed report.\n")
    (ROOT / "test_report.md").write_text(f"""# Test Report

- Date: {date.today().isoformat()}
- Embedding model: {Path(config.EMBEDDING_MODEL).name if Path(config.EMBEDDING_MODEL).exists() else config.EMBEDDING_MODEL}
- LLM: {config.GROQ_MODEL if have_key else 'not called'}
- Top-k: {config.TOP_K}, similarity threshold: {config.SIMILARITY_THRESHOLD}
- Records: {report['rows_kept']} used ({report['removed_missing']} incomplete and {report['removed_duplicates']} duplicate rows removed)
{note}
**Retrieval:** the correct record was retrieved for {found} of {len(in_data)} answerable questions.
**Results:** {summary}

| # | Type | Question | Expected answer | Actual answer | Retrieval (top score) | Grounded? | Status |
|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

**How to read this:** "Grounded" means every number in the answer appears in the retrieved
records (or the question), or, for out-of-dataset questions, that the exact fallback was returned.
"Review" means an automatic check did not match; read that answer yourself. These checks are
simple, so read all answers before submitting.
""", encoding="utf-8")


if __name__ == "__main__":
    main()
