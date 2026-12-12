import os
import streamlit as st

from src import config
from src.chatbot import build_chatbot
from src.data_loader import DatasetError
from src.llm import LLMError

st.set_page_config(page_title="College FAQ Chatbot", page_icon="🎓")


@st.cache_resource(show_spinner="Loading dataset and building the search index...")
def get_chatbot():
    return build_chatbot()  # cached: embeddings are not regenerated per question


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} retrieved records)"):
        for hit in sources:
            d = hit.document
            st.markdown(f"**Record {d.record_id}** · {d.category} · similarity {hit.score:.2f}")
            st.text(f"Q: {d.question}\nA: {d.answer}")


def show(message):
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"].replace("$", "\\$"))
        show_sources(message.get("sources"))


st.title("🎓 College FAQ Chatbot")
st.write("Ask about courses, admissions, fees, hostel, placements and facilities at "
         "Greenfield Institute of Technology (a fictional college used as sample data). "
         "Answers come only from the dataset.")

try:
    bot, report = get_chatbot()
except DatasetError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Could not start the retrieval system: {exc}")
    st.stop()

st.session_state.setdefault("messages", [])

with st.sidebar:
    st.subheader("Dataset")
    st.write(f"{report['rows_kept']} records in use")
    st.caption(f"Removed {report['removed_missing']} incomplete and "
               f"{report['removed_duplicates']} duplicate rows from {report['rows_read']}.")
    st.caption(f"LLM: {config.GROQ_MODEL}  \nTop-k: {bot.top_k} · Threshold: {bot.threshold}")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []

if not os.getenv("GROQ_API_KEY"):
    st.warning("GROQ_API_KEY is not set, so answers cannot be generated. "
               "Copy .env.example to .env, add your key and restart.")

for message in st.session_state.messages:
    show(message)

if question := st.chat_input("Type your question", max_chars=500):
    user = {"role": "user", "content": question}
    st.session_state.messages.append(user)
    show(user)
    try:
        with st.spinner("Searching the dataset..."):
            answer = bot.ask(question)
        reply = {"role": "assistant", "content": answer.text, "sources": answer.sources}
    except LLMError as exc:
        reply = {"role": "assistant", "content": str(exc), "error": True}
    except Exception as exc:
        reply = {"role": "assistant", "content": f"Retrieval failed: {exc}", "error": True}
    st.session_state.messages.append(reply)
    show(reply)
