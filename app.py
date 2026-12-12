
import os
import streamlit as st

# --------------------------------------------------
# 1. LOAD GROQ API KEY
# Supports Streamlit Cloud Secrets and local secrets
# --------------------------------------------------

groq_api_key = ""

# First: Streamlit Secrets
try:
    groq_api_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    pass

# Second: Environment variable fallback
if not groq_api_key:
    groq_api_key = os.getenv("GROQ_API_KEY", "")

# Make the key available to the existing project modules
if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key.strip()

# --------------------------------------------------
# 2. IMPORT PROJECT MODULES AFTER LOADING THE KEY
# --------------------------------------------------

from src import config
from src.chatbot import build_chatbot
from src.data_loader import DatasetError
from src.llm import LLMError

st.set_page_config(
    page_title="College FAQ Chatbot",
    page_icon="🎓"
)


# --------------------------------------------------
# 3. BUILD AND CACHE CHATBOT
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading dataset and building the search index...")
def get_chatbot():
    return build_chatbot()


# --------------------------------------------------
# 4. DISPLAY SOURCES
# --------------------------------------------------

def show_sources(sources):
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)} retrieved records)"):
        for hit in sources:
            d = hit.document

            st.markdown(
                f"**Record {d.record_id}** · {d.category} · "
                f"similarity {hit.score:.2f}"
            )

            st.text(f"Q: {d.question}\nA: {d.answer}")


# --------------------------------------------------
# 5. DISPLAY CHAT MESSAGES
# --------------------------------------------------

def show(message):
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"].replace("$", "\\$"))

        show_sources(message.get("sources"))


# --------------------------------------------------
# 6. APPLICATION UI
# --------------------------------------------------

st.title("🎓 College FAQ Chatbot")

st.write(
    "Ask about courses, admissions, fees, hostel, placements and facilities at "
    "Greenfield Institute of Technology (a fictional college used as sample data). "
    "Answers come only from the dataset."
)


# --------------------------------------------------
# 7. CHECK API KEY
# --------------------------------------------------

if not groq_api_key:
    st.error(
        "GROQ_API_KEY is missing. "
        "Please add GROQ_API_KEY to Streamlit Cloud Secrets "
        "or your local .streamlit/secrets.toml file."
    )
    st.stop()


# --------------------------------------------------
# 8. START CHATBOT
# --------------------------------------------------

try:
    bot, report = get_chatbot()

except DatasetError as exc:
    st.error(f"Dataset error: {exc}")
    st.stop()

except Exception as exc:
    st.error(f"Could not start the retrieval system: {exc}")
    st.stop()


# --------------------------------------------------
# 9. CHAT HISTORY
# --------------------------------------------------

st.session_state.setdefault("messages", [])


# --------------------------------------------------
# 10. SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.subheader("Dataset")

    st.write(f"{report['rows_kept']} records in use")

    st.caption(
        f"Removed {report['removed_missing']} incomplete and "
        f"{report['removed_duplicates']} duplicate rows "
        f"from {report['rows_read']}."
    )

    st.caption(
        f"LLM: {config.GROQ_MODEL}  \n"
        f"Top-k: {bot.top_k} · Threshold: {bot.threshold}"
    )

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []


# --------------------------------------------------
# 11. DISPLAY PREVIOUS MESSAGES
# --------------------------------------------------

for message in st.session_state.messages:
    show(message)


# --------------------------------------------------
# 12. USER QUESTION AND GROQ RESPONSE
# --------------------------------------------------

if question := st.chat_input("Type your question", max_chars=500):

    user = {
        "role": "user",
        "content": question
    }

    st.session_state.messages.append(user)
    show(user)

    try:
        with st.spinner("Searching the dataset..."):
            answer = bot.ask(question)

        reply = {
            "role": "assistant",
            "content": answer.text,
            "sources": answer.sources
        }

    except LLMError as exc:
        reply = {
            "role": "assistant",
            "content": str(exc),
            "error": True
        }

    except Exception as exc:
        reply = {
            "role": "assistant",
            "content": f"Retrieval failed: {exc}",
            "error": True
        }

    st.session_state.messages.append(reply)
    show(reply)
