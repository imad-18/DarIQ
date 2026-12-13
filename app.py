import streamlit as st
from google import genai

from src.config import CHAT_MODEL, GEMINI_API_KEY, TOP_K, validate_ingest_config
from src.vector_store import VectorStore


st.set_page_config(page_title="PDF RAG Assistant", page_icon=":books:")
st.title("PDF RAG Assistant")

try:
    validate_ingest_config()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the book")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        store = VectorStore()
        matches = store.search(question, limit=TOP_K)
        context = "\n\n".join(
            f"[Page {match['page_number']}]\n{match['text']}" for match in matches
        )

        prompt = (
            "Answer the question using only the provided context. "
            "Cite every factual claim with the page number in [Page X] format. "
            "If the context does not contain the answer, say that it is not "
            "covered in the provided book excerpts.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )

        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
        answer = response.text
    except Exception as exc:
        answer = f"I could not answer the question: {exc}"

    with st.chat_message("assistant"):
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
