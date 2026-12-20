import streamlit as st
from groq import Groq

from src.config import GROQ_API_KEY, GROQ_CHAT_MODEL, TOP_K
from src.vector_store import VectorStore

st.set_page_config(
    page_title="Moroccan Real Estate RAG Assistant",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 Moroccan Real Estate RAG Assistant")
st.caption(
    "Powered by Qdrant Cloud Inference (`all-minilm-l6-v2`) & Groq (`llama-3.3-70b-versatile`) • "
    "Data: ANCFCC / Bank Al-Maghrib `REPI_T1_2026.pdf` + Avito Listings"
)


@st.cache_resource
def get_vector_store() -> VectorStore:
    return VectorStore()


@st.cache_resource
def get_groq_client() -> Groq | None:
    if not GROQ_API_KEY:
        return None
    return Groq(api_key=GROQ_API_KEY)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        meta = f"Source: {c['source']} | Type: {c['source_type']} | City: {c['city']}"
        if c.get("page_number"):
            meta += f" | Page/Ref: {c['page_number']}"
        context_blocks.append(f"[{i}] ({meta})\n{c['text']}")

    context_text = "\n\n".join(context_blocks)
    system_prompt = (
        "You are an expert Moroccan real estate assistant.\n"
        "Answer the user's question strictly using the retrieved context.\n"
        "Important rules:\n"
        "- All property prices from Avito/Market Summary represent the TOTAL sale price "
        "of the WHOLE property in MAD (not price per square meter).\n"
        "- Cite the source (e.g., REPI_T1_2026.pdf or Market Summary / Avito Listings) inline.\n"
        "- If the context does not contain enough information, state that clearly."
    )
    user_prompt = f"CONTEXT:\n{context_text}\n\nQUESTION:\n{question}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# Sidebar controls
with st.sidebar:
    st.header("Search Filters")
    selected_city = st.selectbox(
        "Filter by City",
        options=[
            "All",
            "National",
            "Casablanca",
            "Rabat",
            "Marrakech",
            "Tangier",
            "Agadir",
            "Fes",
            "Meknes",
            "Kenitra",
            "El Jadida",
            "Oujda",
            "Martil",
        ],
        index=0,
    )
    top_k = st.slider("Retrieved chunks (Top-K)", min_value=3, max_value=10, value=TOP_K)
    st.divider()
    st.markdown(
        "**Collection:** `pdf-rag`  \n"
        "**Total indexed:** 919 chunks  \n"
        "- 15 Official PDF chunks  \n"
        "- 404 Neighborhood benchmarks  \n"
        "- 500 Property listings"
    )

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Retrieved Sources"):
                for s in msg["sources"]:
                    st.markdown(
                        f"- **{s['source']}** (`{s['source_type']}` • {s['city']}, {s['neighborhood']} • "
                        f"Page/Ref: `{s['page_number']}` • Score: `{s['score']:.3f}`)\n"
                        f"  > {s['text']}"
                    )

# Chat input
if prompt := st.chat_input("Ask about property prices or Q1 2026 market trends..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching Qdrant Cloud..."):
            store = get_vector_store()
            retrieved = store.search(
                query=prompt,
                limit=top_k,
                city=selected_city,
            )

        groq_client = get_groq_client()
        if not retrieved:
            answer = f"No matching records found for city filter **{selected_city}**. Try switching the filter to **All**."
        elif not groq_client:
            answer = "Retrieved chunks successfully, but `GROQ_API_KEY` is missing in `.env`."
        else:
            with st.spinner("Generating answer with Groq..."):
                completion = groq_client.chat.completions.create(
                    model=GROQ_CHAT_MODEL,
                    messages=build_messages(prompt, retrieved),
                    temperature=0.2,
                )
                answer = completion.choices[0].message.content or "No answer generated."

        st.markdown(answer)
        if retrieved:
            with st.expander("View Retrieved Sources"):
                for s in retrieved:
                    st.markdown(
                        f"- **{s['source']}** (`{s['source_type']}` • {s['city']}, {s['neighborhood']} • "
                        f"Page/Ref: `{s['page_number']}` • Score: `{s['score']:.3f}`)\n"
                        f"  > {s['text']}"
                    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": retrieved}
    )
