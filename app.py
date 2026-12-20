import streamlit as st
from src.retriever import generate_answer

st.set_page_config(
    page_title="Invest Telangana RAG Copilot",
    page_icon="📊",
    layout="wide",
)

# Distinct clean slate-blue & white theme
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F7FB;
        color: #1A2B49;
    }
    .stButton > button {
        background-color: #1E3A8A;
        color: #FFFFFF;
        border-radius: 6px;
        border: none;
        padding: 0.5rem 1.25rem;
        font-weight: 600;
    }
    .stButton > button:hover {
        background-color: #1D4ED8;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About This Copilot")
    st.write(
        "Hybrid RAG system powered by **FAISS (60%)** + **BM25 (40%)**, "
        "HuggingFace `all-MiniLM-L6-v2`, and Groq `openai/gpt-oss-20b`."
    )
    st.markdown("---")
    st.subheader("Quick Sample Prompts")
    samples = [
        "What are Telangana's economic targets for 2034 and 2047?",
        "Explain the CURE, PURE, and RARE growth framework.",
        "What was the total investment commitment at the summit?",
        "What was the weather in Hyderabad during the summit?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["preset_q"] = s

st.title("Invest Telangana 2026 — RAG Copilot")
st.caption("Ask policy, sector, or investment questions grounded in the official summit report.")

default_q = st.session_state.pop("preset_q", "")
question = st.text_input(
    "Enter your query:",
    value=default_q,
    placeholder="e.g., How many MoUs were signed in Aerospace & Defence?",
)

if st.button("Search Report") and question.strip():
    with st.spinner("Retrieving context and generating answer..."):
        try:
            answer, docs = generate_answer(question.strip())
            st.subheader("Response")
            st.write(answer)

            with st.expander("Inspect Retrieved Source Chunks"):
                for i, doc in enumerate(docs, 1):
                    page_num = doc.metadata.get("page", "N/A")
                    page_display = page_num + 1 if isinstance(page_num, int) else page_num
                    chunk_id = doc.metadata.get("chunk_id", "N/A")
                    st.markdown(f"**Source {i} — Page {page_display} (Chunk {chunk_id})**")
                    st.write(doc.page_content)
                    st.markdown("---")
        except Exception as e:
            st.error(f"Error: {e}")