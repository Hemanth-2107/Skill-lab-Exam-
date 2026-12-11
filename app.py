"""Streamlit interface for local policy and contract question answering."""

import hashlib
from pathlib import Path
from typing import TypedDict

import streamlit as st

if __package__:
    from .answer import AnswerResult, answer_question
    from .ingest import Chunk, ingest_pdf, load_index
else:
    from answer import AnswerResult, answer_question
    from ingest import Chunk, ingest_pdf, load_index


class ChatEntry(TypedDict):
    """A question and its extractive answer."""

    question: str
    result: AnswerResult


def submit_question() -> None:
    st.session_state["submitted_question"] = st.session_state["question_input"]
    st.session_state["question_input"] = ""


DOCS_DIR = Path(__file__).resolve().parent / "docs"

st.set_page_config(page_title="Policy Q and A", layout="wide")
st.session_state.setdefault("indexed_file", None)
st.session_state.setdefault("file_signature", None)
st.session_state.setdefault("faiss_index", None)
st.session_state.setdefault("chunks", [])
st.session_state.setdefault("chat_history", [])

st.title("Policy Q and A")
document_column, chat_column = st.columns([1, 2])

with document_column.container(border=True):
    st.subheader("Document")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()
        file_name = Path(uploaded_file.name).name
        signature = hashlib.sha256(
            file_name.encode("utf-8") + b"\0" + pdf_bytes
        ).hexdigest()
        if signature != st.session_state.file_signature:
            if Path(file_name).suffix.lower() != ".pdf":
                st.error("Please upload a PDF file.")
                st.stop()
            DOCS_DIR.mkdir(parents=True, exist_ok=True)
            file_path = DOCS_DIR / file_name
            file_path.write_bytes(pdf_bytes)
            with st.spinner("Indexing PDF..."):
                ingest_pdf(file_path)
                faiss_index, chunks = load_index(file_path.stem)
            st.session_state.indexed_file = file_path.name
            st.session_state.file_signature = signature
            st.session_state.faiss_index = faiss_index
            st.session_state.chunks = chunks
            st.session_state.chat_history = []

    if st.session_state.indexed_file:
        with st.container(border=True):
            st.write(st.session_state.indexed_file)
            st.caption("Indexed and ready")

    st.caption("Pages are split into chunks and indexed locally")

with chat_column.container(border=True):
    st.caption("Ask a question")
    chat_history: list[ChatEntry] = st.session_state.chat_history

    if not chat_history:
        st.caption("The answer will appear here with its source")

    for entry in chat_history:
        with st.chat_message("user"):
            st.write(entry["question"])

        result = entry["result"]
        with st.container(border=True):
            st.markdown("**Answer**")
            if result["found"]:
                st.write(result["answer"])
                sources = result.get("sources") or [{
                    "page": result["page"],
                    "text": result["source"],
                }]
                for source in sources:
                    with st.expander(f"Source · page {source['page']}"):
                        st.markdown(f"*{source['text']}*")
            else:
                st.error("Not found in document")
                st.caption(result["reason"])
                with st.container(border=True):
                    st.caption("No source passage retrieved")

    with st.form("question_form", border=False):
        question_column, button_column = st.columns([4, 1])
        with question_column:
            question = st.text_input(
                "Question",
                placeholder="Ask about this document",
                label_visibility="collapsed",
                key="question_input",
            )
        with button_column:
            submitted = st.form_submit_button(
                "Ask",
                disabled=st.session_state.faiss_index is None,
                on_click=submit_question,
                width="stretch",
            )

    if submitted:
        submitted_question = st.session_state.pop("submitted_question", "")
        if not submitted_question.strip():
            st.warning("Enter a question about the document.")
        else:
            with st.spinner("Retrieving answer..."):
                result = answer_question(
                    submitted_question.strip(),
                    st.session_state.faiss_index,
                    st.session_state.chunks,
                )
            st.session_state.chat_history.append({
                "question": submitted_question.strip(),
                "result": result,
            })
            st.rerun()