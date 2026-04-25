import gc
import shutil
import os
import tempfile
import streamlit as st
from pathlib import Path
from src.ingest import ingest_to_vector_store
from src.brain import answer_question

st.title("📄 Personal RAG Assistant")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0

# File upload logic
uploaded_file = st.sidebar.file_uploader(
    "Upload a document",
    type=["pdf", "txt", "md"],
    key=f"file_uploader_key_{st.session_state.uploader_version}",
    accept_multiple_files=False,
    max_upload_size=50,
)

if uploaded_file and st.session_state.vector_db is None:
    # Use tempfile.NamedTemporaryFile() to save the file and process it
    with tempfile.NamedTemporaryFile(
        dir=".", suffix=f".{uploaded_file.name.split(".")[-1]}", delete=False
    ) as tmp:
        tmp.write(uploaded_file.getbuffer())
        file_path = Path(tmp.name)
    with st.spinner("Learning your document..."):
        try:
            st.session_state.vector_db = ingest_to_vector_store(file_path, "temp_db")
            st.sidebar.success("Document learned!", icon="✅")
        except Exception as e:
            st.error(f"Failed to process file: {e}")

    os.unlink(file_path)

current_db = st.session_state.vector_db


def reset_app():
    """Function to reset the current session to default"""
    st.session_state.vector_db = None
    st.session_state.uploader_version += 1
    st.session_state.chat_history = []

    gc.collect()

    if os.path.exists("temp_db"):
        try:
            shutil.rmtree("temp_db", ignore_errors=True)
        except Exception as e:
            st.sidebar.error(f"Could not delete Temporary DB: {e}")


#  This displays the chat UI
for message in st.session_state.chat_history:
    with st.chat_message("user"):
        st.markdown(message["q"])
    with st.chat_message("assistant"):
        st.markdown(message["a"])

# text box for user query - interactive chat UI
if query := st.chat_input(
    placeholder="Ask a question about your document", max_chars=500
):
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            ans = None
            if current_db:
                ans = answer_question(query, current_db, top_k=3)
                st.markdown(ans)
            else:
                st.warning("Please upload a document first!")
    if ans:
        st.session_state.chat_history.append({"q": query, "a": ans})

# Button to clear the session
if st.sidebar.button("🗑️ Clear Session"):
    reset_app()
    st.rerun()
