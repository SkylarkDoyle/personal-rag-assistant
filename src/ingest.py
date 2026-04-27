from dotenv import load_dotenv
import os

from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

load_dotenv()


# Embedding model
def get_embedding_model():
    """Initialize the embedding model
    
    Returns:
        The embedding model object
    """
    embedding_model = OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        base_url=os.getenv("OPENROUTER_BASE_URL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        check_embedding_ctx_length=False,
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Local Rag Assistant",
        },
    )
    return embedding_model


def load_and_chunk_file(file: Path, chunk_size=1000, chunk_overlap=100):
    """Loads a file document and chunks or splits document

    Args: 
        file: Path to the file to load.
        chunk_size: Maximum size of chunks to return
        chunk_overlap: Overlap in characters between chunks
    
    Returns:
        List of split documents
    """

    pages = []
    # load the file
    if file.suffix == ".pdf":
        pdf_loader = PyPDFLoader(file_path=file)
        pages = pdf_loader.load()

    elif file.suffix in [".txt", ".md"]:
        text_loader = TextLoader(file_path=file, encoding="utf-8")
        pages = text_loader.load()

    # Split to individual documents
    doc_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return doc_splitter.split_documents(pages)


def ingest_to_vector_store(file_path: Path, persist_path: str):
    """Ingest and stores the file chunks into the vector DB
    
    Args:
        file_path: Path to the file to load.
        persist_path: Directory Path to save the vector DB

    Returns:
        Created Vectorstore instance
    """
    # Load the file and retrieves the file chunks
    chunks = load_and_chunk_file(file=file_path)
    # print(f"DEBUG: Found {len(chunks)} chunks. First chunk: {chunks}")

    if not chunks:
        raise ValueError("Document is empty or format not supported.")

    # Save the chunks in chromDB vector database with the target embedding model
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embedding_model(),
        persist_directory=persist_path,
    )

    return vector_store


def load_vector_store(persist_path):
    """Load the vector embedding based on it persist path

    Args:
        persist_path: Directory Path to the stored vectorDB

    Returns: The existing stored vectorDB instance
    """
    return Chroma(
        persist_directory=persist_path, embedding_function=get_embedding_model()
    )
