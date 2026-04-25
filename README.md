# 📄 Personal RAG Assistant

A lightweight, local Retrieval-Augmented Generation (RAG) assistant built with **Streamlit** and **ChromaDB**. This tool allows you to upload documents and chat with them using free models via the **OpenRouter** API.

## ✨ Features

- **File Support:** Upload PDF, Markdown (.md), and Text (.txt) files.
- **Page Citations:** Answers include the specific page numbers from your documents.
- **Local Privacy:** Uses a local ChromaDB instance that resets every session.
- **Cost-Efficient:** Configured to use free-tier models on OpenRouter.

## 🛠️ Tech Stack

- **Frontend:** [Streamlit](https://streamlit.io/)
- **Vector Database:** [ChromaDB](https://www.trychroma.com/)
- **Orchestration:** [LangChain](https://www.langchain.com/)
- **LLM/Embeddings:** [OpenRouter](https://openrouter.ai/) (Nvidia Llama-Nemotron Embed & GPT-based chat models)

## 🎓 What You Will Learn

- **RAG from Scratch:** How to architect a complete Retrieval-Augmented Generation system by hand.
- **Multi-Format Ingestion:** Using LangChain Document Loaders to handle PDF, TXT, and Markdown files seamlessly.
- **Chunking Strategy:** Mastering text splitting to balance context preservation with LLM token limits.
- **The "Ghost File" Solution:** Implementing safe file-handling patterns to prevent reading data while it is still being written to disk.
- **Local Vector Storage:** Ingesting document embeddings into a local ChromaDB instance for private, offline retrieval.
- **Manual Context Assembly:** How to retrieve documents from the vector store and manually loop through them to build a refined context string for the LLM.
- **Graceful Error Handling:** Designing fallbacks and catch-blocks to manage API failures and empty search results.
- **Modern LangChain Logic:** Utilizing Prompt Templates and the LCEL `invoke` pattern to orchestrate model interactions.
- **Full-Stack Streamlit:** Building a production-ready UI featuring session state management, chat history, and dynamic file uploads.

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.9+
- An [OpenRouter API Key](https://openrouter.ai/keys)

### 2. Installation

Clone the repository and set up a virtual environment and install dependencies:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Setup

Create a `.env` file in the root directory and add your OpenRouter credentials:

```text
OPENROUTER_API_KEY=your_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=google/gemini-2.0-flash-lite-preview-02-05:free
```

### 4. Run the App

```bash
streamlit run app.py
```

## 📖 Usage

1. Upload a document using the sidebar.
2. Wait for the "Document learned!" success message.
3. Ask questions in the chat input at the bottom.
4. Click **Clear Session** to wipe the local database and start fresh.

## ⚠️ Important Note

This application is designed for **ephemeral sessions**. Every time you clear the session or restart the app, the local vector database is deleted to ensure privacy and a clean state.
