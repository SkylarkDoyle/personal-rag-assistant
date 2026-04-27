import os
from dotenv import load_dotenv
import openai
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


def get_chat_model():
    """Initialize the ChatOpenAI model pointing to Openrouter
    
    Returns:
        The chat model object
    """
    chat_model = ChatOpenAI(
        base_url=os.getenv("OPENROUTER_BASE_URL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model=os.getenv("OPENROUTER_MODEL"),
    )
    return chat_model


def answer_question(query, db, top_k):
    """Retrieves related docs based on query and returns related content
    
    Args:
        query: The user text prompt or query
        db: The injected VectorDB
        top_k: The number of results to be return

    Returns:
        The LLM response or content
    """
    try:
        # This triggers an emebedding request to openrouter
        relevant_docs = db.similarity_search(query, k=top_k)
        if not relevant_docs:
            return "I couldn't find any information about that in the documents you uploaded."

        # Build context
        context_text = ""
        for doc in relevant_docs:
            page = doc.metadata.get("page", 0) + 1
            context_text += f"\n---\nSource (Page {page}): {doc.page_content}"
        # This triggers a chat request to Openrouter
        llm = get_chat_model()
        full_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Answer the question using the provided context. Always cite the Page Number for each piece of information you provide. If the answer is not there, say you don't know."),
                ("human", "CONTEXT:\n{context}\n\nQUESTION:{question}"),
            ]
        )
        chain = full_prompt | llm

        response = chain.invoke({"context": context_text, "question": query})
        return response.content
    except (openai.APIConnectionError, openai.APITimeoutError):
        return "Network error: Unable to reach OpenRouter. Please try again"
