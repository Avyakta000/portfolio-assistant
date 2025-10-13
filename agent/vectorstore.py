"""Pinecone vector store client for document retrieval."""

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
import os


def get_pinecone_index():
    """Initialize and return Pinecone index."""
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME", "portfolio-assistant")

    pc = Pinecone(api_key=api_key)

    # Create index if it doesn't exist
    existing_indexes = [index.name for index in pc.list_indexes()]
    if index_name not in existing_indexes:
        pc.create_index(
            name=index_name,
            dimension=1536,  # OpenAI text-embedding-3-small
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    return index_name


def search_documents(query: str, k: int = 5) -> list[dict]:
    """
    Search for relevant documents in Pinecone.

    Args:
        query: Search query
        k: Number of results to return

    Returns:
        List of documents with content, metadata, and score
    """
    try:
        index_name = get_pinecone_index()
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)

        results = vectorstore.similarity_search_with_score(query=query, k=k)

        return [
            {"content": doc.page_content, "metadata": doc.metadata, "score": float(score)}
            for doc, score in results
        ]
    except Exception as e:
        print(f"Error searching documents: {e}")
        return []
