"""Pinecone vector store client for document retrieval."""

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
import os


def get_pinecone_client():
    """Get initialized Pinecone client."""
    api_key = os.getenv("PINECONE_API_KEY")
    return Pinecone(api_key=api_key)


def get_pinecone_index():
    """Initialize and return Pinecone index name."""
    index_name = os.getenv("PINECONE_INDEX_NAME", "portfolio-assistant")
    pc = get_pinecone_client()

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


def get_all_documents() -> dict:
    """
    Get all unique source documents with their metadata.

    Returns:
        Dict containing list of documents with source name, upload time, and chunk count
    """
    try:
        pc = get_pinecone_client()
        index_name = get_pinecone_index()
        index = pc.Index(index_name)

        # Query vectors to get metadata (using a dummy query to fetch results)
        # We'll use list_paginated to get all vector IDs and then fetch metadata
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)

        # Fetch sample vectors to extract unique sources
        # Query with empty/dummy to get all vectors (Pinecone limitation workaround)
        results = index.query(
            vector=[0.0] * 1536,  # Dummy vector
            top_k=10000,  # Max limit
            include_metadata=True
        )

        # Group by source document
        documents_map = {}
        for match in results.get('matches', []):
            metadata = match.get('metadata', {})
            source = metadata.get('source', 'unknown')

            if source not in documents_map:
                documents_map[source] = {
                    'source': source,
                    'chunks': 0,
                    'metadata': metadata
                }
            documents_map[source]['chunks'] += 1

        documents_list = list(documents_map.values())

        return {
            "total_documents": len(documents_list),
            "documents": documents_list
        }
    except Exception as e:
        raise Exception(f"Failed to retrieve documents: {str(e)}")


def delete_all_vectors() -> dict:
    """
    Delete all vectors from the Pinecone index.

    Returns:
        Dict with deletion status
    """
    try:
        pc = get_pinecone_client()
        index_name = get_pinecone_index()
        index = pc.Index(index_name)

        # Delete all vectors from all namespaces
        index.delete(delete_all=True)

        return {
            "status": "success",
            "message": f"All vectors deleted from index '{index_name}'",
            "index_name": index_name,
        }
    except Exception as e:
        raise Exception(f"Failed to delete vectors: {str(e)}")
