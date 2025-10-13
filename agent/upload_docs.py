"""Utility script to upload and index documents to Pinecone."""

import sys
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from agent.vectorstore import get_pinecone_index


def upload_document(file_path: str):
    """
    Upload and index a document to Pinecone.

    Args:
        file_path: Path to the document file (PDF or TXT)
    """
    file_path_obj = Path(file_path)

    if not file_path_obj.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Load document
    file_ext = file_path_obj.suffix.lower()
    if file_ext == ".pdf":
        loader = PyPDFLoader(str(file_path_obj))
    elif file_ext == ".txt":
        loader = TextLoader(str(file_path_obj))
    else:
        raise ValueError(f"Unsupported file type: {file_ext}. Use .pdf or .txt")

    documents = loader.load()
    print(f"✓ Loaded {len(documents)} pages from {file_path_obj.name}")

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✓ Split into {len(chunks)} chunks")

    # Get Pinecone index
    index_name = get_pinecone_index()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Upload to Pinecone
    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=index_name,
    )

    print(f"✓ Uploaded {len(chunks)} chunks to Pinecone index '{index_name}'")
    print(f"✓ Document '{file_path_obj.name}' successfully indexed!")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m agent.upload_docs <file_path>")
        print("Example: python -m agent.upload_docs portfolio.pdf")
        sys.exit(1)

    file_path = sys.argv[1]

    try:
        upload_document(file_path)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
