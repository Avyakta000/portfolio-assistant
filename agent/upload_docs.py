"""Document upload and indexing service for Pinecone."""

import sys
from pathlib import Path
from typing import BinaryIO, Union
from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from agent.vectorstore import get_pinecone_index

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


class DocumentUploadError(Exception):
    """Custom exception for document upload errors."""
    pass


def _get_loader(file_path: Path):
    """Get appropriate document loader based on file extension."""
    file_ext = file_path.suffix.lower()

    if file_ext == ".pdf":
        return PyPDFLoader(str(file_path))
    elif file_ext == ".txt":
        # Auto-detect encoding to avoid UnicodeDecodeError on various text encodings
        return TextLoader(str(file_path), autodetect_encoding=True)
    else:
        raise ValueError(
            f"Unsupported file type: {file_ext}. "
            f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
        )


def process_document(
    file_path: Union[str, Path],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP
) -> dict:
    """
    Process and upload a document to Pinecone vector store.

    Args:
        file_path: Path to the document file
        chunk_size: Size of text chunks for splitting
        chunk_overlap: Overlap between chunks

    Returns:
        dict: Upload result with metadata

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file type is unsupported
        DocumentUploadError: If upload fails
    """
    file_path_obj = Path(file_path)

    if not file_path_obj.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        # Load document
        loader = _get_loader(file_path_obj)
        try:
            documents = loader.load()
        except Exception as e:
            # Provide clearer hint for text file encoding issues
            if file_path_obj.suffix.lower() == ".txt":
                raise DocumentUploadError(
                    f"Failed to load text file. Ensure the file is readable and not empty. "
                    f"Tried auto-detecting encoding. Original error: {str(e)}"
                ) from e
            raise

        # Add upload timestamp to metadata
        upload_time = datetime.utcnow().isoformat()
        for doc in documents:
            doc.metadata['uploaded_at'] = upload_time
            doc.metadata['filename'] = file_path_obj.name

        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)

        # Upload to Pinecone
        index_name = get_pinecone_index()
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            index_name=index_name,
        )

        return {
            "filename": file_path_obj.name,
            "pages": len(documents),
            "chunks": len(chunks),
            "index_name": index_name,
            "uploaded_at": upload_time,
        }

    except Exception as e:
        raise DocumentUploadError(f"Failed to upload document: {str(e)}") from e
