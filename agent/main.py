"""
FastAPI server for the Portfolio Assistant agent.
This serves the agent through CopilotKit's FastAPI integration.
"""

import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
from copilotkit.integrations.fastapi import add_fastapi_endpoint
from copilotkit import CopilotKitRemoteEndpoint, LangGraphAgent
from agent.agent import graph
from agent.database import init_db, get_all_feedback
from agent.upload_docs import process_document, DocumentUploadError, SUPPORTED_EXTENSIONS
from agent.vectorstore import get_all_documents, delete_all_vectors
from pathlib import Path
import tempfile


# Initialize database on startup using lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_db()
    print("SUCCESS: Database initialized")
    yield
    # Shutdown (if needed)


app = FastAPI(
    title="Portfolio Assistant",
    description="AI assistant with RAG and feedback collection",
    lifespan=lifespan,
)


# Create CopilotKit Remote Endpoint
sdk = CopilotKitRemoteEndpoint(
    agents=[
        LangGraphAgent(
            name="metalk_assistant",
            description="A helpful portfolio assistant that can search documents and collect feedback.",
            graph=graph,
        )
    ],
)

# Add CopilotKit endpoint to FastAPI
add_fastapi_endpoint(app, sdk, "/copilotkit")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Portfolio Assistant API",
        "status": "running",
        "copilotkit_endpoint": "/copilotkit",
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/upload-document")
async def upload_document_endpoint(file: UploadFile = File(...)):
    """
    Upload and index a document to Pinecone vector store.

    Supports PDF and TXT files. The document will be:
    - Split into chunks
    - Embedded using OpenAI embeddings
    - Indexed in Pinecone for semantic search

    Returns upload statistics including pages processed and chunks created.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp_file:
        temp_file.write(await file.read())
        temp_path = temp_file.name

    try:
        result = process_document(temp_path)
        return {
            "status": "success",
            "message": f"Document indexed successfully",
            **result
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except DocumentUploadError as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(temp_path).unlink(missing_ok=True)


@app.get("/documents")
async def get_documents():
    """
    Get all indexed documents with their metadata.

    Returns:
    - List of unique source documents
    - Document names (filename)
    - Upload timestamps
    - Number of chunks per document
    """
    try:
        result = get_all_documents()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents")
async def delete_all_documents():
    """
    Delete all documents from the vector store.

    ⚠️ WARNING: This action is irreversible and will delete all indexed documents.
    """
    try:
        result = delete_all_vectors()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/feedback")
async def get_feedback():
    """
    Retrieve all feedback submissions.

    Returns:
    - List of all feedback entries
    - Includes: id, name, email, comment, stars, created_at
    - Ordered by most recent first
    """
    try:
        feedbacks = get_all_feedback()
        return {
            "total_feedback": len(feedbacks),
            "feedbacks": feedbacks
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def main():
    """Run the uvicorn server."""
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run(
        "agent.main:app",
        host="0.0.0.0",
        port=port,
        reload=True,
    )


if __name__ == "__main__":
    main()
