"""
FastAPI server for the Portfolio Assistant agent.
This serves the agent through CopilotKit's FastAPI integration.
"""

import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
import uvicorn
from copilotkit.integrations.fastapi import add_fastapi_endpoint
from copilotkit import CopilotKitRemoteEndpoint, LangGraphAgent
from agent.agent import graph
from agent.database import init_db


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
