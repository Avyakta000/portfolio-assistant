# Portfolio Assistant Architecture

## Overview
A production-ready AI assistant that answers user queries using document retrieval with RAG (Retrieval-Augmented Generation), human-in-the-loop workflows, and feedback collection.

## System Components

### 1. Vector Store (Pinecone)
- **Purpose**: Store and retrieve document embeddings for semantic search
- **Integration**: `src/vectorstore/pinecone_client.py`
- **Features**:
  - Document chunking and embedding
  - Similarity search with metadata filtering
  - Namespace isolation for multi-tenancy

### 2. Document Processing Pipeline
- **Location**: `src/document_processor/`
- **Components**:
  - Document loader (PDF, TXT, MD, DOCX)
  - Text chunker (with overlap for context preservation)
  - Embedding generator (OpenAI embeddings)
  - Batch uploader to Pinecone

### 3. LangGraph Workflow
- **Location**: `src/workflows/assistant_graph.py`
- **Nodes**:
  - `retrieve`: Query Pinecone for relevant documents
  - `evaluate_confidence`: Assess if retrieved docs are sufficient
  - `human_review`: Pause for human feedback if confidence is low
  - `generate_response`: Create final answer using LLM + context
  - `collect_feedback`: Optionally request user feedback
- **State**: Maintains conversation history, retrieved docs, confidence scores

### 4. CopilotKit Integration
- **Location**: `src/api/copilotkit_routes.py`
- **Features**:
  - Streaming responses
  - Action handlers for document upload
  - State management for conversations
  - WebSocket support for real-time updates

### 5. Feedback System
- **Database**: Supabase PostgreSQL
- **Schema**:
  ```sql
  feedback (
    id: UUID PRIMARY KEY,
    name: VARCHAR (optional),
    comment: TEXT (optional),
    stars: INTEGER (1-5, required),
    created_at: TIMESTAMP WITH TIME ZONE,
    session_id: VARCHAR,
    query_text: TEXT,
    response_id: UUID
  )
  ```
- **API**: FastAPI endpoints for CRUD operations

### 6. FastAPI Backend
- **Location**: `src/api/`
- **Endpoints**:
  - `POST /api/chat`: Main chat endpoint
  - `POST /api/documents/upload`: Upload documents for indexing
  - `POST /api/feedback`: Submit user feedback
  - `GET /api/feedback/stats`: Analytics dashboard
  - `GET /api/health`: Health check

## Data Flow

```
User Query → FastAPI → LangGraph Workflow
                ↓
        [Retrieve Node]
                ↓
        Pinecone Search → Top K Documents
                ↓
    [Evaluate Confidence Node]
                ↓
    Low Confidence? → [Human Review Node] → Wait for approval
                ↓
        High Confidence
                ↓
    [Generate Response Node]
                ↓
        LLM + Retrieved Context → Response
                ↓
    [Feedback Collection Node]
                ↓
        User provides stars/comment → Supabase
```

## Security Best Practices

1. **Environment Variables**: All secrets in `.env` (never committed)
2. **API Key Validation**: Middleware validates requests
3. **Rate Limiting**: Prevent abuse with rate limits
4. **Input Sanitization**: Validate all user inputs
5. **Database Security**: Parameterized queries, connection pooling
6. **CORS**: Configured for specific origins
7. **Logging**: Structured logging without sensitive data

## Scalability Considerations

1. **Stateless API**: Horizontal scaling with load balancer
2. **Vector Store**: Pinecone handles scaling automatically
3. **Database**: Supabase connection pooling
4. **Async Operations**: FastAPI async/await for I/O
5. **Caching**: Redis for frequently accessed data (optional)
6. **Queue System**: Celery for long-running tasks (optional)

## Modular Design

- **Separation of Concerns**: Each component has single responsibility
- **Dependency Injection**: Easy testing and swapping implementations
- **Configuration Management**: Pydantic settings for type-safe config
- **Error Handling**: Custom exceptions with proper HTTP status codes
- **Testing**: Unit tests, integration tests, E2E tests

## Monitoring & Observability

- **Logging**: Structured JSON logs with correlation IDs
- **Metrics**: Prometheus-compatible metrics
- **Tracing**: OpenTelemetry for distributed tracing
- **Health Checks**: Kubernetes-ready liveness/readiness probes
