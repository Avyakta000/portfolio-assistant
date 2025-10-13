# Portfolio Assistant

A production-ready AI portfolio assistant built with **CopilotKit** and **LangGraph**, featuring document retrieval (RAG), human-in-the-loop workflows, and feedback collection.

## Features

- **Document Retrieval (RAG)**: Semantic search using Pinecone vector database
- **LangGraph Workflows**: Stateful agent with human-in-the-loop capabilities
- **CopilotKit Integration**: Seamless frontend-backend agent communication
- **Human-in-the-Loop Feedback**: Workflow pauses for feedback confirmation
- **Feedback System**: Store user feedback in Supabase PostgreSQL
- **Tool-Based Architecture**: Clean separation of backend tools

## Architecture

```
User Query → CopilotKit → LangGraph Workflow
                              ↓
                         [Chat Node]
                              ↓
                    Tool Call? (search/feedback)
                              ↓
                 ┌────────────┴────────────┐
                 ↓                         ↓
         [Search Tool]            [Submit Feedback Tool]
                 ↓                         ↓
         Returns Docs          [Human Feedback Node] ← INTERRUPT
                 ↓                         ↓
                 └──────→ [Chat Node] ←───┘
                              ↓
                       [Process & Save]
                              ↓
                          Response
```

## Installation

1. **Install dependencies**:
```bash
uv sync
```

2. **Configure environment** (`.env`):
```env
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=portfolio-assistant
DATABASE_URL=your_postgres_url
```

3. **Run the server**:
```bash
python main.py
```

Or:
```bash
python -m agent.main
```

The server will start at `http://localhost:8000`

## Usage

### Backend API

The agent is served at `/copilotkit` endpoint:
- `POST /copilotkit` - Main CopilotKit agent endpoint
- `GET /` - Root endpoint with API info
- `GET /health` - Health check

### Frontend Integration

Connect a React frontend using CopilotKit:

```typescript
import { CopilotKit } from "@copilotkit/react-core";
import { CopilotChat } from "@copilotkit/react-ui";
import "@copilotkit/react-ui/styles.css";

function App() {
  return (
    <CopilotKit runtimeUrl="http://localhost:8000/copilotkit">
      <CopilotChat
        labels={{
          title: "Portfolio Assistant",
          initial: "Ask me anything about the portfolio!",
        }}
      />
    </CopilotKit>
  );
}
```

## Tools

The agent has two backend tools:

### 1. `search_knowledge_base`
Search documents using Pinecone vector similarity search.

**Usage**: User asks questions like "What projects are in the portfolio?"

### 2. `submit_feedback`
Submit user feedback with star rating.

**Usage**: User says "I want to rate this 5 stars" or "Submit feedback: 4 stars, great assistant!"

**Human-in-the-Loop**: When this tool is called, the workflow **pauses** at the `human_feedback_node`, waiting for user confirmation before saving to the database.

## Human-in-the-Loop Workflow

When a user submits feedback:

1. **Agent detects feedback intent** → Calls `submit_feedback` tool
2. **Workflow interrupts** at `human_feedback_node`
3. **Frontend shows confirmation UI** (pending feedback displayed)
4. **User confirms** → Workflow resumes
5. **Feedback saved** to database → Success message returned

This pattern allows human review before committing feedback to the database.

## Project Structure

```
langgraph-assistant/
├── agent/
│   ├── agent.py          # LangGraph workflow definition
│   ├── main.py           # FastAPI server with CopilotKit
│   ├── vectorstore.py    # Pinecone client
│   ├── database.py       # Supabase/PostgreSQL operations
│   └── upload_docs.py    # Document upload utility
├── main.py               # Entry point
├── pyproject.toml        # Dependencies
├── .env                  # Environment variables (not committed)
└── README.md
```

## Workflow Nodes

### `chat_node`
- Main ReAct agent node
- Binds tools to LLM
- Routes to tool_node or human_feedback_node based on tool calls

### `tool_node`
- Executes backend tools (search_knowledge_base, submit_feedback)
- Returns control to chat_node

### `human_feedback_node` ⚠️ INTERRUPT POINT
- Pauses workflow execution
- Waits for human confirmation
- Emits state to CopilotKit frontend

### `process_feedback_node`
- Processes confirmed feedback
- Saves to database
- Returns success/error message

## Database Schema

**Feedback Table**:
```sql
CREATE TABLE feedback (
    id UUID PRIMARY KEY,
    name VARCHAR(255),
    comment TEXT,
    stars INTEGER NOT NULL (1-5),
    created_at TIMESTAMP WITH TIME ZONE
);
```

## Development

Run in development mode:
```bash
python main.py
```

Or:
```bash
python -m agent.main
```

The server auto-reloads on file changes.

## Key Differences from Traditional APIs

Unlike traditional REST APIs with separate endpoints:

✅ **Tool-based**: Tools are callable by the LLM during conversation
✅ **Stateful**: LangGraph maintains conversation state and history
✅ **Interruptible**: Workflows can pause and resume with checkpointing
✅ **CopilotKit Native**: Direct integration with CopilotKit state management

## References

- [CopilotKit Docs](https://docs.copilotkit.ai/)
- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
- [Reference Implementation](https://github.com/CopilotKit/coagents-starter-langgraph)
