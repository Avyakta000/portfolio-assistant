# Quick Start Guide

Get your Portfolio Assistant running in 5 minutes!

## 1. Install Dependencies

```bash
uv sync
```

## 2. Set Up Environment

Create `.env` file with your API keys:

```env
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=pcsk_...
PINECONE_INDEX_NAME=portfolio-assistant
DATABASE_URL=postgresql://user:pass@host:5432/db
API_PORT=8000
```

## 3. Start the Server

```bash
python main.py
```

Or:

```bash
python -m agent.main
```

You should see:
```
✅ Database initialized
✅ Server running on http://localhost:8000
```

## 4. Test the API

Visit: `http://localhost:8000/docs`

You'll see the FastAPI Swagger UI with available endpoints.

## 5. Upload Documents (Optional)

To enable document search, upload some documents to Pinecone:

```bash
python -m agent.upload_docs your_document.pdf
```

Or for a text file:

```bash
python -m agent.upload_docs portfolio.txt
```

## 6. Connect a Frontend

### Option A: Test with cURL

```bash
curl -X POST http://localhost:8000/copilotkit \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello!"}],
    "copilotkit": {"actions": []}
  }'
```

### Option B: Build a React Frontend

```bash
npm install @copilotkit/react-core @copilotkit/react-ui
```

```tsx
import { CopilotKit } from "@copilotkit/react-core";
import { CopilotChat } from "@copilotkit/react-ui";
import "@copilotkit/react-ui/styles.css";

function App() {
  return (
    <CopilotKit runtimeUrl="http://localhost:8000/copilotkit">
      <CopilotChat
        labels={{
          title: "Portfolio Assistant",
          initial: "Hi! Ask me anything about the portfolio.",
        }}
      />
    </CopilotKit>
  );
}
```

## 7. Test the Tools

### Search Knowledge Base

User: "What projects are in the portfolio?"

→ Agent uses `search_knowledge_base` tool → Returns relevant documents

### Submit Feedback

User: "I want to rate this 5 stars with comment 'excellent!'"

→ Agent uses `submit_feedback` tool → Workflow pauses for confirmation → Saves to database

## Troubleshooting

### Database Connection Error

Make sure your `DATABASE_URL` is correct and the database is running.

```bash
# Test connection
psql $DATABASE_URL -c "SELECT 1"
```

### Pinecone Index Not Found

The index will be created automatically on first run. If you see errors, check:

1. `PINECONE_API_KEY` is correct
2. You have permissions to create indexes
3. Index name doesn't conflict with existing indexes

### OpenAI API Error

Verify your API key:

```bash
curl https://api.openai.com/v1/models \
  -H "Authorization: Bearer $OPENAI_API_KEY"
```

## Next Steps

- Read the full [README.md](./README.md)
- Check the [ARCHITECTURE.md](./ARCHITECTURE.md) for system design
- Explore the `agent/` folder to customize tools and workflows

## Example Interactions

**Document Search:**
```
User: "What skills are mentioned in the portfolio?"
Agent: [Uses search_knowledge_base] → Returns relevant content
```

**Feedback with Human-in-the-Loop:**
```
User: "Submit 5-star feedback: Great assistant!"
Agent: [Detects feedback intent]
      → Workflow PAUSES at human_feedback_node
      → Waiting for user confirmation...
User: [Confirms]
Agent: → Saves to database
      → "✓ Thank you for your 5-star feedback!"
```

## Architecture Diagram

```
┌─────────────┐
│   User      │
└──────┬──────┘
       │
       ↓
┌─────────────────────────────────────┐
│  CopilotKit Frontend (React)        │
└──────┬──────────────────────────────┘
       │ POST /copilotkit
       ↓
┌─────────────────────────────────────┐
│  FastAPI Server (agent/main.py)     │
│  - CopilotKitRemoteEndpoint         │
└──────┬──────────────────────────────┘
       │
       ↓
┌─────────────────────────────────────┐
│  LangGraph Agent (agent/agent.py)   │
│                                      │
│  [chat_node]                         │
│      ↓                               │
│  [tool_node] → search_knowledge_base │
│      ↓                               │
│  [human_feedback_node] ⚠️ INTERRUPT │
│      ↓                               │
│  [process_feedback_node]             │
└──────┬──────────────────────────────┘
       │
       ↓
┌──────────────────┬──────────────────┐
│   Pinecone       │   PostgreSQL     │
│   (Vectors)      │   (Feedback)     │
└──────────────────┴──────────────────┘
```

Happy building! 🚀
