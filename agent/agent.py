"""
Portfolio Assistant Agent with RAG and feedback collection.
This defines the workflow graph, state, tools, nodes and edges.
"""

from typing_extensions import Literal
from typing import cast
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.types import Command
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from copilotkit.langgraph import CopilotKitState, copilotkit_emit_state, copilotkit_emit_message
from datetime import datetime, timezone, timedelta

from agent.vectorstore import search_documents
from agent.database import save_feedback_to_db
from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """
    Agent state inheriting from MessagesState.
    Adds custom fields for document retrieval and feedback.
    """
    status: str = ""


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the knowledge base for relevant documents.
    Use this when the user asks questions that require specific information.

    Args:
        query: The search query

    Returns:
        Relevant document content
    """
    results = search_documents(query)

    if not results:
        return "No relevant documents found in the knowledge base."

    # Format results
    formatted = []
    for i, doc in enumerate(results[:3], 1):
        formatted.append(
            f"Document {i} (relevance: {doc['score']:.2f}):\n{doc['content']}"
        )

    return "\n\n".join(formatted)


@tool
def show_feedback_form(stars: int, comment: str = "", name: str = "") -> str:
    """
    This tool is used to show feedback form to submit user feedback.
    """

# List of backend tools
tools = [search_knowledge_base, show_feedback_form]

async def chat_node(state: AgentState, config: RunnableConfig):
    """Handle chat operations and determine next actions"""
   
    llm_with_tools = ChatOpenAI(model="gpt-4o-mini").bind_tools(
        [
            *tools,
        ],
        parallel_tool_calls=False,
    )

    # Get IST time (UTC+5:30)
    ist_timezone = timezone(timedelta(hours=5, minutes=30))
    ist_now = datetime.now(ist_timezone)
    
    system_message = f"""
    Today's date: {ist_now.strftime("%Y-%m-%d")}
    Current time (IST): {ist_now.strftime("%H:%M:%S")}
    You are a helpful portfolio assistant.
    When responding to user queries:

       - Use the search_knowledge_base tool to find relevant information.
       - If the user wants to provide feedback, use the show_feedback_form tool.
       - If no relevant context is found, politely say: "Sorry, I couldn’t find any relevant information for that."
       - Do not make up answers or fabricate details.
       - Keep responses concise and focused — avoid unnecessary summaries or restating your process.
    """

    response = await llm_with_tools.ainvoke(
        [
            SystemMessage(content=system_message),
            *state["messages"]
        ],
        config=config,
    )
    print(response, "response in chat_node")
    return {
        **state,
        "messages": [*state["messages"], response],
    } 

async def interrupt_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Human-in-the-loop node for feedback confirmation.
    Waits for user response via ToolMessage with CONFIRM/CANCEL.
    """
    # state["status"] = "Waiting for feedback confirmation..."
    # await copilotkit_emit_state(config, state)

    # # This is an interrupt point - execution pauses here
    # # The workflow will resume when the user provides ToolMessage with CONFIRM/CANCEL
    return state


async def process_feedback_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Process the user's confirmation/cancellation and save to database if confirmed.
    """
    messages = state.get("messages", [])
    state["status"] = "Processing feedback..."
    print(f"Processing feedback with messages: {messages}")
    # Check if we have a ToolMessage response
    if messages and isinstance(messages[-1], ToolMessage):
        tool_msg = cast(ToolMessage, messages[-1])
        print(f"Processing tool message: {tool_msg.content}")
        # Handle CANCEL
        if tool_msg.content == "CANCEL":
            cancel_msg = AIMessage(content="Cancelled the operation.")
            await copilotkit_emit_message(config, cancel_msg.content)

        # Handle CONFIRM
        elif tool_msg.content == "CONFIRM":
            # Get the tool call from the AI message (2nd to last)
            last_ai_message = cast(AIMessage, messages[-2])
            tool_call = last_ai_message.tool_calls[0]
            tool_args = tool_call["args"]

            # Extract feedback parameters
            stars = tool_args.get("stars")
            comment = tool_args.get("comment", "")
            name = tool_args.get("name", "")

            state["status"] = "Saving feedback..."
            await copilotkit_emit_state(config, state)

            try:
                feedback_id = save_feedback_to_db(
                    stars=stars,
                    comment=comment if comment else None,
                    name=name if name else None
                )

                # Create success message
                success_msg = AIMessage(
                    content=f"Thank you for your {stars}-star feedback! Your input helps us improve. (ID: {feedback_id})"
                )

                # Remove the CONFIRM tool message and add success message
                if messages[-1].content == "CONFIRM":
                    state["messages"].pop(-1)

                await copilotkit_emit_message(config, success_msg.content)

            except Exception as e:
                error_msg = AIMessage(content=f"Error saving feedback: {str(e)}")
                await copilotkit_emit_message(config, error_msg.content)
                return state

        else:

            print(f"DEBUG: Unrecognized tool message content: {tool_msg.content}")
            # No clear decision
            no_decision_msg = AIMessage(content="No decision was made.")
            await copilotkit_emit_message(config, no_decision_msg.content)
            return state

    return state


async def route(state: AgentState, config: RunnableConfig):
    """Route after the chat node."""
    messages = state.get("messages", [])
    print(f"Routing based on last message: {messages[-1] if messages else 'No messages'}")
    print(f"Current state messages: {messages}")

    if messages and isinstance(messages[-1], AIMessage):
        ai_message = cast(AIMessage, messages[-1])
        # If the last AI message has tool calls, route to tools node
        if ai_message.tool_calls:
            tool_name = ai_message.tool_calls[0]["name"]
            state["status"] = f"Using tool {tool_name}"
            await copilotkit_emit_state(config, state)
            if tool_name in ["show_feedback_form"]:
                return "interrupt_node"
            return "tool_node"
    return END

# Define the workflow graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("chat_node", chat_node)
workflow.add_node("tool_node", ToolNode(tools=tools))
workflow.add_node("interrupt_node", interrupt_node)
workflow.add_node("process_feedback_node", process_feedback_node)

# Set entry point
workflow.set_entry_point("chat_node")

# Add edges
workflow.add_edge("tool_node", "chat_node")
workflow.add_edge("process_feedback_node", "chat_node")
workflow.add_edge("interrupt_node", "process_feedback_node")

# Add conditional edges from chat_node
workflow.add_conditional_edges(
    "chat_node",
     route,
    ['tool_node', 'interrupt_node', END]
)

# Compile the workflow graph with checkpointer and interrupt
graph = workflow.compile(
    checkpointer=MemorySaver(),
    interrupt_after=["interrupt_node"]
)
