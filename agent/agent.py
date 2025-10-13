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

from agent.vectorstore import search_documents
from agent.database import save_feedback_to_db


class AgentState(CopilotKitState):
    """
    Agent state inheriting from CopilotKitState.
    Adds custom fields for document retrieval and feedback.
    """

    retrieved_docs: list[dict] = []
    confidence_score: float = 0.0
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

# Tool names for routing
tool_names = [tool.name for tool in tools]


async def chat_node(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["tool_node", "interrupt_node", "__end__"]]:
    """
    Standard chat node based on the ReAct design pattern.
    Handles model invocation, tool calls, and response generation.
    """

    # 1. Define the model
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    # 2. Bind the tools to the model
    model_with_tools = model.bind_tools(
        [
            # *state["copilotkit"]["actions"],  # CopilotKit frontend actions
            *tools,  # Backend tools
        ],
        parallel_tool_calls=False,
    )

    # 3. Define the system message
    system_message = SystemMessage(
        content=(
            "You are a helpful portfolio assistant. "
            "When users ask questions, use the search_knowledge_base tool to find relevant information. "
            "When users want to provide feedback or rate the experience, use the show_feedback_form tool. "
            "Be concise and helpful."
        )
    )

    # 4. Run the model to generate a response
    response = await model_with_tools.ainvoke(
        [system_message, *state["messages"]], config
    )

    # 6. No backend tool calls, end the graph
    return Command(goto=END, update={"messages": response})


async def interrupt_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Human-in-the-loop node for feedback confirmation.
    Waits for user response via ToolMessage with CONFIRM/CANCEL.
    """
    state["status"] = "Waiting for feedback confirmation..."
    await copilotkit_emit_state(config, state)

    # This is an interrupt point - execution pauses here
    # The workflow will resume when the user provides ToolMessage with CONFIRM/CANCEL
    return state


async def process_feedback_node(state: AgentState, config: RunnableConfig) -> Command[Literal["chat_node", "__end__"]]:
    """
    Process the user's confirmation/cancellation and save to database if confirmed.
    """
    messages = state.get("messages", [])

    # Check if we have a ToolMessage response
    if messages and isinstance(messages[-1], ToolMessage):
        tool_msg = cast(ToolMessage, messages[-1])

        # Handle CANCEL
        if tool_msg.content == "CANCEL":
            cancel_msg = AIMessage(content="Cancelled the operation.")
            await copilotkit_emit_message(config, cancel_msg.content)
            return Command(goto=END, update={"messages": [cancel_msg]})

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
                return Command(goto=END, update={"messages": [success_msg]})

            except Exception as e:
                error_msg = AIMessage(content=f"Error saving feedback: {str(e)}")
                await copilotkit_emit_message(config, error_msg.content)
                return Command(goto=END, update={"messages": [error_msg]})

        else:
            # No clear decision
            no_decision_msg = AIMessage(content="No decision was made.")
            await copilotkit_emit_message(config, no_decision_msg.content)
            return Command(goto=END, update={"messages": [no_decision_msg]})

    return Command(goto=END, update={})


async def route(state: AgentState, config: RunnableConfig):
    """Route after the chat node."""
    messages = state.get("messages", [])
    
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

# Add edges
workflow.add_edge("tool_node", "chat_node")
workflow.add_edge("interrupt_node", "process_feedback_node")
workflow.add_edge("process_feedback_node", "chat_node")

# Add conditional edge
# Add conditional edges from chat_node
workflow.add_conditional_edges(
    "chat_node",
     route,
    ['tool_node', 'interrupt_node', 'chat_node', END]
)

# Set entry point
workflow.set_entry_point("chat_node")

# Compile the workflow graph with checkpointer and interrupt
checkpointer = MemorySaver()
graph = workflow.compile(
    checkpointer=checkpointer,
    interrupt_after=["interrupt_node"]  # Pause before human feedback
)
