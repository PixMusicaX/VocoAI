import os
from typing import Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from models import AgentState
from tools import tools, reset_device

# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)
llm_with_tools = llm.bind_tools(tools)

def agent_node(state: AgentState):
    """The main reasoning node."""
    messages = state["messages"]
    
    # We can inject context like user_id if we want
    system_prompt = f"You are a helpful IT support voice agent. Be concise as you are speaking."
    # Just passing messages to the LLM
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def route_after_agent(state: AgentState) -> Literal["tools", "human_approval_gate", "__end__"]:
    """Route based on the agent's output."""
    last_message = state["messages"][-1]
    
    if not last_message.tool_calls:
        return END
    
    # Check if any sensitive tools are being called
    for tool_call in last_message.tool_calls:
        if tool_call["name"] == "reset_device":
            return "human_approval_gate"
            
    return "tools"

def human_approval_gate(state: AgentState):
    """
    This node simply acts as a gate. 
    We will configure the graph to interrupt BEFORE this node.
    When resumed, we check if state["action_approved"] is True.
    """
    last_message = state["messages"][-1]
    approved = state.get("action_approved", False)
    
    if not approved:
        # If not approved, we append a ToolMessage indicating rejection so the agent knows
        tool_call_id = last_message.tool_calls[0]["id"]
        rejection_message = ToolMessage(
            tool_call_id=tool_call_id,
            name=last_message.tool_calls[0]["name"],
            content="Error: Human supervisor REJECTED this action."
        )
        return {"messages": [rejection_message], "action_approved": None}
    
    # If approved, we don't return anything new to messages, 
    # we just let it route to the tools node
    return {"action_approved": None} # reset for next time

def route_after_gate(state: AgentState) -> Literal["tools", "agent_node"]:
    """After the gate, if rejected we go back to agent to apologize, else execute tools."""
    last_message = state["messages"][-1]
    if isinstance(last_message, ToolMessage) and "REJECTED" in last_message.content:
        return "agent_node"
    return "tools"

def tools_node(state: AgentState):
    """Execute tools."""
    last_message = state["messages"][-1]
    
    # Handle the case where the gate was just passed
    if hasattr(last_message, "tool_calls") and getattr(last_message, "tool_calls"):
        calls = last_message.tool_calls
    elif len(state["messages"]) > 1 and hasattr(state["messages"][-2], "tool_calls"):
        # The agent output is at -2 if we injected nothing in the gate
        calls = state["messages"][-2].tool_calls
    else:
        calls = []

    outputs = []
    for call in calls:
        # Find the tool
        tool = next((t for t in tools if t.name == call["name"]), None)
        if tool:
            result = tool.invoke(call["args"])
            outputs.append(ToolMessage(
                tool_call_id=call["id"],
                name=call["name"],
                content=str(result)
            ))
            
    return {"messages": outputs}

# Build the Graph
builder = StateGraph(AgentState)

builder.add_node("agent_node", agent_node)
builder.add_node("human_approval_gate", human_approval_gate)
builder.add_node("tools", tools_node)

builder.add_edge(START, "agent_node")
builder.add_conditional_edges("agent_node", route_after_agent)
builder.add_conditional_edges("human_approval_gate", route_after_gate)
builder.add_edge("tools", "agent_node")

# We use SQLite checkpointer to save state
import sqlite3
conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
checkpointer = SqliteSaver(conn)

# Compile the graph, interrupting before the human approval gate
graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["human_approval_gate"]
)
