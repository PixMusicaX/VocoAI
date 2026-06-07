from typing import TypedDict, List, Optional, Any
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    messages: List[BaseMessage]
    user_id: Optional[str]
    risk_level: str  # "low", "high", or "unknown"
    action_approved: Optional[bool]
    current_error: Optional[str]
    pending_tool_call: Optional[Any] # Stores the tool call that needs approval
