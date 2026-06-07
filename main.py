import os
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from agent import graph
import edge_tts

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store active connections to send async updates to clients
active_connections = {}

class ApprovalRequest(BaseModel):
    approved: bool

@app.websocket("/ws/chat/{user_id}/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: str, thread_id: str):
    await websocket.accept()
    active_connections[thread_id] = websocket
    
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        while True:
            # We receive text from the client (acting as transcribed audio intent)
            data = await websocket.receive_text()
            print(f"[{thread_id}] Received: {data}")
            
            # Update state with user message
            inputs = {"messages": [HumanMessage(content=data)]}
            
            # Stream the execution using standard stream (sync for sqlite, but we run in async context)
            # langgraph sqlite saver doesn't natively support astream unless using aiosqlite, 
            # so we'll use sync stream.
            for event in graph.stream(inputs, config, stream_mode="values"):
                last_message = event["messages"][-1]
                
                # Check if it's awaiting approval
                state = graph.get_state(config)
                if state.next and state.next[0] == "human_approval_gate":
                    await websocket.send_json({
                        "type": "status",
                        "message": "⚠️ High risk action detected. Awaiting admin authorization..."
                    })
                    # Break out of the execution loop because the graph is paused
                    break 
                
                # We only want to TTS the final AI messages, not intermediate tool calls
                if last_message.type == "ai" and getattr(last_message, "content", ""):
                    # Send text response
                    await websocket.send_json({
                        "type": "text",
                        "message": last_message.content
                    })
                    
                    # Generate and send Audio
                    communicate = edge_tts.Communicate(last_message.content, "en-US-AriaNeural")
                    audio_data = b""
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            audio_data += chunk["data"]
                            
                    await websocket.send_bytes(audio_data)
                    
    except WebSocketDisconnect:
        print(f"[{thread_id}] Disconnected.")
        if thread_id in active_connections:
            del active_connections[thread_id]

@app.post("/approve/{thread_id}")
async def approve_action(thread_id: str, request: ApprovalRequest):
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)
    
    if not state.next or state.next[0] != "human_approval_gate":
        return {"error": "No action awaiting approval for this thread."}
    
    # Update the state to indicate approval status
    graph.update_state(config, {"action_approved": request.approved})
    
    # Resume the graph (passing None continues from interrupted node)
    for event in graph.stream(None, config, stream_mode="values"):
        last_message = event["messages"][-1]
        websocket = active_connections.get(thread_id)
        
        # Stream updates to the connected client
        if websocket and last_message.type == "ai" and getattr(last_message, "content", ""):
            await websocket.send_json({
                "type": "text",
                "message": last_message.content
            })
            
            communicate = edge_tts.Communicate(last_message.content, "en-US-AriaNeural")
            audio_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
            await websocket.send_bytes(audio_data)

    return {"status": "success", "approved": request.approved}
