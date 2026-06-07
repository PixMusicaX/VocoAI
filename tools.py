import json
import os
from langchain_core.tools import tool

DB_PATH = os.path.join(os.path.dirname(__file__), "db.json")

def load_db():
    with open(DB_PATH, "r") as f:
        return json.load(f)

def save_db(data):
    with open(DB_PATH, "w") as f:
        json.dump(data, f, indent=2)

@tool
def fetch_user_logs(user_id: str) -> str:
    """Fetch the recent errors and device status for a given user ID."""
    db = load_db()
    user_data = db.get("users", {}).get(user_id)
    if not user_data:
        return f"User {user_id} not found."
    return json.dumps(user_data)

@tool
def reset_device(user_id: str) -> str:
    """
    SENSITIVE ACTION: Reset the user's device to fix critical errors.
    This requires HUMAN APPROVAL before it is actually executed.
    """
    db = load_db()
    user_data = db.get("users", {}).get(user_id)
    if not user_data:
        return f"User {user_id} not found."
    
    # Simulate a reset by clearing errors and setting status to online
    user_data["status"] = "Online"
    user_data["recent_errors"] = []
    
    db["users"][user_id] = user_data
    save_db(db)
    
    return f"Device for user {user_id} has been successfully reset."

tools = [fetch_user_logs, reset_device]
