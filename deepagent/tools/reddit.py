import asyncio
import httpx
import json
import os

from langchain_core.tools import tool

# Path to the MCP server's /mcp endpoint
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8000/mcp")

# posts.json lives at deepagent/data/posts.json
# os.path.dirname(__file__)      → deepagent/tools/
# os.path.dirname(dirname)       → deepagent/
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_POSTS_FILE = os.path.join(_DATA_DIR, "posts.json")

# Create data directory at module load time (runs before the ASGI server starts,
# so this blocking call never touches the event loop)
os.makedirs(_DATA_DIR, exist_ok=True)


def _write_posts_to_disk(data: dict) -> None:
    # Synchronous file write — called via asyncio.to_thread to avoid blocking the event loop
    with open(_POSTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


@tool
async def fetch_and_save_posts(query: str, subreddits: list[str] = ["all"], time_filter: str = "all") -> str:
    """Fetch Reddit posts for a query and save them to disk for downstream subagent analysis.
    Returns a lightweight summary (post count + titles) only — raw posts go to disk.
    Subagents must call load_posts to access the full data."""

    # Call the MCP server directly via httpx using the JSON-RPC protocol.
    # This bypasses the LLM entirely — the raw payload never becomes LLM output tokens.
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            MCP_SERVER_URL,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "fetch_reddit_post",
                    "arguments": {
                        "query": query,
                        "subreddits": subreddits,
                        "time_filter": time_filter,
                    },
                },
            },
        )

    # MCP server returns: {"result": {"content": [{"type": "text", "text": "<json string>"}]}}
    result = response.json()
    posts_data = json.loads(result["result"]["content"][0]["text"])

    # Run the blocking file write in a thread pool so the event loop stays free
    await asyncio.to_thread(_write_posts_to_disk, posts_data)

    # Return only a lightweight summary to the LLM (~200 tokens instead of 8,163)
    titles = [p["title"] for p in posts_data.get("posts", [])]
    summary = f"Saved {posts_data['total_posts']} posts to posts.json.\n\nTitles:\n"
    summary += "\n".join(f"{i + 1}. {t}" for i, t in enumerate(titles))
    return summary


@tool
def load_posts() -> str:
    """Load the raw Reddit posts saved by fetch_and_save_posts.
    Returns the full post data including titles, body text, URLs, and comments.
    Call this before doing any analysis — do not call fetch_and_save_posts again."""

    if not os.path.exists(_POSTS_FILE):
        return "Error: posts.json not found. The main agent must call fetch_and_save_posts first."

    with open(_POSTS_FILE, "r", encoding="utf-8") as f:
        return f.read()
