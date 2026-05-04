#!/usr/bin/env python3

import asyncio
import json
import logging
import os
import sys
import socket
from typing import Dict, List
from dotenv import load_dotenv
from constants import MAX_POSTS, MAX_COMMENTS_PER_POST, TOOL_TIMEOUT_SECONDS

from mcp.server import Server
import mcp.types as types

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

 

# Environment variables
# Load variables from a local .env file for local development.
# Existing environment variables (e.g., Render dashboard) take precedence.
load_dotenv()
REDDIT_CLIENT_ID = os.environ.get("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.environ.get("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT = os.environ.get("REDDIT_USER_AGENT", "RedditSentimentBot/1.0")

mcp_server = Server("reddit-fetch")

# Request deduplication to prevent duplicate Reddit API calls
in_progress_analyses: Dict[str, asyncio.Future] = {}
dedup_lock = asyncio.Lock()

# ============================================================================
# MCP SERVER IMPLEMENTATION
# ============================================================================

@mcp_server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="fetch_reddit_post",
            description=(
                f"Fetch the top {MAX_POSTS} most relevant Reddit posts for a query, "
                f"each with up to {MAX_COMMENTS_PER_POST} top comments. "
                "Returns raw post body, URL, and comment text only — no analysis."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search term (e.g. product name, brand, topic)"
                    },
                    "subreddits": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Subreddit names to search. Defaults to ['all'] (all of Reddit).",
                        "default": ["all"]
                    },
                    "time_filter": {
                        "type": "string",
                        "enum": ["hour", "day", "week", "month", "year", "all"],
                        "description": "Time period to search within.",
                        "default": "all"
                    }
                },
                "required": ["query"]
            }
        )
    ]

@mcp_server.call_tool()
async def handle_call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name != "fetch_reddit_post":
        raise ValueError(f"Unknown tool: {name}")

    query = arguments.get("query", "")
    if not query:
        return [types.TextContent(
            type="text",
            text=json.dumps({"error": "query parameter is required"}, indent=2)
        )]

    subreddits = arguments.get("subreddits", ["all"])
    time_filter = arguments.get("time_filter", "all")

    logger.info(f"fetch_reddit_post: query={query!r}, subreddits={subreddits}, time_filter={time_filter}")

    try:
        result = await fetch_reddit_data(query, subreddits, time_filter)
        return [types.TextContent(type="text", text=json.dumps(result, indent=2))]
    except Exception as e:
        logger.error(f"Tool execution error: {e}")
        return [types.TextContent(
            type="text",
            text=json.dumps({"error": str(e), "query": query}, indent=2)
        )]



async def get_reddit_posts(query: str, subreddits: List[str], time_filter: str) -> List[Dict]:
    import asyncpraw

    if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
        raise RuntimeError("Reddit API credentials not configured. Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env")

    posts = []
    async with asyncpraw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        user_agent=REDDIT_USER_AGENT,
    ) as reddit:
        reddit.read_only = True

        for sr in subreddits:
            if len(posts) >= MAX_POSTS:
                break
            try:
                subreddit = await reddit.subreddit(sr)
                remaining = MAX_POSTS - len(posts)
                async for post in subreddit.search(
                    query,
                    sort="relevance",
                    time_filter=time_filter,
                    limit=remaining,
                ):
                    if getattr(post, "selftext", "") in ("[removed]", "[deleted]"):
                        continue

                    title = getattr(post, "title", "")
                    if not title:
                        continue

                    body = getattr(post, "selftext", "")
                    permalink = getattr(post, "permalink", "")
                    url = f"https://reddit.com{permalink}" if permalink else ""

                    comments = []
                    if MAX_COMMENTS_PER_POST > 0:
                        try:
                            full_submission = await reddit.submission(id=post.id)
                            full_submission.comment_sort = "top"
                            await full_submission.comments.replace_more(limit=0)
                            for comment in full_submission.comments[:MAX_COMMENTS_PER_POST]:
                                if hasattr(comment, "body") and comment.body not in ("[removed]", "[deleted]"):
                                    comments.append(comment.body)
                        except Exception as e:
                            logger.warning(f"Could not fetch comments for post {post.id}: {e}")

                    posts.append({"title": title, "body": body, "url": url, "comments": comments})

                    if len(posts) >= MAX_POSTS:
                        break
            except Exception as e:
                logger.warning(f"Failed to search r/{sr}: {e}")
                continue

    logger.info(f"Fetched {len(posts)} posts across {subreddits}")
    return posts

async def fetch_reddit_data(query: str, subreddits: List[str], time_filter: str) -> Dict:
    import hashlib
    query_hash = hashlib.md5(
        f"{query}|{','.join(sorted(subreddits))}|{time_filter}".encode()
    ).hexdigest()

    async with dedup_lock:
        if query_hash in in_progress_analyses:
            logger.info(f"Duplicate request detected for hash {query_hash}, coalescing")
            return await in_progress_analyses[query_hash]
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        in_progress_analyses[query_hash] = future

    try:
        posts = await get_reddit_posts(query, subreddits, time_filter)
        result = {
            "query": query,
            "subreddits": subreddits,
            "time_filter": time_filter,
            "total_posts": len(posts),
            "posts": posts,
        }
        future.set_result(result)
        return result
    except Exception as e:
        logger.error(f"fetch_reddit_data error: {e}")
        error_result = {"error": str(e), "query": query}
        future.set_result(error_result)
        return error_result
    finally:
        async with dedup_lock:
            in_progress_analyses.pop(query_hash, None)

# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(title="Reddit Fetch MCP Server", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {
        "service": "reddit-fetch-mcp-server",
        "version": "1.0.0",
        "transport": "streamable-http",
        "endpoints": {"mcp": "/mcp", "health": "/health"},
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}



@app.post("/mcp")
async def mcp_streamable_endpoint(request: Request):
    request_data = {}
    try:
        request_data = await request.json()
        method = request_data.get("method", "unknown")
        request_id = request_data.get("id", "unknown")
        params = request_data.get("params", {})

        logger.info(f"MCP request: method={method}, id={request_id}")

        if method == "initialize":
            response_data = {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {"listChanged": True}},
                    "serverInfo": {"name": "reddit-fetch", "version": "1.0.0"},
                },
            }

        elif method == "tools/list":
            tools = await handle_list_tools()
            response_data = {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "tools": [
                        {"name": t.name, "description": t.description, "inputSchema": t.inputSchema}
                        for t in tools
                    ]
                },
            }

        elif method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            content_list = await asyncio.wait_for(
                handle_call_tool(tool_name, arguments),
                timeout=TOOL_TIMEOUT_SECONDS,
            )
            response_data = {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": item.type, "text": item.text} for item in content_list]
                },
            }

        else:
            response_data = {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

        return JSONResponse(content=response_data)

    except Exception as e:
        logger.exception("Error in /mcp endpoint")
        return JSONResponse(
            status_code=500,
            content={
                "jsonrpc": "2.0",
                "id": request_data.get("id"),
                "error": {"code": -32603, "message": str(e)},
            },
        )



if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sock.connect_ex(("127.0.0.1", port)) == 0:
        print(f"ERROR: Port {port} is already in use.")
        print(f"Find the process with: netstat -ano | findstr :{port}")
        sock.close()
        sys.exit(1)
    sock.close()

    if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
        print("WARNING: REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET not set — tool calls will fail.")

    print(f"Starting reddit-fetch MCP server on http://0.0.0.0:{port}")
    print(f"  MCP endpoint : http://0.0.0.0:{port}/mcp")
    print(f"  Health check : http://0.0.0.0:{port}/health")

    log_config = uvicorn.config.LOGGING_CONFIG
    log_config["formatters"]["default"]["fmt"] = "%(levelprefix)s %(message)s"
    log_config["formatters"]["access"]["fmt"] = '%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info", log_config=log_config)
