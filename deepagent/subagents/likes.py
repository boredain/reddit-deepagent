from tools.reddit import load_posts
from utils import load_prompt

likes_subagent = {
    "name": "likes",
    "description": (
        "Extracts positive insights from Reddit posts — what users like, appreciate, or praise. "
        "Reads posts.json from disk and writes likes.json to the virtual filesystem."
    ),
    "system_prompt": load_prompt("likes"),
    "tools": [load_posts],
    "model": "anthropic:claude-haiku-4-5-20251001",
}
