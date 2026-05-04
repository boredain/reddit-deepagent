from tools.reddit import load_posts
from utils import load_prompt

dislikes_subagent = {
    "name": "dislikes",
    "description": (
        "Extracts pain points from Reddit posts — what users dislike, complain about, or find frustrating. "
        "Reads posts.json from disk and writes dislikes.json to the virtual filesystem."
    ),
    "system_prompt": load_prompt("dislikes"),
    "tools": [load_posts],
    "model": "anthropic:claude-haiku-4-5-20251001",
}
