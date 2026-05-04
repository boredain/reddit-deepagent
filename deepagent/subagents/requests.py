from tools.reddit import load_posts
from utils import load_prompt

requests_subagent = {
    "name": "requests",
    "description": (
        "Extracts feature requests from Reddit posts — what users want, ask for, or wish existed. "
        "Reads posts.json from disk and writes requests.json to the virtual filesystem."
    ),
    "system_prompt": load_prompt("requests"),
    "tools": [load_posts],
    "model": "anthropic:claude-haiku-4-5-20251001",
}
