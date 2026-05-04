import asyncio

from dotenv import load_dotenv
from deepagents import create_deep_agent
from tools.reddit import fetch_and_save_posts
from subagents.likes import likes_subagent
from subagents.dislikes import dislikes_subagent
from subagents.requests import requests_subagent
from utils import load_prompt

load_dotenv()


graph = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[fetch_and_save_posts],
    system_prompt=load_prompt("system"),
    subagents=[likes_subagent, dislikes_subagent, requests_subagent],
)


async def run(query: str) -> str:
    result = await graph.ainvoke(
        {"messages": [{"role": "user", "content": query}]}
    )
    return result["messages"][-1].content


if __name__ == "__main__":
    import sys

    query = sys.argv[1] if len(sys.argv) > 1 else "what do people think about Notion?"
    print(asyncio.run(run(query)))
