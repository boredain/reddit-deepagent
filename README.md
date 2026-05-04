# Customer Intelligence Agent

Given a query — a product name, brand, or topic — this agent fetches Reddit discussions and returns a ranked, source-attributed customer intelligence report covering what users like, dislike, and want.

---

## Architecture

Two separate services:

**MCP Server** (`mcp-server/`) — a thin FastAPI server that exposes one tool: `fetch_reddit_post`. Fetches raw Reddit posts and comments. No analysis, no prompts. Stateless, streamable HTTP transport.

**Deep Agent** (`deepagent/`) — a LangChain Deep Agents harness where all reasoning lives. Calls the MCP server, runs analysis through subagents, and compiles the final report.

```
[User query]
     |
[Deep Agent]
  |-- fetch_and_save_posts     fetch Reddit posts, save to disk
  |-- likes subagent           extract positive sentiments     |
  |-- dislikes subagent        extract pain points             | parallel
  |-- requests subagent        extract feature requests        |
  |-- read + compile           parent agent reads extractor outputs,
                               compiles final report
     |
[LangSmith]                    observability and evals
```

The three extractor subagents run in parallel. Each writes structured JSON to a virtual filesystem. The parent agent reads those files and compiles the report directly — no synthesis subagent.

Raw Reddit data (large) goes to OS disk. Subagent outputs (small, structured) go to the virtual filesystem.

---

## Stack

- **LangGraph** — agent runtime
- **LangChain Deep Agents** — harness: planning, virtual filesystem, subagent orchestration
- **Claude Sonnet 4.6** — parent agent
- **Claude Haiku 4.5** — extractor subagents
- **MCP** — tool protocol between agent and Reddit server
- **LangSmith** — tracing and evals
- **asyncpraw** — async Reddit API client
- **FastAPI + Uvicorn** — MCP server

---

## Running Locally

**MCP server** (keep running in a separate terminal):
```bash
cd mcp-server
pip install -r requirements.txt
cp .env.example .env  # add Reddit credentials
python reddit_sentiment_server.py
```

**Deep Agent** (LangGraph Studio):
```bash
cd deepagent
pip install -r requirements.txt
cp .env.example .env  # add API keys
langgraph dev
```

Open LangSmith Studio and connect to `http://localhost:2024`.

---

## Evals

```bash
cd deepagent
python evals/dataset.py --name customer-intelligence-eval
python evals/dataset.py --name datasetv2 --limit 20
```

Extractor prompt quality is enforced through LangSmith offline eval — not runtime validation. The actionability grader (LLM-as-judge) scores each extractor's output. Prompts are iterated until scores are consistently high.
