import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

DEFAULT_DATASET_NAME = "customer-intelligence-eval"
POSTS_PATH = Path(__file__).parent.parent / "data" / "posts.json"


def load_posts(limit: int | None = None) -> dict:
    with open(POSTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if limit is not None:
        data = dict(data)
        data["posts"] = data["posts"][:limit]
    return data


def create_or_get_dataset(client: Client, name: str) -> str:
    datasets = {d.name: d for d in client.list_datasets()}
    if name in datasets:
        print(f"Dataset '{name}' already exists — skipping creation.")
        return datasets[name].id

    dataset = client.create_dataset(
        dataset_name=name,
        description="Test queries for evaluating extractor subagent prompt quality.",
    )
    print(f"Created dataset '{name}' (id={dataset.id})")
    return dataset.id


def upload_example(client: Client, dataset_id: str, data: dict) -> None:
    examples = list(client.list_examples(dataset_id=dataset_id))
    existing_queries = {e.inputs.get("query") for e in examples}

    query = data["query"]
    if query in existing_queries:
        print(f"Example for query '{query}' already exists — skipping.")
        return

    client.create_examples(
        dataset_id=dataset_id,
        inputs=[{"query": query, "posts": data["posts"]}],
    )
    print(f"Uploaded example for query '{query}' ({len(data['posts'])} posts).")


def main():
    parser = argparse.ArgumentParser(description="Upload a dataset example to LangSmith.")
    parser.add_argument("--name", default=DEFAULT_DATASET_NAME, help="Dataset name in LangSmith.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of posts to include.")
    args = parser.parse_args()

    client = Client()
    data = load_posts(limit=args.limit)
    dataset_id = create_or_get_dataset(client, name=args.name)
    upload_example(client, dataset_id, data)
    print("Done.")


if __name__ == "__main__":
    main()
