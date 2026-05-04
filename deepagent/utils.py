import os

_PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def load_prompt(name: str) -> str:
    with open(os.path.join(_PROMPTS_DIR, f"{name}.txt")) as f:
        return f.read().strip()
