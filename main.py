import argparse
import os
import sys

from requests import RequestException

from src.agentic_ollama import Agent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Agentic AI demo with a local Ollama model.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_MODEL", "llama3.2:latest"),
        help="Ollama model name (default: OLLAMA_MODEL or llama3.2:latest)",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama base URL (default: OLLAMA_BASE_URL or http://localhost:11434)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum agent reasoning steps.",
    )
    parser.add_argument(
        "--prompt",
        help="Run one prompt and exit.",
    )
    parser.add_argument(
        "--notes-path",
        default=os.getenv("AGENT_NOTES_PATH", "notes/agent_notes.md"),
        help="File path where remember_note stores notes.",
    )
    return parser


def run_once(agent: Agent, prompt: str) -> int:
    try:
        result = agent.run(prompt)
    except RequestException as exc:
        print("Request to Ollama failed while processing the prompt.")
        print(f"Details: {exc}")
        return 1

    print(f"Answer: {result.answer}")
    print(f"Steps: {result.steps}")
    return 0


def run_repl(agent: Agent) -> int:
    print("Agentic Ollama demo")
    print("Type 'exit' to quit.")

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0

        try:
            result = agent.run(user_input)
        except RequestException as exc:
            print("\nAgent> Request to Ollama failed.")
            print(f"Details: {exc}")
            continue

        print(f"\nAgent> {result.answer}")
        print(f"(steps: {result.steps})")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    agent = Agent(
        model=args.model,
        base_url=args.base_url,
        max_steps=args.max_steps,
        notes_path=args.notes_path,
    )

    try:
        agent.client.list_models()
    except RequestException as exc:
        print("Could not connect to Ollama server.")
        print(f"Details: {exc}")
        print("Ensure Ollama is running: ollama serve")
        return 1

    if args.prompt:
        return run_once(agent, args.prompt)
    return run_repl(agent)


if __name__ == "__main__":
    sys.exit(main())
