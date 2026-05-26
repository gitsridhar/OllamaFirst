# Agentic AI with Local Ollama (Python)

This project demonstrates a simple **agentic AI** in Python connected to a local Ollama-hosted LLM.

The agent can:
- reason step-by-step,
- choose from available tools,
- run a tool,
- observe tool output,
- continue until it can produce a final answer.

## Prerequisites

- macOS/Linux/Windows
- Python 3.9+
- [Ollama](https://ollama.com/) installed and running locally
- At least one pulled model (example: `llama3.2:latest`)

Example:

```bash
ollama pull llama3.2:latest
ollama run llama3.2:latest
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Interactive mode:

```bash
python main.py --model llama3.2:latest
```

One-shot mode:

```bash
python main.py --model llama3.2:latest --prompt "What time is it and add 23 + 19?"
```

Web UI mode (FastAPI + simple chat page):

```bash
uvicorn web_app:app --reload --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

Web UI includes:
- conversation persistence by `session_id` (stored on disk),
- model selector dropdown (loaded from local Ollama models),
- streamed assistant output rendered incrementally in chat.

## Environment Variables

- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `OLLAMA_MODEL` (default: `llama3.2:latest`)
- `AGENT_NOTES_PATH` (default: `notes/agent_notes.md`)
- `CHAT_SESSIONS_DIR` (default: `data/sessions`)

## Example Prompts

- `What is the current time and multiply 7 and 8?`
- `Remember this note: call mom at 7 PM`
- `List all notes you have saved`

## Files

- `main.py`: CLI and interactive loop
- `src/agentic_ollama/agent.py`: core tool-using agent loop
- `src/agentic_ollama/ollama_client.py`: Ollama REST client
- `src/agentic_ollama/tools.py`: built-in tools and schemas
- `web_app.py`: FastAPI server with browser chat UI
