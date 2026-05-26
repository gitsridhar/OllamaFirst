import json
import os
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from requests import RequestException

from src.agentic_ollama import Agent


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    session_id: str
    model: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    steps: int


class SessionResponse(BaseModel):
    session_id: str
    history: List[ChatMessage] = Field(default_factory=list)


class ModelsResponse(BaseModel):
    models: List[str] = Field(default_factory=list)
    default_model: str


app = FastAPI(title="Agentic Ollama UI")

SESSIONS_DIR = Path(os.getenv("CHAT_SESSIONS_DIR", "data/sessions"))
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

agent = Agent(
    model=os.getenv("OLLAMA_MODEL", "llama3.2:latest"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    notes_path=os.getenv("AGENT_NOTES_PATH", "notes/agent_notes.md"),
)


def _normalize_session_id(session_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)[:128]
    return clean


def _session_path(session_id: str) -> Path:
    clean = _normalize_session_id(session_id)
    if not clean:
        raise HTTPException(status_code=400, detail="invalid session_id")
    return SESSIONS_DIR / f"{clean}.json"


def _load_history(session_id: str) -> List[Dict[str, str]]:
    path = _session_path(session_id)
    if not path.exists():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []

    raw_history = payload.get("history", []) if isinstance(payload, dict) else []
    history: List[Dict[str, str]] = []
    if isinstance(raw_history, list):
        for item in raw_history:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip()
            content = str(item.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                history.append({"role": role, "content": content})
    return history


def _save_history(session_id: str, history: List[Dict[str, str]]) -> None:
    path = _session_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"history": history}, ensure_ascii=True, indent=2), encoding="utf-8")


def _append_exchange(session_id: str, user_message: str, assistant_message: str) -> None:
    history = _load_history(session_id)
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": assistant_message})
    _save_history(session_id, history)


def _token_chunks(text: str) -> List[str]:
    chunks = re.findall(r"\S+\s*", text)
    return chunks if chunks else [text]


def _sse(data: Dict[str, object]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=True)}\n\n"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>Agentic Ollama Chat</title>
  <style>
    :root {
      --bg: #f4f2ed;
      --panel: #fffdf8;
      --ink: #1f1a17;
      --muted: #675f59;
      --brand: #0e6a5b;
      --brand-soft: #d5ece7;
      --line: #d8d0c9;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: ui-rounded, \"SF Pro Rounded\", \"Avenir Next\", \"Trebuchet MS\", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at 10% 20%, #ece6dc 0%, transparent 40%),
        radial-gradient(circle at 90% 0%, #d7e8e3 0%, transparent 35%),
        var(--bg);
      display: grid;
      place-items: center;
      padding: 16px;
    }
    .shell {
      width: min(900px, 100%);
      height: min(90vh, 780px);
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: 0 20px 60px rgba(38, 29, 24, 0.12);
      display: grid;
      grid-template-rows: auto 1fr auto;
      overflow: hidden;
    }
    .head {
      padding: 16px 18px;
      border-bottom: 1px solid var(--line);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .title {
      margin: 0;
      font-size: 1.15rem;
      letter-spacing: 0.01em;
    }
    .tag {
      font-size: 0.8rem;
      color: var(--muted);
      background: #f7f4ef;
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 6px 10px;
      white-space: nowrap;
    }
    .controls {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    select {
      border-radius: 10px;
      border: 1px solid var(--line);
      padding: 7px 10px;
      font: inherit;
      color: inherit;
      background: #fff;
      max-width: 240px;
    }
    .chat {
      padding: 18px;
      overflow-y: auto;
      display: grid;
      align-content: start;
      gap: 12px;
    }
    .msg {
      max-width: min(760px, 90%);
      border-radius: 14px;
      padding: 11px 13px;
      line-height: 1.35;
      border: 1px solid transparent;
      white-space: pre-wrap;
      animation: rise .18s ease-out;
    }
    .user {
      margin-left: auto;
      background: var(--brand);
      color: #fff;
      border-color: #0c5a4d;
    }
    .assistant {
      margin-right: auto;
      background: #fbf9f4;
      border-color: var(--line);
    }
    .meta {
      margin-top: 6px;
      font-size: 0.75rem;
      color: var(--muted);
    }
    .composer {
      border-top: 1px solid var(--line);
      padding: 14px;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      align-items: end;
      background: #fff;
    }
    textarea {
      width: 100%;
      resize: none;
      border-radius: 10px;
      border: 1px solid var(--line);
      padding: 10px 12px;
      font: inherit;
      color: inherit;
      background: #fff;
      min-height: 44px;
      max-height: 180px;
    }
    textarea:focus {
      outline: 2px solid var(--brand-soft);
      border-color: var(--brand);
    }
    button {
      border: 1px solid #0c5a4d;
      background: var(--brand);
      color: #fff;
      border-radius: 10px;
      padding: 10px 16px;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
    }
    button[disabled] {
      opacity: 0.55;
      cursor: not-allowed;
    }
    @keyframes rise {
      from { transform: translateY(6px); opacity: 0.5; }
      to { transform: translateY(0); opacity: 1; }
    }
    @media (max-width: 640px) {
      .shell { height: 94vh; border-radius: 12px; }
      .composer { grid-template-columns: 1fr; }
      button { width: 100%; }
      .msg { max-width: 100%; }
    }
  </style>
</head>
<body>
  <main class=\"shell\">
    <header class=\"head\">
      <h1 class=\"title\">Agentic Ollama Chat</h1>
      <div class=\"controls\">
        <label for=\"model\" class=\"tag\">Model</label>
        <select id=\"model\"></select>
        <div class=\"tag\">Tool-using local AI</div>
      </div>
    </header>

    <section id=\"chat\" class=\"chat\" aria-live=\"polite\"></section>

    <form id=\"form\" class=\"composer\">
      <textarea id=\"input\" rows=\"2\" placeholder=\"Ask something. Example: What time is it and add 23 + 19?\" required></textarea>
      <button id=\"send\" type=\"submit\">Send</button>
    </form>
  </main>

  <script>
    const chatEl = document.getElementById('chat');
    const formEl = document.getElementById('form');
    const inputEl = document.getElementById('input');
    const sendEl = document.getElementById('send');
    const modelEl = document.getElementById('model');

    const history = [];
    const SESSION_KEY = 'agentic_ollama_session_id';
    const MODEL_KEY = 'agentic_ollama_selected_model';

    let sessionId = localStorage.getItem(SESSION_KEY);
    if (!sessionId) {
      sessionId = (window.crypto && window.crypto.randomUUID)
        ? window.crypto.randomUUID()
        : `session-${Date.now()}-${Math.floor(Math.random() * 100000)}`;
      localStorage.setItem(SESSION_KEY, sessionId);
    }

    function addMessage(role, content, steps = null) {
      const wrap = document.createElement('div');
      wrap.className = `msg ${role}`;
      wrap.textContent = content;

      if (role === 'assistant' && steps !== null) {
        const meta = document.createElement('div');
        meta.className = 'meta';
        meta.textContent = `steps: ${steps}`;
        wrap.appendChild(meta);
      }

      chatEl.appendChild(wrap);
      chatEl.scrollTop = chatEl.scrollHeight;
      return wrap;
    }

    function setLoading(loading) {
      sendEl.disabled = loading;
      inputEl.disabled = loading;
      modelEl.disabled = loading;
      sendEl.textContent = loading ? 'Thinking...' : 'Send';
    }

    function populateModels(models, defaultModel) {
      modelEl.innerHTML = '';
      const selected = localStorage.getItem(MODEL_KEY) || defaultModel || '';
      for (const modelName of models) {
        const opt = document.createElement('option');
        opt.value = modelName;
        opt.textContent = modelName;
        if (modelName === selected) {
          opt.selected = true;
        }
        modelEl.appendChild(opt);
      }
      if (!modelEl.value && defaultModel) {
        modelEl.value = defaultModel;
      }
      if (modelEl.value) {
        localStorage.setItem(MODEL_KEY, modelEl.value);
      }
    }

    modelEl.addEventListener('change', () => {
      if (modelEl.value) {
        localStorage.setItem(MODEL_KEY, modelEl.value);
      }
    });

    async function loadModels() {
      const response = await fetch('/api/models');
      if (!response.ok) {
        throw new Error(`models load failed (${response.status})`);
      }
      const data = await response.json();
      populateModels(data.models || [], data.default_model || '');
    }

    async function loadSessionHistory() {
      const response = await fetch(`/api/session/${encodeURIComponent(sessionId)}`);
      if (!response.ok) {
        throw new Error(`session load failed (${response.status})`);
      }
      const data = await response.json();
      const past = Array.isArray(data.history) ? data.history : [];
      for (const item of past) {
        if (!item || !item.role || !item.content) continue;
        addMessage(item.role, item.content);
        history.push({ role: item.role, content: item.content });
      }
    }

    async function streamChat(message) {
      const response = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message,
          session_id: sessionId,
          model: modelEl.value || null
        })
      });

      if (!response.ok || !response.body) {
        const text = await response.text();
        throw new Error(text || `HTTP ${response.status}`);
      }

      const assistantEl = addMessage('assistant', '');
      const contentNode = assistantEl.firstChild;
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let answer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';

        for (const event of events) {
          const line = event.split('\n').find((l) => l.startsWith('data: '));
          if (!line) continue;

          const payload = JSON.parse(line.slice(6));
          if (payload.type === 'token') {
            answer += payload.token || '';
            contentNode.textContent = answer;
            chatEl.scrollTop = chatEl.scrollHeight;
          } else if (payload.type === 'done') {
            answer = payload.answer || answer;
            contentNode.textContent = answer;
            if (typeof payload.steps === 'number') {
              const meta = document.createElement('div');
              meta.className = 'meta';
              meta.textContent = `steps: ${payload.steps}`;
              assistantEl.appendChild(meta);
            }
            return answer;
          } else if (payload.type === 'error') {
            throw new Error(payload.error || 'stream error');
          }
        }
      }

      return answer;
    }

    formEl.addEventListener('submit', async (event) => {
      event.preventDefault();
      const text = inputEl.value.trim();
      if (!text) return;

      addMessage('user', text);
      history.push({ role: 'user', content: text });
      inputEl.value = '';
      setLoading(true);

      try {
        const answer = await streamChat(text);
        history.push({ role: 'assistant', content: answer });
      } catch (err) {
        addMessage('assistant', `Error: ${err.message}`);
      } finally {
        setLoading(false);
        inputEl.focus();
      }
    });

    (async () => {
      try {
        await loadModels();
      } catch (err) {
        addMessage('assistant', `Warning: could not load models (${err.message}).`);
      }

      try {
        await loadSessionHistory();
      } catch (err) {
        addMessage('assistant', `Warning: could not load previous session (${err.message}).`);
      }

      if (history.length === 0) {
        addMessage('assistant', 'Ready. I can use tools like time lookup, math, and note memory.');
      }
    })();
  </script>
</body>
</html>
"""


@app.get("/api/models", response_model=ModelsResponse)
def models() -> ModelsResponse:
    try:
        model_names = agent.client.list_models()
    except RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Could not load models: {exc}") from exc

    default_model = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
    if default_model not in model_names and model_names:
        default_model = model_names[0]

    return ModelsResponse(models=model_names, default_model=default_model)


@app.get("/api/session/{session_id}", response_model=SessionResponse)
def get_session(session_id: str) -> SessionResponse:
    normalized = _normalize_session_id(session_id)
    history = _load_history(normalized)
    parsed = [ChatMessage(role=item["role"], content=item["content"]) for item in history]
    return SessionResponse(session_id=normalized, history=parsed)


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message cannot be empty")

    history = _load_history(payload.session_id)
    try:
        result = agent.run(user_input=message, history=history, model=payload.model)
        _append_exchange(payload.session_id, message, result.answer)
        return ChatResponse(answer=result.answer, steps=result.steps)
    except RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Ollama request failed: {exc}") from exc


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message cannot be empty")

    session_id = _normalize_session_id(payload.session_id)
    if not session_id:
        raise HTTPException(status_code=400, detail="invalid session_id")

    def event_stream():
        history = _load_history(session_id)
        try:
            result = agent.run(user_input=message, history=history, model=payload.model)
            answer = result.answer

            for chunk in _token_chunks(answer):
                yield _sse({"type": "token", "token": chunk})

            _append_exchange(session_id, message, answer)
            yield _sse({"type": "done", "steps": result.steps, "answer": answer})
        except RequestException as exc:
            yield _sse({"type": "error", "error": f"Ollama request failed: {exc}"})

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)
