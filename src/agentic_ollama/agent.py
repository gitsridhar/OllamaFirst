from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .ollama_client import OllamaClient
from .tools import ToolRegistry


@dataclass
class AgentResult:
    answer: str
    steps: int


class Agent:
    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        max_steps: int = 8,
        notes_path: str = "notes/agent_notes.md",
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.max_steps = max_steps
        self.client = OllamaClient(base_url=base_url)
        self.tools = ToolRegistry(notes_path=Path(notes_path))
        self.temperature = temperature

    def _build_system_prompt(self) -> str:
        tools_json = json.dumps(self.tools.descriptions(), indent=2)
        return (
            "You are a tool-using agent. Use tools when needed and think step-by-step.\n"
            "You MUST always respond in strict JSON with this schema:\n"
            "{\n"
            '  "thought": "short reasoning",\n'
            '  "action": "tool_name OR final",\n'
            '  "action_input": {"any": "json object"},\n'
            '  "final_answer": "only when action is final"\n'
            "}\n"
            "Do not include markdown fences.\n"
            "Available tools:\n"
            f"{tools_json}\n"
            "Rules:\n"
            "- If a tool is needed, set action to that tool name and provide action_input object.\n"
            "- If no tool is needed, set action to final and provide final_answer.\n"
            "- Keep thought concise."
        )

    def _parse_agent_json(self, text: str) -> Dict[str, Any]:
        text = text.strip()
        if not text:
            return {"action": "final", "final_answer": "I could not produce a response."}

        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # Fallback for models that include extra text around JSON.
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last != -1 and last > first:
            candidate = text[first : last + 1]
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

        return {"action": "final", "final_answer": text}

    def run(
        self,
        user_input: str,
        history: Optional[List[Dict[str, str]]] = None,
        model: Optional[str] = None,
    ) -> AgentResult:
        selected_model = model.strip() if isinstance(model, str) and model.strip() else self.model
        messages: List[Dict[str, str]] = [{"role": "system", "content": self._build_system_prompt()}]
        if history:
            for item in history:
                role = str(item.get("role", "")).strip()
                content = str(item.get("content", "")).strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_input})

        for step in range(1, self.max_steps + 1):
            raw = self.client.chat(
                model=selected_model,
                messages=messages,
                format_json=True,
                options={"temperature": self.temperature},
            )
            decision = self._parse_agent_json(raw)

            action = str(decision.get("action", "final")).strip()
            action_input = decision.get("action_input", {})
            if not isinstance(action_input, dict):
                action_input = {}

            messages.append({"role": "assistant", "content": json.dumps(decision)})

            if action.lower() == "final":
                answer = str(decision.get("final_answer", "Done."))
                return AgentResult(answer=answer, steps=step)

            tool_result = self.tools.call(action, action_input)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"TOOL_RESULT name={action} input={json.dumps(action_input)} "
                        f"output={tool_result}"
                    ),
                }
            )

        fallback_messages = messages + [
            {
                "role": "user",
                "content": (
                    "You have enough information. Stop using tools and provide a direct final answer now."
                ),
            }
        ]
        final_text = self.client.chat(
            model=selected_model,
            messages=fallback_messages,
            format_json=False,
            options={"temperature": self.temperature},
        )
        parsed_final = self._parse_agent_json(final_text)
        if str(parsed_final.get("action", "")).strip().lower() == "final":
            final_text = str(parsed_final.get("final_answer", "")).strip()
        else:
            final_text = final_text.strip()

        final_text = final_text or "I could not produce a final answer."
        return AgentResult(answer=final_text, steps=self.max_steps)
