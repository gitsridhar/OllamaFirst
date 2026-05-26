from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List


@dataclass
class Tool:
    name: str
    description: str
    schema: Dict[str, Any]
    handler: Callable[[Dict[str, Any]], str]


class ToolRegistry:
    def __init__(self, notes_path: Path) -> None:
        self.notes_path = notes_path
        self._tools: Dict[str, Tool] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            Tool(
                name="get_current_time",
                description="Get current local date and time.",
                schema={"type": "object", "properties": {}, "additionalProperties": False},
                handler=lambda _: datetime.now().isoformat(timespec="seconds"),
            )
        )

        self.register(
            Tool(
                name="add_numbers",
                description="Add two numbers.",
                schema={
                    "type": "object",
                    "properties": {
                        "a": {"type": "number"},
                        "b": {"type": "number"},
                    },
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
                handler=lambda data: str(float(data["a"]) + float(data["b"])),
            )
        )

        self.register(
            Tool(
                name="multiply_numbers",
                description="Multiply two numbers.",
                schema={
                    "type": "object",
                    "properties": {
                        "a": {"type": "number"},
                        "b": {"type": "number"},
                    },
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
                handler=lambda data: str(float(data["a"]) * float(data["b"])),
            )
        )

        self.register(
            Tool(
                name="remember_note",
                description="Save a short note in local notes storage.",
                schema={
                    "type": "object",
                    "properties": {
                        "note": {"type": "string"},
                    },
                    "required": ["note"],
                    "additionalProperties": False,
                },
                handler=self._remember_note,
            )
        )

        self.register(
            Tool(
                name="list_notes",
                description="List all saved notes.",
                schema={"type": "object", "properties": {}, "additionalProperties": False},
                handler=self._list_notes,
            )
        )

    def _remember_note(self, data: Dict[str, Any]) -> str:
        note = str(data.get("note", "")).strip()
        if not note:
            return "No note provided."

        self.notes_path.parent.mkdir(parents=True, exist_ok=True)
        with self.notes_path.open("a", encoding="utf-8") as fp:
            fp.write(f"- {note}\n")
        return f"Saved note: {note}"

    def _list_notes(self, _: Dict[str, Any]) -> str:
        if not self.notes_path.exists():
            return "No notes saved yet."

        content = self.notes_path.read_text(encoding="utf-8").strip()
        return content if content else "No notes saved yet."

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def call(self, tool_name: str, payload: Dict[str, Any]) -> str:
        tool = self._tools.get(tool_name)
        if tool is None:
            return f"Unknown tool: {tool_name}"
        try:
            return tool.handler(payload)
        except Exception as exc:  # pragma: no cover - demo guardrail
            return f"Tool error in {tool_name}: {exc}"

    def descriptions(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.schema,
            }
            for tool in self._tools.values()
        ]
