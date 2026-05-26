import json
from typing import Any, Dict, List, Optional

import requests
from requests import HTTPError


class OllamaClient:
    """Lightweight client for Ollama's local REST API."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_models(self) -> List[str]:
        response = requests.get(f"{self.base_url}/api/tags", timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    def _fallback_generate(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        format_json: bool,
        options: Optional[Dict[str, Any]],
    ) -> str:
        prompt_parts: List[str] = []
        for msg in messages:
            role = msg.get("role", "user").upper()
            content = msg.get("content", "")
            prompt_parts.append(f"{role}: {content}")
        prompt_parts.append("ASSISTANT:")

        payload: Dict[str, Any] = {
            "model": model,
            "prompt": "\n\n".join(prompt_parts),
            "stream": False,
        }
        if format_json:
            payload["format"] = "json"
        if options:
            payload["options"] = options

        response = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )
        try:
            response.raise_for_status()
        except HTTPError as exc:
            if response.status_code == 404:
                return self._fallback_openai_chat(
                    model,
                    messages,
                    format_json=format_json,
                    options=options,
                )
            raise exc

        data = response.json()
        output = data.get("response", "")
        return output if isinstance(output, str) else json.dumps(output)

    def _fallback_openai_chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        format_json: bool,
        options: Optional[Dict[str, Any]],
    ) -> str:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if format_json:
            payload["response_format"] = {"type": "json_object"}
        if options and "temperature" in options:
            payload["temperature"] = options["temperature"]

        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()

        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            return ""

        message = choices[0].get("message", {})
        content = message.get("content", "")
        return content if isinstance(content, str) else json.dumps(content)

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        format_json: bool = False,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if format_json:
            payload["format"] = "json"
        if options:
            payload["options"] = options

        response = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        try:
            response.raise_for_status()
        except HTTPError as exc:
            if response.status_code == 404:
                return self._fallback_generate(
                    model,
                    messages,
                    format_json=format_json,
                    options=options,
                )
            raise exc

        data = response.json()
        message = data.get("message", {})
        content = message.get("content", "")
        if not isinstance(content, str):
            return json.dumps(content)
        return content
