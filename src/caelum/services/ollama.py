from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from urllib import error, request


@dataclass
class OllamaResult:
    ok: bool
    content: str
    model: str
    detail: str = ""


class OllamaService:
    """Tiny Ollama HTTP client for local inference."""

    def __init__(self, base_url: str, model: str, timeout_seconds: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        try:
            with request.urlopen(
                f"{self.base_url}/api/tags", timeout=self.timeout_seconds
            ) as response:
                return response.status == 200
        except (error.URLError, TimeoutError, socket.timeout):
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
        timeout_seconds: int | None = None,
        options: dict[str, object] | None = None,
        images: list[str] | None = None,
    ) -> OllamaResult:
        active_model = model or self.model
        active_timeout = timeout_seconds or self.timeout_seconds
        payload = {
            "model": active_model,
            "prompt": prompt,
            "stream": False,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if options:
            payload["options"] = options
        if images:
            payload["images"] = images

        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url=f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=active_timeout) as response:
                parsed = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            return OllamaResult(
                ok=False,
                content="",
                model=active_model,
                detail=f"HTTP {exc.code}: {detail}",
            )
        except (error.URLError, TimeoutError, socket.timeout) as exc:
            return OllamaResult(
                ok=False,
                content="",
                model=active_model,
                detail=str(exc),
            )

        return OllamaResult(
            ok=True,
            content=str(parsed.get("response", "")).strip(),
            model=str(parsed.get("model", active_model)),
        )
