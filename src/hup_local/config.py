from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AssistantConfig:
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        assistant = self.raw.get("assistant", {})
        return str(assistant.get("name", "Offline Assistant"))

    @property
    def mode(self) -> str:
        assistant = self.raw.get("assistant", {})
        return str(assistant.get("mode", "offline"))

    @property
    def personality_path(self) -> str:
        assistant = self.raw.get("assistant", {})
        return str(assistant.get("personality_path", "caelum personality.rtf"))

    @property
    def ollama_base_url(self) -> str:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return str(ollama.get("base_url", "http://127.0.0.1:11434"))

    @property
    def ollama_model(self) -> str:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return str(ollama.get("model", "llama3.2:3b"))

    @property
    def ollama_timeout_seconds(self) -> int:
        services = self.raw.get("services", {})
        ollama = services.get("ollama", {})
        return int(ollama.get("timeout_seconds", 60))

    @property
    def piper_executable_path(self) -> str:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return str(piper.get("executable_path", ""))

    @property
    def piper_model_path(self) -> str:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return str(piper.get("model_path", ""))

    @property
    def piper_config_path(self) -> str:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return str(piper.get("config_path", ""))

    @property
    def piper_output_dir(self) -> str:
        services = self.raw.get("services", {})
        piper = services.get("piper", {})
        return str(piper.get("output_dir", ""))


def load_config(path: Path) -> AssistantConfig:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing config file at {path}. Copy config/assistant.example.yaml to config/assistant.yaml first."
        )

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    return AssistantConfig(raw=payload)
