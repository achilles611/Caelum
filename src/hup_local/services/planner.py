from __future__ import annotations

from typing import Any


class PlannerService:
    """Builds a near-term implementation plan from config."""

    def next_steps(self, raw_config: dict[str, Any]) -> list[str]:
        services = raw_config.get("services", {})
        device_count = len(raw_config.get("devices", {}))
        project_roots = raw_config.get("projects", {}).get("roots", [])

        steps = [
            f"Register {device_count} devices in the local assistant registry.",
            "Install and test Ollama on the main PC.",
            "Create a project memory index for your active folders.",
        ]

        if services.get("speech_to_text") == "placeholder":
            steps.append("Choose and wire an offline speech-to-text engine.")

        if services.get("text_to_speech") == "placeholder":
            steps.append("Choose and wire an offline text-to-speech engine.")
        elif services.get("text_to_speech") == "piper":
            steps.append("Install Piper locally and point the config at the executable and voice model.")

        if services.get("vision_capture") == "placeholder":
            steps.append("Connect the webcam and Raspberry Pi camera ingestion pipeline.")

        if project_roots:
            joined_roots = ", ".join(project_roots)
            steps.append(f"Start monitoring project roots: {joined_roots}.")

        return steps
