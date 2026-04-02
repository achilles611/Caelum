from __future__ import annotations

from typing import Any


class PlannerService:
    """Builds a near-term implementation plan from config."""

    def next_steps(
        self,
        raw_config: dict[str, Any],
        runtime_status: dict[str, bool] | None = None,
    ) -> list[str]:
        runtime_status = runtime_status or {}
        services = raw_config.get("services", {})
        device_count = len(raw_config.get("devices", {}))
        project_roots = raw_config.get("projects", {}).get("roots", [])

        steps = [
            f"Register {device_count} devices in the local assistant registry.",
        ]

        if runtime_status.get("ollama_ready"):
            steps.append("Tune the primary and voice Ollama model settings for your preferred speed and quality.")
        else:
            steps.append("Install and test Ollama on the main PC.")

        if runtime_status.get("project_index_ready"):
            steps.append("Use --ask-project and --search-projects against the indexed workspace.")
        else:
            steps.append("Build or refresh the local project index for your active folders.")

        if services.get("speech_to_text") == "placeholder":
            steps.append("Choose and wire an offline speech-to-text engine.")
        elif services.get("speech_to_text") == "whisper.cpp":
            if runtime_status.get("stt_ready"):
                steps.append("Test the headset microphone with the whisper.cpp push-to-talk loop.")
            else:
                steps.append("Install whisper.cpp and confirm the microphone device settings.")

        if services.get("text_to_speech") == "placeholder":
            steps.append("Choose and wire an offline text-to-speech engine.")
        elif services.get("text_to_speech") == "piper":
            if runtime_status.get("tts_ready"):
                steps.append("Tune Piper voice output and decide whether voice replies should always be enabled.")
            else:
                steps.append("Install Piper locally and point the config at the executable and voice model.")

        if services.get("vision_capture") == "placeholder":
            steps.append("Connect the webcam and Raspberry Pi camera ingestion pipeline.")

        if project_roots:
            joined_roots = ", ".join(project_roots)
            steps.append(f"Start monitoring project roots: {joined_roots}.")

        return steps
