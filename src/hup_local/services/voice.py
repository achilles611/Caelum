from __future__ import annotations


class VoiceService:
    """Placeholder voice interface for an offline assistant."""

    def capabilities(self) -> list[str]:
        return [
            "wake-word detection",
            "speech-to-text",
            "text-to-speech",
            "speaker routing",
            "piper local voice output",
        ]
