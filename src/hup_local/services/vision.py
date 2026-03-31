from __future__ import annotations


class VisionService:
    """Placeholder vision interface for webcam and Pi camera ingestion."""

    def capabilities(self) -> list[str]:
        return [
            "webcam capture",
            "pi camera snapshots",
            "event detection",
            "workspace observation",
        ]
