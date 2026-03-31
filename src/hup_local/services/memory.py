from __future__ import annotations

from pathlib import Path


class MemoryService:
    """Very small local note writer used as a placeholder memory backend."""

    def __init__(self, memory_path: Path) -> None:
        self.memory_path = memory_path
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)

    def append_note(self, note: str) -> None:
        with self.memory_path.open("a", encoding="utf-8") as handle:
            handle.write(note.strip() + "\n")
