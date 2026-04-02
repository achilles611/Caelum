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

    def read_recent(self, max_lines: int = 80) -> str:
        if not self.memory_path.exists():
            return "No memory has been recorded yet."

        with self.memory_path.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()

        if max_lines <= 0:
            max_lines = 80

        recent = "".join(lines[-max_lines:]).strip()
        return recent or "No memory has been recorded yet."
