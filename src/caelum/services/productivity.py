from __future__ import annotations

from datetime import datetime
from pathlib import Path


class ProductivityService:
    """Simple local inbox for notes and tasks."""

    def __init__(self, inbox_path: Path) -> None:
        self.inbox_path = inbox_path
        self.inbox_path.parent.mkdir(parents=True, exist_ok=True)

    def capture_note(self, text: str) -> None:
        self._append_entry(
            prefix="- note",
            text=text,
        )

    def capture_task(self, text: str) -> None:
        self._append_entry(
            prefix="- [ ] task",
            text=text,
        )

    def read_inbox(self) -> str:
        if not self.inbox_path.exists():
            return "Inbox is empty."
        return self.inbox_path.read_text(encoding="utf-8").strip() or "Inbox is empty."

    def _append_entry(self, prefix: str, text: str) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.inbox_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{prefix} @ {timestamp}: {text.strip()}\n")
