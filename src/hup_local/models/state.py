from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AssistantState:
    active_projects: list[str] = field(default_factory=list)
    pending_actions: list[str] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
