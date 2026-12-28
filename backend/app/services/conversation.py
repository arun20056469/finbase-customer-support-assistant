"""Session-scoped conversation memory (used only for query rewriting, never as facts)."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from collections import deque
from dataclasses import dataclass, field

from app.config import get_settings


@dataclass
class Conversation:
    turns: deque[dict[str, str]] = field(default_factory=deque)
    last_seen: float = field(default_factory=time.monotonic)


class ConversationStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, Conversation] = {}

    def new_id(self) -> str:
        return f"conv_{uuid.uuid4().hex[:12]}"

    def _purge_expired(self, ttl_seconds: float) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._sessions.items() if now - v.last_seen > ttl_seconds]
        for k in expired:
            del self._sessions[k]

    def get_history(self, conversation_id: str, max_turns: int | None = None) -> list[dict[str, str]]:
        settings = get_settings()
        with self._lock:
            self._purge_expired(settings.conversation_ttl_minutes * 60)
            conv = self._sessions.get(conversation_id)
            if not conv:
                return []
            conv.last_seen = time.monotonic()
            limit = max_turns or settings.conversation_max_turns
            return list(conv.turns)[-limit:]

    def add_turn(self, conversation_id: str, role: str, content: str) -> None:
        settings = get_settings()
        with self._lock:
            conv = self._sessions.setdefault(conversation_id, Conversation())
            conv.turns.append(
                {
                    "role": role,
                    "content": content,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )
            while len(conv.turns) > settings.conversation_max_turns * 2:
                conv.turns.popleft()
            conv.last_seen = time.monotonic()

    def delete(self, conversation_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(conversation_id, None) is not None


conversation_store = ConversationStore()
