from __future__ import annotations

import json
import logging
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


MAX_STATS_BYTES = 2 * 1024 * 1024
MAX_STATS_LINES = 8000

logger = logging.getLogger(__name__)


class SessionStats:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.session_id = uuid4().hex
        self._recent: deque[dict[str, Any]] = deque(maxlen=4000)
        self._last_level_at = 0.0
        self.load_warning = ""
        try:
            self._load_recent()
        except OSError as error:
            self.load_warning = f"No se pudo leer el historial estadístico: {error}"

    def record(self, event: str, **values: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session_id": self.session_id,
            "event": event,
            **values,
        }
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as output:
            output.write(line + "\n")
        self._recent.append(record)
        if self.path.stat().st_size > MAX_STATS_BYTES:
            self._compact()

    def record_level(self, dbfs: float) -> None:
        now = time.monotonic()
        if now - self._last_level_at < 1.0:
            return
        self._last_level_at = now
        self.record("level", dbfs=round(dbfs, 2))

    def start_new_session(self) -> str:
        previous_session_id = self.session_id
        self.session_id = uuid4().hex
        try:
            self.record("session_view_reset")
        except (OSError, TypeError, ValueError):
            self.session_id = previous_session_id
            raise
        return self.session_id

    def records(self, limit: int = 4000) -> list[dict[str, Any]]:
        return list(self._recent)[-limit:]

    def reload(self) -> None:
        self._recent.clear()
        self._load_recent()

    def _load_recent(self) -> None:
        if not self.path.exists():
            return
        latest_session_id: str | None = None
        with self.path.open("rb") as source:
            recent_lines = deque(enumerate(source, start=1), maxlen=MAX_STATS_LINES)
            for line_number, line in recent_lines:
                try:
                    value = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    logger.warning(
                        "Se ignora línea inválida %s de %s",
                        line_number,
                        self.path,
                    )
                    continue
                if isinstance(value, dict):
                    self._recent.append(value)
                    session_id = value.get("session_id")
                    if isinstance(session_id, str) and session_id:
                        latest_session_id = session_id
        if latest_session_id is not None:
            self.session_id = latest_session_id

    def _compact(self) -> None:
        lines: deque[str] = deque(maxlen=MAX_STATS_LINES)
        with self.path.open("r", encoding="utf-8") as source:
            lines.extend(source)
        total_bytes = sum(len(line.encode("utf-8")) for line in lines)
        while total_bytes > MAX_STATS_BYTES and lines:
            total_bytes -= len(lines.popleft().encode("utf-8"))
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text("".join(lines), encoding="utf-8")
        temporary.replace(self.path)
