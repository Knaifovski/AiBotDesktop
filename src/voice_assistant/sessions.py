"""Сессии диалога: история в памяти, обрезка контекста, таймаут бездействия, JSONL-персистенция (FR-4.5–4.12)."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

from .config import SessionConfig


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str
    partial: bool = False


class Session:
    def __init__(self, session_id: str, created_at: float) -> None:
        self.id = session_id
        self.created_at = created_at
        self.last_activity = created_at
        self.messages: list[Message] = []


class SessionStore(Protocol):
    def append_event(self, session_id: str, event: str, **data: object) -> None: ...
    def append_message(self, session_id: str, role: str, content: str, partial: bool = False) -> None: ...
    def load_latest(self) -> tuple[str, list[Message]] | None: ...


class NullSessionStore:
    def append_event(self, session_id: str, event: str, **data: object) -> None:
        return None

    def append_message(self, session_id: str, role: str, content: str, partial: bool = False) -> None:
        return None

    def load_latest(self) -> tuple[str, list[Message]] | None:
        return None


class JsonlSessionStore:
    """Одна сессия — один JSONL-файл в history_dir. Просто, отлаживаемо, без БД."""

    def __init__(self, history_dir: str | Path) -> None:
        self._dir = Path(history_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        return self._dir / f"{session_id}.jsonl"

    def _write(self, session_id: str, record: dict) -> None:
        record = {"ts": datetime.now().isoformat(timespec="seconds"), "session_id": session_id, **record}
        with self._path(session_id).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def append_event(self, session_id: str, event: str, **data: object) -> None:
        self._write(session_id, {"event": event, **data})

    def append_message(self, session_id: str, role: str, content: str, partial: bool = False) -> None:
        rec: dict = {"role": role, "content": content}
        if partial:
            rec["partial"] = True
        self._write(session_id, rec)

    def load_latest(self) -> tuple[str, list[Message]] | None:
        files = sorted(self._dir.glob("*.jsonl"))
        if not files:
            return None
        latest = files[-1]
        messages: list[Message] = []
        try:
            for line in latest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("role") in ("user", "assistant") and isinstance(rec.get("content"), str):
                    messages.append(Message(rec["role"], rec["content"], bool(rec.get("partial", False))))
        except Exception:  # noqa: BLE001 - битый файл не должен мешать старту
            return None
        return latest.stem, messages


class SessionManager:
    def __init__(
        self,
        cfg: SessionConfig,
        *,
        logger: logging.Logger | None = None,
        clock: Callable[[], float] = time.time,
        store: SessionStore | None = None,
    ) -> None:
        self._cfg = cfg
        self._log = logger or logging.getLogger(__name__)
        self._clock = clock
        if store is not None:
            self._store: SessionStore = store
        elif cfg.persist_history:
            self._store = JsonlSessionStore(cfg.history_dir)
        else:
            self._store = NullSessionStore()
        self.current: Session | None = None

        restored = None
        if cfg.restore_last_session and cfg.persist_history:
            try:
                restored = self._store.load_latest()
            except Exception:  # noqa: BLE001
                self._log.exception("Не удалось восстановить последнюю сессию")
        if restored is not None:
            sid, messages = restored
            now = self._clock()
            session = Session(sid, now)
            session.messages = messages
            session.last_activity = now
            self.current = session
            self._store.append_event(sid, "session_restored", messages=len(messages))
            self._log.info("Сессия восстановлена из истории: %s (%d сообщений)", sid, len(messages))
        else:
            self.start_new("startup")

    # --- сессии ---

    def update_config(self, cfg: SessionConfig) -> None:
        self._cfg = cfg

    def _new_session_id(self, now: float) -> str:
        base = datetime.fromtimestamp(now).strftime("%Y%m%d-%H%M%S")
        cur = self.current.id if self.current is not None else ""
        if base != cur:
            return base
        i = 2
        while (self._dir_has(base + f"-{i}")) or (base + f"-{i}") == cur:
            i += 1
        return base + f"-{i}"

    def _dir_has(self, session_id: str) -> bool:
        path = getattr(self._store, "_path", None)
        if path is None:
            return False
        try:
            return path(session_id).exists()
        except Exception:  # noqa: BLE001
            return False

    def start_new(self, reason: str) -> Session:
        now = self._clock()
        sid = self._new_session_id(now)
        self.current = Session(sid, now)
        self._store.append_event(sid, "session_start", reason=reason)
        self._log.info("Сессия: новая %s (причина: %s)", sid, reason)
        return self.current

    def check_idle_timeout(self, now: float | None = None) -> bool:
        """FR-4.6, FR-4.7: если сессия «молчит» дольше таймаута — начинаем новую."""
        cur = self.current
        if cur is None or not cur.messages:
            return False
        now = self._clock() if now is None else now
        if (now - cur.last_activity) >= self._cfg.idle_timeout_min * 60.0:
            self.start_new("timeout")
            self._log.info("Сессия: сброс по таймауту бездействия (%.1f мин)", self._cfg.idle_timeout_min)
            return True
        return False

    def add_user(self, text: str) -> None:
        assert self.current is not None
        self.current.messages.append(Message("user", text))
        self.current.last_activity = self._clock()
        self._store.append_message(self.current.id, "user", text)

    def add_assistant(self, text: str, partial: bool = False) -> None:
        assert self.current is not None
        self.current.messages.append(Message("assistant", text, partial))
        self.current.last_activity = self._clock()
        self._store.append_message(self.current.id, "assistant", text, partial)

    def rollback_last_user(self) -> None:
        """Убрать последнее сообщение пользователя (ход отменён/не удался до ответа)."""
        cur = self.current
        if cur is not None and cur.messages and cur.messages[-1].role == "user":
            cur.messages.pop()
            self._store.append_event(cur.id, "rollback_user")

    # --- контекст для LLM ---

    def select_context(self) -> list[Message]:
        cur = self.current
        if cur is None:
            return []
        selected: list[Message] = []
        total = 0
        for msg in reversed(cur.messages):
            if len(selected) >= self._cfg.max_turns:
                break
            if selected and total + len(msg.content) > self._cfg.max_chars:
                break
            selected.append(msg)
            total += len(msg.content)
        selected.reverse()
        while selected and selected[0].role != "user":
            selected.pop(0)
        return selected

    def build_messages(self, system_prompt: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        msgs += [{"role": m.role, "content": m.content} for m in self.select_context()]
        return msgs
