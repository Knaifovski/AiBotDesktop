from __future__ import annotations

import json

from voice_assistant.config import SessionConfig
from voice_assistant.sessions import JsonlSessionStore, NullSessionStore, SessionManager


class Clock:
    def __init__(self, t: float = 1_700_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_manager(**kw) -> tuple[SessionManager, Clock]:
    clock = Clock()
    cfg = SessionConfig(persist_history=False, **kw)
    return SessionManager(cfg, clock=clock, store=NullSessionStore()), clock


def test_history_and_context_building():
    sm, _ = make_manager()
    sm.add_user("привет")
    sm.add_assistant("привет!")
    sm.add_user("как дела?")
    msgs = sm.build_messages("SYSTEM")
    assert msgs[0] == {"role": "system", "content": "SYSTEM"}
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant", "user"]
    assert msgs[-1]["content"] == "как дела?"


def test_idle_timeout_starts_new_session():
    sm, clock = make_manager(idle_timeout_min=20)
    sm.add_user("привет")
    sm.add_assistant("привет!")
    sid = sm.current.id
    clock.t += 19 * 60
    assert sm.check_idle_timeout() is False
    clock.t += 2 * 60
    assert sm.check_idle_timeout() is True
    assert sm.current.id != sid or sm.current.messages == []
    assert sm.current.messages == []


def test_no_timeout_on_empty_session():
    sm, clock = make_manager()
    clock.t += 10_000
    assert sm.check_idle_timeout() is False


def test_context_trimming_by_turns():
    sm, _ = make_manager(max_turns=4, max_chars=100_000)
    for i in range(6):
        sm.add_user(f"вопрос {i}")
        sm.add_assistant(f"ответ {i}")
    ctx = sm.select_context()
    assert len(ctx) == 4
    assert [m.content for m in ctx] == ["вопрос 4", "ответ 4", "вопрос 5", "ответ 5"]
    assert ctx[0].role == "user"


def test_context_trimming_by_chars_keeps_leading_user():
    sm, _ = make_manager(max_turns=50, max_chars=500)
    sm.add_user("a" * 150)
    sm.add_assistant("b" * 150)
    sm.add_user("c" * 150)
    sm.add_assistant("d" * 150)
    ctx = sm.select_context()
    # с конца влезают d(150) + c(150) + b(150) = 450; a не влезает (600 > 500),
    # ведущее сообщение assistant отбрасывается
    assert [m.content for m in ctx] == ["c" * 150, "d" * 150]
    assert ctx[0].role == "user"


def test_rollback_last_user():
    sm, _ = make_manager()
    sm.add_user("вопрос")
    sm.rollback_last_user()
    assert sm.current.messages == []
    sm.add_user("вопрос")
    sm.add_assistant("ответ")
    sm.rollback_last_user()  # последний — assistant, ничего не делаем
    assert len(sm.current.messages) == 2


def test_jsonl_persistence_and_restore(tmp_path):
    store = JsonlSessionStore(tmp_path)
    sm = SessionManager(SessionConfig(persist_history=True, history_dir=str(tmp_path)), store=store)
    sm.add_user("привет")
    sm.add_assistant("здорово")
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    records = [json.loads(x) for x in files[0].read_text(encoding="utf-8").splitlines()]
    assert records[0]["event"] == "session_start"
    assert {"role": "user", "content": "привет"} in [{"role": r.get("role"), "content": r.get("content")} for r in records]

    # восстановление последней сессии
    sm2 = SessionManager(
        SessionConfig(persist_history=True, history_dir=str(tmp_path), restore_last_session=True),
        store=JsonlSessionStore(tmp_path),
    )
    assert [(m.role, m.content) for m in sm2.current.messages] == [("user", "привет"), ("assistant", "здорово")]
    assert sm2.current.id == sm.current.id


def test_session_ids_unique_within_same_second(tmp_path):
    store = JsonlSessionStore(tmp_path)
    sm = SessionManager(SessionConfig(persist_history=True, history_dir=str(tmp_path)), store=store)
    first = sm.current.id
    sm.start_new("test")
    second = sm.current.id
    assert first != second
    assert len(list(tmp_path.glob("*.jsonl"))) == 2
