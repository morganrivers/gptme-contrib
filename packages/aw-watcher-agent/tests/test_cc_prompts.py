from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from aw_watcher_agent import cc_prompts, core
from aw_watcher_agent.cc_prompts import Prompt, Spaces
from aw_watcher_agent.client import AWClient

T0 = datetime(2026, 11, 10, 9, 0, tzinfo=timezone.utc)


def _ts(minutes: float) -> str:
    return (T0 + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


def _prompt_row(minutes: float, sid: str, cwd: str = "/work/a", **extra) -> dict:
    rec = {
        "type": "user",
        "timestamp": _ts(minutes),
        "sessionId": sid,
        "cwd": cwd,
        "origin": {"kind": "human"},
        "message": {"role": "user", "content": "secret prompt"},
    }
    rec.update(extra)
    return rec


def _write(root: Path, sid: str, rows: list[dict], mode: str = "w") -> Path:
    path = root / "-work" / f"{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    return path


class _Client(AWClient):
    """Applies heartbeats like aw-server: merge into the last event if data is equal and adjacent."""

    def __init__(self):
        super().__init__("http://test")
        self.events: list = []

    def ensure_bucket(self, bid, etype, client_name, host):
        return True

    def heartbeat(self, bucket_id, event, pulsetime):
        last = self.events[-1] if self.events else None
        start = datetime.fromisoformat(event.timestamp)
        if last and last.data == event.data:
            last_end = datetime.fromisoformat(last.timestamp) + timedelta(seconds=last.duration)
            if abs((start - last_end).total_seconds()) <= pulsetime:
                last.duration += event.duration
                return
        self.events.append(event)
        return

    def total(self) -> float:
        return sum(e.duration for e in self.events)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "state_dir", lambda: tmp_path / "state")
    return tmp_path / "projects"


def _run(client, root, minutes_now, **kw):
    return cc_prompts.run(
        client,
        "host",
        projects_dir=root,
        spaces=Spaces({}),
        now=T0 + timedelta(minutes=minutes_now),
        **kw,
    )


def test_parallel_sessions_never_count_a_minute_twice(env):
    # Two sessions prompting in turn over the same 20 minutes: 20 min of work, not 40.
    _write(env, "a", [_prompt_row(m, "a") for m in (0, 10, 20)])
    _write(env, "b", [_prompt_row(m, "b", cwd="/work/b") for m in (5, 15)])
    c = _Client()
    _run(c, env, 120)
    assert c.total() == 20 * 60 + 5 * 60  # 20 min between prompts + 5 min tail of the last
    starts = [e.timestamp for e in c.events]
    assert starts == sorted(starts)
    assert {e.data["session_id"] for e in c.events} == {"a", "b"}
    assert "secret" not in json.dumps([e.to_payload() for e in c.events])


def test_gap_longer_than_limit_gives_only_tail(env):
    _write(env, "a", [_prompt_row(0, "a"), _prompt_row(45, "a")])
    c = _Client()
    _run(c, env, 200)
    assert c.total() == 10 * 60


def test_only_human_prompts_count(env):
    rows = [
        _prompt_row(0, "a"),
        _prompt_row(1, "a", origin={"kind": "task-notification"}),
        _prompt_row(2, "a", isMeta=True),
        _prompt_row(3, "a", isCompactSummary=True),
        _prompt_row(4, "a", isSidechain=True),
        _prompt_row(5, "a", origin=None, message={"content": [{"type": "tool_result"}]}),
        _prompt_row(6, "a", origin=None, message={"content": "[Request interrupted by user]"}),
        {"type": "assistant", "timestamp": _ts(7), "sessionId": "a"},
        _prompt_row(8, "other-session"),  # copied in by a resume: owned by another file
    ]
    _write(env, "a", rows)
    c = _Client()
    _run(c, env, 120)
    # Prompts at 0 and 6 count: 6 min, then the 5 min tail.
    assert c.total() == 11 * 60


def test_incremental_runs_match_one_run(env):
    rows_a = [_prompt_row(m, "a") for m in (0, 4, 30, 33)]
    rows_b = [_prompt_row(m, "b") for m in (2, 31, 80)]
    _write(env, "a", rows_a)
    _write(env, "b", rows_b)
    once = _Client()
    _run(once, env, 300)

    env2 = env.parent / "projects2"
    core_state = core.state_dir()
    inc = _Client()
    for step in range(0, 301, 7):
        now = step
        _write(
            env2,
            "a",
            [
                r
                for r in rows_a
                if (datetime.fromisoformat(r["timestamp"][:-1] + "+00:00") - T0).total_seconds()
                / 60
                <= now
            ],
        )
        _write(
            env2,
            "b",
            [
                r
                for r in rows_b
                if (datetime.fromisoformat(r["timestamp"][:-1] + "+00:00") - T0).total_seconds()
                / 60
                <= now
            ],
        )
        cc_prompts.run(
            inc, "host2", projects_dir=env2, spaces=Spaces({}), now=T0 + timedelta(minutes=now)
        )
    assert core_state.exists()
    assert inc.total() == once.total()
    assert [(e.timestamp, e.duration, e.data) for e in inc.events] == [
        (e.timestamp, e.duration, e.data) for e in once.events
    ]


def test_last_prompt_waits_for_gap_and_recent_successor_waits_to_settle(env):
    _write(env, "a", [_prompt_row(0, "a"), _prompt_row(10, "a")])
    c = _Client()
    _run(c, env, 11)  # successor only 1 min old: both pending
    assert c.events == []
    _run(c, env, 13)  # first span settled; last waits for the 30 min gap
    assert c.total() == 10 * 60
    _run(c, env, 41)
    assert c.total() == 15 * 60


def test_partial_last_row_is_read_once_complete(env):
    path = _write(env, "a", [_prompt_row(0, "a")])
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(_prompt_row(3, "a"))[:20])
    c = _Client()
    _run(c, env, 1)
    text = path.read_text()
    path.write_text(
        text[: text.rfind("\n") + 1] + json.dumps(_prompt_row(3, "a"), separators=(",", ":")) + "\n"
    )
    _run(c, env, 100)
    assert c.total() == 8 * 60


def test_late_prompt_is_dropped_loudly(env, capsys):
    _write(env, "a", [_prompt_row(0, "a"), _prompt_row(10, "a")])
    c = _Client()
    _run(c, env, 50)
    _write(env, "b", [_prompt_row(5, "b")])
    _run(c, env, 60)
    assert "dropped 1 prompt" in capsys.readouterr().err
    assert "dropped 1 prompt" in cc_prompts.log_path().read_text()


def test_event_data_has_space_title_and_phone_source(env):
    rows = [
        {"type": "ai-title", "aiTitle": "Fix login", "sessionId": "a"},
        _prompt_row(0, "a", cwd="/work/client/repo", remoteSourced=True),
        {"type": "custom-title", "customTitle": "Login bug", "sessionId": "a"},
        {"type": "ai-title", "aiTitle": "Later AI title", "sessionId": "a"},
    ]
    _write(env, "a", rows)
    c = _Client()
    cc_prompts.run(
        c,
        "host",
        projects_dir=env,
        spaces=Spaces({"Client": ["/work/client"]}),
        now=T0 + timedelta(minutes=60),
    )
    assert c.events[0].data == {
        "harness": "claude-code",
        "space": "Client",
        "workspace": "/work/client/repo",
        "session_id": "a",
        "title": "Login bug",
        "source": "phone",
    }


def test_spaces_match_folder_and_children_only():
    s = Spaces({"B": ["/home/u/Code/hand-wt*", "/home/u/Documents/baobab"]})
    assert s.of("/home/u/Code/hand-wt") == "B"
    assert s.of("/home/u/Code/hand-wt2/src") == "B"
    assert s.of("/home/u/Documents/baobab/notes") == "B"
    assert s.of("/home/u/Documents/baobabx") == "Other"
    assert s.of("") == "Other"


def test_spaces_load_reads_kb_space_file(tmp_path):
    kb = tmp_path / "kb_space.yaml"
    kb.write_text("name: X\nsession_folders:\n  - ~/Code/x\n")
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'default_space = "Rest"\n[spaces.X]\nkb_space = "{kb}"\nfolders = ["/srv/x"]\n')
    s = Spaces.load(cfg)
    assert s.of("/srv/x/a") == "X"
    assert s.of(str(Path("~/Code/x/sub").expanduser())) == "X"
    assert s.of("/elsewhere") == "Rest"


def test_spans_require_sorted_input():
    a = Prompt(T0, "a", "", False)
    b = Prompt(T0 - timedelta(minutes=1), "a", "", False)
    with pytest.raises(AssertionError):
        cc_prompts.spans([a, b], T0)


def test_failed_post_resumes_without_posting_twice(env, monkeypatch):
    _write(env, "a", [_prompt_row(m, "a") for m in (0, 10, 20, 30)])
    _write(env, "b", [_prompt_row(m, "b") for m in (5, 15)])
    good = _Client()
    cc_prompts.run(
        good, "ref", projects_dir=env, spaces=Spaces({}), now=T0 + timedelta(minutes=200)
    )

    c = _Client()
    real = c.heartbeat
    calls = {"n": 0}

    def flaky(bucket_id, event, pulsetime):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("server down")
        return real(bucket_id, event, pulsetime)

    monkeypatch.setattr(c, "heartbeat", flaky)
    with pytest.raises(OSError):
        _run(c, env, 200)
    assert "posting stopped after 2 of" in cc_prompts.log_path().read_text()
    _run(c, env, 200)
    assert [(e.timestamp, e.duration, e.data) for e in c.events] == [
        (e.timestamp, e.duration, e.data) for e in good.events
    ]
