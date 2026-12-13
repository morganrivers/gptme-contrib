"""Claude Code prompt timeline: time a person spent working with Claude Code, never counted twice.

The session tailer (``cc_tailer``) emits one block per session. Parallel sessions overlap,
so summing those blocks counts the same minutes more than once. This module instead puts
the human prompts of all sessions on one timeline. Each prompt owns the time until the
next prompt in any session, if that comes within ``gap_s``; otherwise it owns ``tail_s``.
So every minute belongs to at most one prompt, and per-project sums add up to the total.

A prompt is a transcript row whose ``origin.kind`` is ``human`` (typed, queued or sent
from the phone through Remote Control), a slash command, or an interrupt. Rows written by
tools, task notifications, hooks, other sessions and compaction summaries are not prompts.

The run is incremental: a cursor keeps the byte offset read in each transcript, so a run
from a ``UserPromptSubmit`` hook reads only the new rows. The last prompt stays pending
until the next prompt or until ``gap_s`` has passed, then its event is posted.
"""

from __future__ import annotations

import fnmatch
import hashlib
import itertools
import json
import os
import sqlite3
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import core
from .cc_tailer import _parse_ts, default_projects_dir, transcripts
from .client import AWClient, Event

DEFAULT_GAP_S = 30 * 60
DEFAULT_TAIL_S = 5 * 60
# Transcripts are written a little after the prompt, so a prompt from another session
# can appear on disk after a later one. Spans that end this close to now stay pending.
DEFAULT_SETTLE_S = 120
BUCKET_TYPE = "app.agent.prompts"
RECENT_KEEP = 20000  # prompt keys remembered to drop copies a resumed or forked session repeats
HUMAN_TEXT_PREFIXES = ("[Request interrupted by user", "<command-name>")


def bucket_id(hostname: str) -> str:
    return f"{core.CLIENT_NAME}-prompts_{hostname}"


def config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return Path(base) / core.CLIENT_NAME / "config.toml"


@dataclass(frozen=True)
class Prompt:
    ts: datetime
    session_id: str
    cwd: str
    remote: bool

    @property
    def key(self) -> str:
        # Copies keep the timestamp of the original row; the session may differ (fork).
        return self.ts.isoformat()


class Spaces:
    """Map a working folder to a named space (for example a client) by folder globs.

    Config (``~/.config/aw-watcher-agent/config.toml``)::

        [spaces.Baobab]
        folders = ["~/Code/eval-explorer*"]
        [spaces.AIFTO]
        kb_space = "~/Documents/aifto/kb_space.yaml"   # reads its session_folders list

    A folder matches a glob if it equals it or lies inside it. The first space that
    matches wins; no match gives ``default``.
    """

    def __init__(self, globs: dict[str, list[str]], default: str = "Other") -> None:
        self.globs = {name: [os.path.expanduser(g) for g in gs] for name, gs in globs.items()}
        self.default = default

    @classmethod
    def load(cls, path: Path | None = None) -> Spaces:
        path = path or config_path()
        if not path.exists():
            return cls({})
        if sys.version_info >= (3, 11):
            import tomllib
        else:  # optional dependency on 3.10: pip install 'aw-watcher-agent[spaces]'
            import tomli as tomllib
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
        globs: dict[str, list[str]] = {}
        for name, spec in cfg.get("spaces", {}).items():
            folders = list(spec.get("folders", []))
            if "kb_space" in spec:
                folders += _kb_space_folders(Path(os.path.expanduser(spec["kb_space"])))
            assert folders, f"space {name!r} in {path} has no folders"
            globs[name] = folders
        return cls(globs, cfg.get("default_space", "Other"))

    def of(self, cwd: str) -> str:
        for name, globs in self.globs.items():
            if any(fnmatch.fnmatch(cwd, g) or fnmatch.fnmatch(cwd, g + "/*") for g in globs):
                return name
        return self.default


def _kb_space_folders(path: Path) -> list[str]:
    import yaml  # type: ignore[import-untyped]  # optional: only for kb_space files

    folders = yaml.safe_load(path.read_text(encoding="utf-8")).get("session_folders")
    assert isinstance(folders, list) and folders, f"{path} has no session_folders list"
    return [str(f) for f in folders]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def prompt_from_row(rec: dict[str, Any], owner: str | None) -> Prompt | None:
    """The human prompt in one transcript row, or None."""
    if rec.get("type") != "user" or rec.get("isSidechain") or rec.get("isMeta"):
        return None
    if rec.get("isCompactSummary"):
        return None
    sid = rec.get("sessionId")
    if not isinstance(sid, str) or (owner is not None and sid != owner):
        return None
    origin = rec.get("origin")
    human = isinstance(origin, dict) and origin.get("kind") == "human"
    if not human and origin is None:
        human = _text(rec.get("message", {}).get("content")).startswith(HUMAN_TEXT_PREFIXES)
    ts = _parse_ts(rec.get("timestamp"))
    if not human or ts is None:
        return None
    cwd = rec.get("cwd")
    return Prompt(ts, sid, cwd if isinstance(cwd, str) else "", bool(rec.get("remoteSourced")))


def title_from_row(rec: dict[str, Any]) -> tuple[str, str] | None:
    """(session id, title) from a title row; a custom title outranks the AI title."""
    if rec.get("type") == "custom-title" and rec.get("customTitle"):
        return rec["sessionId"], "!" + rec["customTitle"]
    if rec.get("type") == "ai-title" and rec.get("aiTitle"):
        return rec["sessionId"], rec["aiTitle"]
    return None


@dataclass
class Span:
    prompt: Prompt
    start: datetime
    end: datetime


def spans(
    prompts: list[Prompt],
    now: datetime,
    gap_s: float = DEFAULT_GAP_S,
    tail_s: float = DEFAULT_TAIL_S,
    settle_s: float = DEFAULT_SETTLE_S,
) -> tuple[list[Span], list[Prompt]]:
    """Finished spans of time-sorted prompts, and the prompts still pending.

    A prompt owns the time to the next prompt if that is under ``gap_s`` away, else
    ``tail_s``. A prompt stays pending while its successor is under ``settle_s`` old,
    or, with no successor, until ``gap_s`` has passed.
    """
    assert all(a.ts <= b.ts for a, b in itertools.pairwise(prompts)), "prompts must be sorted"
    gap, tail, settle = (timedelta(seconds=x) for x in (gap_s, tail_s, settle_s))
    done = []
    for i, p in enumerate(prompts):
        nxt = prompts[i + 1].ts if i + 1 < len(prompts) else None
        if nxt is not None and now - nxt >= settle:
            d = nxt - p.ts
            done.append(Span(p, p.ts, p.ts + (d if d < gap else tail)))
        elif nxt is None and now - p.ts >= gap:
            done.append(Span(p, p.ts, p.ts + tail))
        else:
            return done, prompts[i:]
    return done, []


@dataclass
class State:
    offsets: dict[str, int]
    titles: dict[str, str]
    pending: list[dict[str, Any]]
    recent: list[str]
    last_ts: str | None = None

    @classmethod
    def empty(cls) -> State:
        return cls({}, {}, [], [])


def _state_path(server: str, hostname: str) -> Path:
    digest = hashlib.sha256(json.dumps([server.rstrip("/"), hostname]).encode()).hexdigest()
    return core.state_dir() / f"cc-prompts-{digest[:16]}.json"


def _load_state(path: Path) -> State:
    if not path.exists():
        return State.empty()
    return State(**json.loads(path.read_text(encoding="utf-8")))


def _save_state(path: Path, state: State) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(state)), encoding="utf-8")
    tmp.replace(path)


def _prompt_to_json(p: Prompt) -> dict[str, Any]:
    return {"ts": p.ts.isoformat(), "session_id": p.session_id, "cwd": p.cwd, "remote": p.remote}


def _prompt_from_json(d: dict[str, Any]) -> Prompt:
    return Prompt(datetime.fromisoformat(d["ts"]), d["session_id"], d["cwd"], d["remote"])


def log_path() -> Path:
    return core.state_dir() / "cc-prompts.log"


def warn(msg: str) -> None:
    """Print and keep a warning: a hook run in the background has no visible stderr."""
    line = f"{datetime.now(timezone.utc).isoformat()} {msg}"
    print(f"aw-watcher-agent: {msg}", file=sys.stderr)
    log_path().parent.mkdir(parents=True, exist_ok=True)
    with open(log_path(), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_new_rows(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Complete JSON rows after ``offset``, and the offset after the last complete row."""
    size = path.stat().st_size
    if size < offset:
        warn(f"{path} shrank below its cursor; reading it again")
        offset = 0
    if size == offset:
        return [], offset
    with open(path, "rb") as f:
        f.seek(offset)
        chunk = f.read(size - offset)
    end = chunk.rfind(b"\n") + 1  # a partly written last row waits for the next run
    rows = []
    for line in chunk[:end].split(b"\n"):
        # Cheap byte test first: most rows are tool calls and replies, and parsing them is slow.
        if b'"type":"user"' not in line and b'-title"' not in line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            rows.append(rec)
    return rows, offset + end


def collect(files: Iterable[Path], state: State) -> list[Prompt]:
    """New prompts from all transcripts, updating offsets and titles in ``state``."""
    found = []
    files = list(files)
    live = {str(f) for f in files}
    state.offsets = {k: v for k, v in state.offsets.items() if k in live}
    for path in files:
        rows, state.offsets[str(path)] = read_new_rows(path, state.offsets.get(str(path), 0))
        for rec in rows:
            title = title_from_row(rec)
            if title:
                sid, text = title
                if text.startswith("!") or not state.titles.get(sid, "").startswith("!"):
                    state.titles[sid] = text
                continue
            p = prompt_from_row(rec, owner=path.stem)
            if p:
                found.append(p)
    return found


def merge_new(state: State, new: list[Prompt]) -> list[Prompt]:
    """Pending plus new prompts, sorted, without copies or rows older than the posted timeline."""
    seen = set(state.recent)
    last = datetime.fromisoformat(state.last_ts) if state.last_ts else None
    keep = [_prompt_from_json(d) for d in state.pending]
    seen.update(p.key for p in keep)
    late = 0
    for p in sorted(new, key=lambda p: p.ts):
        if p.key in seen:
            continue
        if last and p.ts < last:
            late += 1
            continue
        seen.add(p.key)
        keep.append(p)
    if late:
        warn(f"dropped {late} prompt(s) older than time already posted; their time is not counted")
    return sorted(keep, key=lambda p: p.ts)


def to_event(span: Span, spaces: Spaces, titles: dict[str, str]) -> Event:
    p = span.prompt
    data = {
        "harness": "claude-code",
        "space": spaces.of(p.cwd),
        "workspace": p.cwd,
        "session_id": p.session_id,
        "title": titles.get(p.session_id, "").lstrip("!"),
        "source": "phone" if p.remote else "computer",
    }
    return Event(
        timestamp=span.start.isoformat(),
        duration=(span.end - span.start).total_seconds(),
        data=data,
    )


def run(
    client: AWClient,
    hostname: str,
    *,
    projects_dir: Path | None = None,
    spaces: Spaces | None = None,
    gap_s: float = DEFAULT_GAP_S,
    tail_s: float = DEFAULT_TAIL_S,
    settle_s: float = DEFAULT_SETTLE_S,
    now: datetime | None = None,
) -> int:
    """Read new prompts and post finished spans. Returns the number of spans posted.

    One run at a time: a second run waits for the lock, then reads what the first left.
    """
    state_path = _state_path(client.server, hostname)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(state_path.with_suffix(".lock.sqlite3"), timeout=120)
    try:
        lock.execute("BEGIN IMMEDIATE")
        return _run_locked(
            client,
            hostname,
            state_path,
            projects_dir,
            spaces or Spaces.load(),
            gap_s,
            tail_s,
            settle_s,
            now or datetime.now(timezone.utc),
        )
    finally:
        lock.close()


def _run_locked(
    client, hostname, state_path, projects_dir, spaces, gap_s, tail_s, settle_s, now
) -> int:
    state = _load_state(state_path)
    prompts = merge_new(state, collect(transcripts(projects_dir or default_projects_dir()), state))
    done, _ = spans(prompts, now, gap_s, tail_s, settle_s)
    posted = 0
    try:
        if done:
            bid = bucket_id(hostname)
            client.ensure_bucket(bid, BUCKET_TYPE, core.CLIENT_NAME, hostname)
            # Heartbeats merge back-to-back spans with equal data into one event.
            for span in done:
                client.heartbeat(bid, to_event(span, spaces, state.titles), pulsetime=1.0)
                posted += 1
    except Exception as exc:
        warn(f"posting stopped after {posted} of {len(done)} spans: {exc}; next run resumes")
        raise
    finally:
        # Save exactly what was posted, so a failed run is resumed, never posted twice.
        if posted:
            state.last_ts = done[posted - 1].end.isoformat()
        state.pending = [_prompt_to_json(p) for p in prompts[posted:]]
        state.recent = (state.recent + [s.prompt.key for s in done[:posted]])[-RECENT_KEEP:]
        _save_state(state_path, state)
    return posted


def reset(client: AWClient, hostname: str) -> None:
    """Delete the prompts bucket and the cursor, so the next run rebuilds from all transcripts."""
    bid = bucket_id(hostname)
    if bid in client.buckets():
        client.delete_bucket(bid)
    _state_path(client.server, hostname).unlink(missing_ok=True)
