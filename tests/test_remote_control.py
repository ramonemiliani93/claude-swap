"""RemoteControlSupervisor: start, restart on switch / identity change /
death with backoff, and stop. Popen is faked; no claude ever runs."""

from __future__ import annotations

import json
import os
import signal
import subprocess

import pytest

from claude_swap import remote_control
from claude_swap.autoswitch import PollEvent, SwitchEvent
from claude_swap.exceptions import SessionError
from claude_swap.remote_control import RemoteControlSupervisor

A = ("a@example.com", "org-a")
B = ("b@example.com", "org-b")
POLL = PollEvent(active=None, headroom={}, threshold=90.0)


class FakeProc:
    def __init__(self, argv, pid, env=None, stdout=None, cwd=None, hang=False):
        self.argv, self.env, self.stdout = argv, env, stdout
        self.cwd = cwd
        self.pid = pid
        self.returncode = None
        self.hang = hang
        self.calls: list[str] = []

    def poll(self):
        return self.returncode

    def terminate(self):
        self.calls.append("terminate")
        if not self.hang:
            self.returncode = -15

    def kill(self):
        self.calls.append("kill")
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("claude", timeout)
        return self.returncode


class Harness:
    def __init__(self, monkeypatch):
        monkeypatch.setattr(remote_control.shutil, "which", lambda _: "/bin/claude")
        self.identity = A
        self.now = 1000.0
        self.procs: list[FakeProc] = []
        self.hang = False
        self.sup = RemoteControlSupervisor(
            ["--name", "laptop"],
            identity=lambda: self.identity,
            popen=self._popen,
            clock=lambda: self.now,
        )

    def _popen(self, argv, **kwargs):
        proc = FakeProc(argv, pid=-(len(self.procs) + 1), hang=self.hang, **kwargs)
        self.procs.append(proc)
        return proc


@pytest.fixture
def h(monkeypatch):
    return Harness(monkeypatch)


def test_start_runs_remote_control_on_the_default_login(h, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/elsewhere")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("CLAUDE_SECURESTORAGE_CONFIG_DIR", "")
    monkeypatch.setenv("KEEP_ME", "1")
    h.sup.start()
    h.sup.start()
    assert len(h.procs) == 1
    proc = h.procs[0]
    assert proc.argv == ["/bin/claude", "remote-control", "--name", "laptop"]
    assert "CLAUDE_CONFIG_DIR" not in proc.env
    assert "ANTHROPIC_API_KEY" not in proc.env
    assert "CLAUDE_SECURESTORAGE_CONFIG_DIR" not in proc.env
    assert proc.env["KEEP_ME"] == "1"


def test_ensure_keeps_a_running_server_on_the_same_account(h):
    h.sup.start()
    h.sup.ensure()
    assert len(h.procs) == 1


def test_ensure_restarts_when_the_account_changes(h):
    h.sup.start()
    h.identity = B
    h.sup.ensure()
    assert len(h.procs) == 2
    assert h.procs[0].calls == ["terminate"]


def test_unreadable_identity_does_not_restart(h):
    h.sup.start()
    h.identity = None
    h.sup.ensure()
    assert len(h.procs) == 1


def test_real_switch_event_restarts_and_dry_run_does_not(h):
    h.sup.start()
    h.sup.on_event(SwitchEvent(trigger="proactive", from_ref=None, to_ref=None, dry_run=True))
    assert len(h.procs) == 1
    h.sup.on_event(SwitchEvent(trigger="proactive", from_ref=None, to_ref=None))
    assert len(h.procs) == 2
    assert h.procs[0].calls == ["terminate"]


def test_dead_server_restarts_with_backoff(h, capsys):
    h.sup.start()
    h.procs[0].returncode = 1
    h.now += 5
    h.sup.on_event(POLL)
    h.sup.on_event(POLL)
    assert len(h.procs) == 1
    assert capsys.readouterr().err.count("keeps exiting") == 1
    h.now += remote_control.RESTART_BACKOFF_SECONDS
    h.sup.on_event(POLL)
    assert len(h.procs) == 2


def test_account_change_is_not_held_back_by_the_backoff(h):
    h.sup.start()
    h.procs[0].returncode = 1
    h.identity = B
    h.sup.ensure()
    assert len(h.procs) == 2


def test_stop_is_idempotent_and_ends_supervision(h):
    h.sup.start()
    h.sup.stop()
    h.sup.stop()
    assert h.procs[0].calls == ["terminate"]
    h.sup.on_event(POLL)
    h.sup.on_event(SwitchEvent(trigger="proactive", from_ref=None, to_ref=None))
    h.sup.start()
    assert len(h.procs) == 1


def test_stop_kills_after_the_timeout(h):
    h.hang = True
    h.sup.start()
    h.sup.stop()
    assert h.procs[0].calls == ["terminate", "kill"]


def test_missing_claude_raises_on_start_and_never_from_on_event(h, monkeypatch, capsys):
    monkeypatch.setattr(remote_control.shutil, "which", lambda _: None)
    with pytest.raises(SessionError):
        h.sup.start()
    h.sup.on_event(POLL)
    assert "not found on PATH" in capsys.readouterr().err


def test_default_identity_reads_the_default_login(temp_home, monkeypatch):
    (temp_home / ".claude.json").write_text(
        json.dumps({"oauthAccount": {"emailAddress": "a@example.com", "organizationUuid": "org-a"}})
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(temp_home / "other"))
    assert RemoteControlSupervisor()._identity() == A


def test_server_runs_in_the_given_folder(h):
    h.sup.cwd = "/work"
    h.sup.start()
    assert h.procs[0].cwd == "/work"


def _pointer(projects, served, session):
    folder = projects / "-served"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "bridge-pointer.json"
    path.write_text(json.dumps({"sessionId": session, "dir": str(served)}))
    return path


def test_switching_back_reattaches_the_accounts_last_conversation(h, tmp_path):
    served = tmp_path / "work"
    served.mkdir()
    projects = tmp_path / "projects"
    h.sup.cwd = str(served)
    h.sup.state_dir = tmp_path / "state"
    h.sup.projects_dir = projects
    h.sup.start()
    pointer = _pointer(projects, served, "session_a")  # the server under A writes it
    h.identity = B
    h.sup.ensure()
    assert json.loads(pointer.read_text())["sessionId"] == "session_a"  # B has nothing saved
    _pointer(projects, served, "session_b")  # the server under B replaces it
    h.identity = A
    h.sup.ensure()
    assert json.loads(pointer.read_text())["sessionId"] == "session_a"
    h.identity = B
    h.sup.ensure()
    assert json.loads(pointer.read_text())["sessionId"] == "session_b"


def test_a_pointer_for_another_folder_is_not_touched(h, tmp_path):
    projects = tmp_path / "projects"
    other = _pointer(projects, tmp_path / "elsewhere", "session_x")
    h.sup.cwd = str(tmp_path)
    h.sup.state_dir = tmp_path / "state"
    h.sup.projects_dir = projects
    h.sup.start()
    h.identity = B
    h.sup.ensure()
    assert not list((tmp_path / "state").glob("pointers/*"))
    assert json.loads(other.read_text())["sessionId"] == "session_x"


def test_start_stops_a_leftover_server_named_by_the_pid_file(h, tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    (state / "server.pid").write_text("777\n")
    alive = {777: "/usr/local/bin/claude remote-control"}
    signals = []

    def kill(pid, sig):
        signals.append((pid, sig))
        alive.pop(pid, None)

    monkeypatch.setattr(remote_control.os, "kill", kill)
    h.sup.state_dir = state
    h.sup._process_command = alive.get
    h.sup.start()
    assert signals == [(777, signal.SIGTERM)]
    assert (state / "server.pid").read_text().strip() == str(h.procs[0].pid)


def test_a_pid_file_naming_another_program_stops_nothing(h, tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    (state / "server.pid").write_text("777\n")
    monkeypatch.setattr(remote_control.os, "kill", lambda *a: pytest.fail("signalled"))
    h.sup.state_dir = state
    h.sup._process_command = {777: "/usr/bin/vim"}.get
    h.sup.start()
    assert len(h.procs) == 1


def test_stop_removes_the_pid_file(h, tmp_path):
    h.sup.state_dir = tmp_path / "state"
    h.sup.start()
    h.sup.stop()
    assert not (tmp_path / "state" / "server.pid").exists()
