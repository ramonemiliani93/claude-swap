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
    def __init__(self, argv, pid, env=None, stdout=None, cwd=None, start_new_session=False, hang=False):
        self.argv, self.env, self.stdout = argv, env, stdout
        self.start_new_session = start_new_session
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
        monkeypatch.setattr(remote_control.os, "killpg", self._killpg, raising=False)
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


    def _killpg(self, pgid, sig):
        proc = next(p for p in self.procs if p.pid == pgid)
        if sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.kill()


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


@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")
def test_server_runs_in_its_own_process_group(h):
    h.sup.start()
    assert h.procs[0].start_new_session is True


def test_server_runs_in_the_given_folder(h):
    h.sup.cwd = "/work"
    h.sup.start()
    assert h.procs[0].cwd == "/work"
