"""Keep a ``claude remote-control`` server running on the active account.

`cswap auto --remote-control` and the menu bar's auto-switch (with
``remoteControl.enabled`` on) wrap the auto-switch engine's ``on_event`` with
:meth:`RemoteControlSupervisor.on_event`. A real switch restarts the server at
once; every other event calls :meth:`RemoteControlSupervisor.ensure`, which
starts it when it is not running, restarts it when it has exited, and restarts
it when the default login now names another account (``(email, org uuid)``
from the default profile's ``.claude.json``) than the one it was started
under. That last check is what catches a `cswap switch` or a `/login` made
outside the engine, within one poll interval; the menu bar also calls
``ensure`` right after a switch made from its menu.

The server is plain ``claude remote-control`` on the default login, so it
runs as whichever account is active: ``CLAUDE_CONFIG_DIR``, the auth override
variables and the credential-store override are removed from its environment
(see ``session.AUTH_OVERRIDE_ENV_VARS``). It is one long-lived child started
rarely, so it goes through ``subprocess.Popen``; ``spawn`` exists for the
frequent short helpers whose forks print the MallocStackLogging line (#517),
and that line, should it appear here, lands once on stderr per start. It
stays in cswap's process group, so launchd stopping the menu bar stops the
server with it.

A conversation belongs to the account that started it. On start the server
reattaches the conversation named by ``bridge-pointer.json`` in Claude Code's
project folder for the served directory, and a server for another account
replaces that pointer with a new conversation of its own. So before the
server stops, the pointer is saved under the account it ran as
(``<state_dir>/pointers``), and before a server starts, that account's saved
pointer is put back: switching away and back reattaches the account's last
conversation instead of starting a new one. Only the last conversation per
account and folder is kept.

``<state_dir>/server.pid`` names the running server. A server left behind by
a cswap that was killed outright still serves the folder, and Claude Code
refuses a second server for it, so :meth:`start` stops a server the file
names (when that process is still ``claude remote-control``) first.

A server that keeps exiting is restarted at most once per
``RESTART_BACKOFF_SECONDS``, with a warning, instead of in a tight loop.
Account changes are not held back by that limit. :meth:`stop` terminates the
child, kills it after ``STOP_TIMEOUT_SECONDS``, and ends supervision: events
that arrive afterwards start nothing.

Measured with Claude Code 2.1.348 on macOS: the server refuses a folder whose
workspace trust was never accepted ("Workspace not trusted"), and a folder
already served by another server ("already being served by another `claude
remote-control` instance"); it runs with no terminal, stdin from /dev/null;
it starts one ``claude --print --sdk-url ...`` child per conversation, and
SIGTERM to the server ends those children, which can take more than five
seconds; on start it reattaches the conversation ``bridge-pointer.json``
names (``sessionId``), also one written while it was stopped.
"""

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from claude_swap import spawn
from claude_swap.exceptions import SessionError
from claude_swap.fsutil import atomic_write_text
from claude_swap.paths import get_default_claude_config_home
from claude_swap.printer import dimmed, warning
from claude_swap.session import (
    AUTH_OVERRIDE_ENV_VARS,
    CREDENTIAL_STORE_ENV_VAR,
    SessionManager,
)

RESTART_BACKOFF_SECONDS = 60.0
STOP_TIMEOUT_SECONDS = 15.0
POINTER_FILE = "bridge-pointer.json"

_logger = logging.getLogger("claude-swap")


def _process_command(pid: int) -> str | None:
    """The command line of ``pid``, or None when no such process runs."""
    if os.name != "posix":
        return None
    try:
        result = spawn.run(
            ["ps", "-o", "command=", "-p", str(pid)],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


class RemoteControlSupervisor:
    """One ``claude remote-control`` child, kept on the active account.

    ``stdout`` is handed to ``Popen``: None inherits cswap's, ``sys.stderr``
    keeps the server's output off a ``--json`` stream. ``state_dir`` holds
    the pid file and the saved pointers; None keeps neither. Safe to call
    from the engine thread and the menu bar's main thread at once.
    """

    def __init__(
        self,
        extra_args: list[str] | None = None,
        *,
        stdout=None,
        cwd: str | None = None,
        state_dir: Path | None = None,
        projects_dir: Path | None = None,
        identity: Callable[[], tuple[str, str] | None] = SessionManager._default_login_identity,
        popen=None,
        process_command: Callable[[int], str | None] = _process_command,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.extra_args = list(extra_args or [])
        self.stdout = stdout
        self.cwd = cwd
        self.state_dir = state_dir
        self.projects_dir = projects_dir or get_default_claude_config_home() / "projects"
        self._identity = identity
        self._popen = popen or subprocess.Popen
        self._process_command = process_command
        self._clock = clock
        self._lock = threading.Lock()
        self._proc = None
        self._started_identity: tuple[str, str] | None = None
        self._started_at: float | None = None
        self._stopped = False
        self._backoff_warned = False

    def start(self) -> None:
        """Start the server under the current identity, after stopping one a
        killed cswap left behind. Raises ``SessionError`` when ``claude`` is
        not on PATH."""
        with self._lock:
            if self._stopped or self._running():
                return
            self._stop_leftover()
            self._spawn(self._identity())

    def ensure(self, identity: tuple[str, str] | None = None) -> None:
        """Start, or restart, the server when it is not running on ``identity``
        (read from the default login when omitted)."""
        with self._lock:
            if self._stopped:
                return
            if identity is None:
                identity = self._identity()
            # An unreadable config mid-write says nothing about the account.
            changed = identity is not None and identity != self._started_identity
            if self._running() and not changed:
                return
            if not changed and self._too_soon():
                if not self._backoff_warned:
                    self._backoff_warned = True
                    self._warn(
                        "claude remote-control keeps exiting; retrying at most "
                        f"once every {RESTART_BACKOFF_SECONDS:.0f}s"
                    )
                return
            self._terminate()
            self._spawn(identity or self._identity())

    def restart(self) -> None:
        """Restart the server under the current identity."""
        with self._lock:
            if self._stopped:
                return
            self._terminate()
            self._spawn(self._identity())

    def stop(self) -> None:
        """Stop the server and end supervision. Idempotent."""
        with self._lock:
            self._stopped = True
            self._terminate()

    def on_event(self, event) -> None:
        """Engine ``on_event`` hook. Never raises: the engine reports a
        raising callback as a failed tick."""
        if event.kind == "switch" and not getattr(event, "dry_run", False):
            try:
                self.restart()
            except Exception as e:
                self._warn(f"claude remote-control: {e}")
        else:
            self.check()

    def check(self) -> None:
        """:meth:`ensure` that never raises, for a callback or a thread."""
        try:
            self.ensure()
        except Exception as e:
            self._warn(f"claude remote-control: {e}")

    def _running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _too_soon(self) -> bool:
        return (
            self._started_at is not None
            and self._clock() - self._started_at < RESTART_BACKOFF_SECONDS
        )

    def _spawn(self, identity: tuple[str, str] | None) -> None:
        claude_bin = shutil.which("claude")
        if not claude_bin:
            raise SessionError(
                "'claude' was not found on PATH. Install Claude Code first."
            )
        dropped = {"CLAUDE_CONFIG_DIR", *AUTH_OVERRIDE_ENV_VARS, CREDENTIAL_STORE_ENV_VAR}
        env = {k: v for k, v in os.environ.items() if k not in dropped}
        self._restore_pointer(identity)
        self._started_at = self._clock()
        self._started_identity = identity
        self._proc = self._popen(
            [claude_bin, "remote-control", *self.extra_args],
            env=env,
            stdout=self.stdout,
            cwd=self.cwd,
        )
        self._backoff_warned = False
        self._write_pid(self._proc.pid)
        who = identity[0] if identity else "the default login"
        _logger.info("remote-control started (pid %s) for %s", self._proc.pid, who)
        print(dimmed(f"Remote Control started for {who}"), file=sys.stderr, flush=True)

    def _terminate(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self._clear_pid(proc.pid)
        self._save_pointer(self._started_identity)

    # ---- leftover server ------------------------------------------------

    def _pid_path(self) -> Path | None:
        return self.state_dir / "server.pid" if self.state_dir else None

    def _write_pid(self, pid: int) -> None:
        path = self._pid_path()
        if path is not None:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            atomic_write_text(path, f"{pid}\n")

    def _clear_pid(self, pid: int) -> None:
        path = self._pid_path()
        if path is not None and self._read_pid() == pid:
            path.unlink(missing_ok=True)

    def _read_pid(self) -> int | None:
        path = self._pid_path()
        try:
            return int(path.read_text().strip()) if path else None
        except (OSError, ValueError):
            return None

    def _stop_leftover(self) -> None:
        pid = self._read_pid()
        if pid is None:
            return
        command = self._process_command(pid)
        if command is not None and "remote-control" in command:
            self._warn(f"stopping a claude remote-control (pid {pid}) left running")
            self._signal_and_wait(pid)
        self._pid_path().unlink(missing_ok=True)

    def _signal_and_wait(self, pid: int) -> None:
        try:
            os.kill(pid, signal.SIGTERM)
            deadline = self._clock() + STOP_TIMEOUT_SECONDS
            while self._clock() < deadline and self._process_command(pid) is not None:
                time.sleep(0.2)
            if self._process_command(pid) is not None:
                os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    # ---- conversation pointer per account -------------------------------

    def _pointer_path(self) -> Path | None:
        """Claude Code's pointer for the served folder, found by its ``dir``."""
        served = os.path.realpath(self.cwd or os.getcwd())
        for path in self.projects_dir.glob(f"*/{POINTER_FILE}"):
            try:
                if os.path.realpath(json.loads(path.read_text()).get("dir", "")) == served:
                    return path
            except (OSError, ValueError, AttributeError):
                continue
        return None

    def _saved_pointer_path(self, identity: tuple[str, str] | None) -> Path | None:
        if self.state_dir is None or identity is None:
            return None
        served = os.path.realpath(self.cwd or os.getcwd())
        name = re.sub(r"[^A-Za-z0-9@._-]", "_", f"{identity[0]}__{identity[1]}__{served}")
        return self.state_dir / "pointers" / f"{name}.json"

    def _save_pointer(self, identity: tuple[str, str] | None) -> None:
        saved = self._saved_pointer_path(identity)
        pointer = self._pointer_path() if saved else None
        if pointer is None:
            return
        try:
            saved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            atomic_write_text(
                saved, json.dumps({"path": str(pointer), "pointer": json.loads(pointer.read_text())})
            )
        except (OSError, ValueError) as e:
            _logger.warning("remote-control: could not save the conversation pointer: %s", e)

    def _restore_pointer(self, identity: tuple[str, str] | None) -> None:
        saved = self._saved_pointer_path(identity)
        if saved is None or not saved.exists():
            return
        try:
            record = json.loads(saved.read_text())
            atomic_write_text(Path(record["path"]), json.dumps(record["pointer"]), mode=0o644)
        except (OSError, ValueError, KeyError, TypeError) as e:
            _logger.warning("remote-control: could not restore the conversation pointer: %s", e)

    @staticmethod
    def _warn(message: str) -> None:
        _logger.warning(message)
        warning(message, file=sys.stderr)
