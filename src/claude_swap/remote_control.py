"""Keep a ``claude remote-control`` server running on the active account.

`cswap auto --remote-control` and the menu bar's auto-switch (with
``remoteControl.enabled`` on) wrap the auto-switch engine's ``on_event`` with
:meth:`RemoteControlSupervisor.on_event`. A real switch restarts the server at
once; every other event calls :meth:`RemoteControlSupervisor.ensure`, which
starts it when it is not running, restarts it when it has exited, and restarts
it when the default login now names another account (``(email, org uuid)``
from the default profile's ``.claude.json``) than the one it was started
under. That last check is what catches a `cswap switch`, a menu bar switch
or a `/login` made outside the engine, within one poll interval.

The server is plain ``claude remote-control`` on the default login, so it
runs as whichever account is active: ``CLAUDE_CONFIG_DIR``, the auth override
variables and the credential-store override are removed from its environment
(see ``session.AUTH_OVERRIDE_ENV_VARS``). It is one long-lived child started
rarely, so it goes through ``subprocess.Popen``; ``spawn`` exists for the
frequent short helpers whose forks print the MallocStackLogging line (#517),
and that line, should it appear here, lands once on stderr per start.

A server that keeps exiting is restarted at most once per
``RESTART_BACKOFF_SECONDS``, with a warning, instead of in a tight loop.
Account changes are not held back by that limit. :meth:`stop` terminates the
child, kills it after ``STOP_TIMEOUT_SECONDS``, and ends supervision: events
that arrive afterwards start nothing.

Measured with Claude Code 2.1.348 on macOS: the server refuses a folder whose
workspace trust was never accepted ("Workspace not trusted"), so the folder
it runs in matters; it runs with no terminal, stdin from /dev/null; it starts
one ``claude --print --sdk-url ...`` child per conversation, and SIGTERM to
the server ends those children too. On POSIX the server gets its own process
group, and the kill after the timeout goes to the whole group so no
conversation child outlives it.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable

from claude_swap.exceptions import SessionError
from claude_swap.printer import dimmed, warning
from claude_swap.session import (
    AUTH_OVERRIDE_ENV_VARS,
    CREDENTIAL_STORE_ENV_VAR,
    SessionManager,
)

RESTART_BACKOFF_SECONDS = 60.0
STOP_TIMEOUT_SECONDS = 5.0

_logger = logging.getLogger("claude-swap")


class RemoteControlSupervisor:
    """One ``claude remote-control`` child, kept on the active account.

    ``stdout`` is handed to ``Popen``: None inherits cswap's, ``sys.stderr``
    keeps the server's output off a ``--json`` stream. Safe to call from the
    engine thread and the menu bar's main thread at once.
    """

    def __init__(
        self,
        extra_args: list[str] | None = None,
        *,
        stdout=None,
        cwd: str | None = None,
        identity: Callable[[], tuple[str, str] | None] = SessionManager._default_login_identity,
        popen=None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.extra_args = list(extra_args or [])
        self.stdout = stdout
        self.cwd = cwd
        self._identity = identity
        self._popen = popen or subprocess.Popen
        self._clock = clock
        self._lock = threading.Lock()
        self._proc = None
        self._started_identity: tuple[str, str] | None = None
        self._started_at: float | None = None
        self._stopped = False
        self._backoff_warned = False

    def start(self) -> None:
        """Start the server under the current identity. Raises
        ``SessionError`` when ``claude`` is not on PATH."""
        with self._lock:
            if self._stopped or self._running():
                return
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
        try:
            if event.kind == "switch" and not getattr(event, "dry_run", False):
                self.restart()
            else:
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
        self._started_at = self._clock()
        self._started_identity = identity
        self._proc = self._popen(
            [claude_bin, "remote-control", *self.extra_args],
            env=env,
            stdout=self.stdout,
            cwd=self.cwd,
            # Own process group, so stopping also ends the per-conversation
            # sessions the server spawns (POSIX only).
            start_new_session=os.name == "posix",
        )
        self._backoff_warned = False
        who = identity[0] if identity else "the default login"
        _logger.info("remote-control started (pid %s) for %s", self._proc.pid, who)
        print(dimmed(f"Remote Control started for {who}"), file=sys.stderr, flush=True)

    def _terminate(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        self._signal(proc, terminate=True)
        try:
            proc.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            self._signal(proc, terminate=False)
            proc.wait()

    @staticmethod
    def _signal(proc, *, terminate: bool) -> None:
        if os.name == "posix":
            import signal

            try:
                os.killpg(proc.pid, signal.SIGTERM if terminate else signal.SIGKILL)
                return
            except (ProcessLookupError, PermissionError):
                pass
        if terminate:
            proc.terminate()
        else:
            proc.kill()

    @staticmethod
    def _warn(message: str) -> None:
        _logger.warning(message)
        warning(message, file=sys.stderr)
