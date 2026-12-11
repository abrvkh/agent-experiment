
"""Reusable Docker sandbox and persistent tmux terminal."""

import subprocess
import time
from pathlib import Path


def host_run(
    argv: list[str],
    timeout: float = 60,
    *,
    input_data: bytes | None = None,
) -> subprocess.CompletedProcess:
    """Execute a Docker-management command on the host."""

    try:
        return subprocess.run(
            argv,
            input=input_data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(1, timeout),
            check=False,
        )

    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Host command timed out: {argv[:5]}"
        ) from exc


class DockerSandbox:
    """
    DockerSandbox is a small wrapper around one disposable task container.
    Without it, tblite_wrapper.py would need to write Docker commands directly everywhere:
    host_run(["docker", "build", ...])
    host_run(["docker", "run", ...])
    host_run(["docker", "exec", ...])
    host_run(["docker", "cp", ...])
    host_run(["docker", "rm", "-f", ...])

    Instead, it uses readable methods:
    sandbox.build(...)
    sandbox.start()
    sandbox.exec(...)
    sandbox.copy_in(...)
    sandbox.cleanup()
    """

    def __init__(self, name: str, image: str):
        self.name = name
        self.image = image

    def build(
        self,
        environment: Path,
        timeout: float,
        logfile: Path,
    ) -> None:
        """Build the Docker image for a task."""

        result = host_run(
            [
                "docker", "build",
                "-t", self.image,
                str(environment),
            ],
            timeout=timeout,
        )

        logfile.write_bytes(
            result.stdout + b"\n" + result.stderr
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Docker build failed; see {logfile}"
            )

    def start(self) -> None:
        """Start a fresh, long-lived task container."""

        result = host_run([
            "docker", "run",
            "-d",
            "--name", self.name,
            "--network", "bridge",
            "--pids-limit", "1024",
            "--entrypoint", "/bin/sh",
            self.image,
            "-c", "while :; do sleep 3600; done",
        ])

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr.decode(errors="replace")
            )

    def exec(
        self,
        *args: str,
        timeout: float = 60,
        data: bytes | None = None,
    ) -> str:
        """Run a command inside the existing container."""

        argv = ["docker", "exec"]

        if data is not None:
            argv.append("-i")

        argv.extend([self.name, *args])

        result = host_run(
            argv,
            timeout=timeout,
            input_data=data,
        )

        output = (
            result.stdout + b"\n" + result.stderr
        ).decode(errors="replace")

        if result.returncode != 0:
            raise RuntimeError(
                f"docker exec failed "
                f"({result.returncode}): {output[-2000:]}"
            )

        return output

    def copy_in(
        self,
        source: str | Path,
        destination: str,
    ) -> None:
        """Copy files from host into container."""

        result = host_run(
            [
                "docker", "cp",
                str(source),
                f"{self.name}:{destination}",
            ],
            timeout=120,
        )

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr.decode(errors="replace")
            )

    def cleanup(self) -> None:
        """Destroy the task container."""

        host_run(
            ["docker", "rm", "-f", self.name],
            timeout=40,
        )


class TmuxTerminal:
    """Persistent terminal inside a Docker sandbox."""

    def __init__(
        self,
        sandbox: DockerSandbox,
        session: str = "agent",
    ):
        self.sandbox = sandbox
        self.session = session
        self._previous_buffer: str | None = None

    def start(self) -> None:
        """Install tmux if missing, then start a session."""

        # Many benchmark images are minimal and don't ship tmux.
        # This setup runs before the agent receives the terminal.
        result = host_run(
            [
                "docker", "exec",
                self.sandbox.name,
                "sh", "-lc",
                (
                    "command -v tmux >/dev/null || "
                    "(command -v apt-get >/dev/null && "
                    "apt-get update -qq && "
                    "DEBIAN_FRONTEND=noninteractive "
                    "apt-get install -y -qq tmux)"
                ),
            ],
            timeout=180,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Cannot provision tmux: "
                + result.stderr.decode(errors="replace")[-2000:]
            )

        self.sandbox.exec(
            "tmux", "-u",
            "new-session",
            "-d",
            "-s", self.session,
            "-x", "160",
            "-y", "45",
            timeout=15,
        )

        self.sandbox.exec(
            "tmux", "set-option", "-t", self.session,
            "history-limit", "3000", timeout=15,
        )

    def recover(self) -> None:
        """Recreate a lost tmux session without restarting the container."""
        try:
            self.sandbox.exec("tmux", "kill-session", "-t", self.session, timeout=15)
        except RuntimeError:
            pass
        self._previous_buffer = None
        self.start()

    @staticmethod
    def _is_lost_session(exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return any(text in message for text in (
            "no server running", "can't find session", "session not found"
        ))

    def _with_session_recovery(self, operation):
        try:
            return operation()
        except RuntimeError as exc:
            if not self._is_lost_session(exc):
                raise
            print("tmux session disappeared; recreating and retrying once", flush=True)
            self.recover()
            return operation()

    def _capture(self) -> str:
        """Read terminal output, returning only newly appended output when possible."""

        output = self._with_session_recovery(lambda: self.sandbox.exec(
            "tmux",
            "capture-pane",
            "-p",
            "-J",
            "-t", self.session,
            "-S", "-",
            timeout=15,
        ))

        current = output.strip()

        if self._previous_buffer is None:
            self._previous_buffer = current
            return self._visible_screen()

        previous = self._previous_buffer
        self._previous_buffer = current

        if previous and previous in current:
            new_output = current[
                current.index(previous) + len(previous):
            ].strip()

            if new_output:
                return new_output[-12000:]

            return "(no new terminal output)"

        # The terminal was redrawn, or tmux history rolled over. In that
        # case, return the current screen rather than guessing at a delta.
        return self._visible_screen()

    def _visible_screen(self) -> str:
        """Read the current screen without the full tmux scrollback."""

        output = self._with_session_recovery(lambda: self.sandbox.exec(
            "tmux",
            "capture-pane",
            "-p",
            "-J",
            "-t", self.session,
            timeout=15,
        ))

        return output[-12000:].strip() or "(terminal currently blank)"

    def observe(
        self,
        duration: float,
        deadline: float,
    ) -> str:
        """Wait briefly, then capture terminal output."""

        wait = min(
            max(0.0, duration),
            max(0.0, deadline - time.monotonic()),
        )

        if wait > 0:
            time.sleep(wait)

        return self._capture()

    def current_process(self) -> str:
        """Return the foreground command currently attached to the pane."""

        return self._with_session_recovery(lambda: self.sandbox.exec(
            "tmux",
            "display-message",
            "-p",
            "-t", self.session,
            "#{pane_current_command}",
            timeout=15,
        )).strip()

    def run(
        self,
        keystrokes: str,
        duration: float,
        deadline: float,
    ) -> str:
        """Send keystrokes to the persistent terminal."""

        control_key = keystrokes.rstrip("\n")

        if control_key == "C-c":
            self._with_session_recovery(lambda: self.sandbox.exec(
                "tmux", "send-keys",
                "-t", self.session,
                "C-c",
                timeout=15,
            ))

        elif control_key == "C-d":
            self._with_session_recovery(lambda: self.sandbox.exec(
                "tmux", "send-keys",
                "-t", self.session,
                "C-d",
                timeout=15,
            ))

        else:
            # Load the command as literal text via stdin.
            # This avoids evaluating it in the host shell.
            self._with_session_recovery(lambda: self.sandbox.exec(
                "tmux", "load-buffer", "-",
                timeout=15,
                data=keystrokes.rstrip("\n").encode(),
            ))

            # Paste the text into the terminal.
            self._with_session_recovery(lambda: self.sandbox.exec(
                "tmux", "paste-buffer",
                "-d", "-p",
                "-t", self.session,
                timeout=15,
            ))

            # Press Enter to execute the command.
            self._with_session_recovery(lambda: self.sandbox.exec(
                "tmux", "send-keys",
                "-t", self.session,
                "Enter",
                timeout=15,
            ))

        return self.observe(duration, deadline)
