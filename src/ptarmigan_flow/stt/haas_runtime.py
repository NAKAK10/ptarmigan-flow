"""Discovery and cancellable, bounded speech.cpp invocation; no ML imports."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path

from ptarmigan_flow._timing import active_utterance, milliseconds
from ptarmigan_flow.stt.haas_worker import WorkerError, WorkerStream, check_idle_stream
from ptarmigan_flow.stt.speech_cpp_installer import _managed_speech_cpp_executable

LOGGER = logging.getLogger(__name__)
SPEECH_CPP_PATH_ENV = "PTARMIGAN_FLOW_SPEECH_CPP_PATH"
MIN_SPEECH_CPP_VERSION = (0, 20, 0)
_VERSION_TIMEOUT_SECONDS = 5.0
_WORKER_STARTUP_TIMEOUT_SECONDS = 5.0
_REAP_TIMEOUT_SECONDS = 2.0
_MAX_STDOUT_BYTES = 1024 * 1024
_MAX_DIAGNOSTIC_BYTES = 2000
_INSTALL_GUIDANCE = (
    "Install speech.cpp >=0.20.0 from https://github.com/nyosegawa/speech.cpp/releases "
    f"and set {SPEECH_CPP_PATH_ENV} to its speech executable if needed."
)


def find_speech_executable() -> Path | None:
    """Find speech even in a GUI's restricted PATH; an explicit override must work.

    Search order: PTARMIGAN_FLOW_SPEECH_CPP_PATH, app-managed install, PATH, ~/.local/bin,
    /opt/homebrew/bin, /usr/local/bin. The override is one path, never shell text.
    This only checks files; version verification belongs in background preflight.
    """
    override = os.environ.get(SPEECH_CPP_PATH_ENV)
    if override is not None:
        candidate = Path(override).expanduser()
        if not override.strip() or not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise RuntimeError(f"Invalid {SPEECH_CPP_PATH_ENV}: {override!r}. {_INSTALL_GUIDANCE}")
        return candidate.absolute()
    managed = _managed_speech_cpp_executable()
    if managed is not None:
        return managed
    on_path = shutil.which("speech")
    candidates = ([Path(on_path)] if on_path else []) + [
        Path.home() / ".local/bin/speech",
        Path("/opt/homebrew/bin/speech"),
        Path("/usr/local/bin/speech"),
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.absolute()
    return None


def parse_speech_version(output: str) -> tuple[int, int, int]:
    """Require speech.cpp's actual banner, rather than accepting an unrelated speech."""
    match = re.fullmatch(r"speech\.cpp (\d+)\.(\d+)\.(\d+), C API \d+\.\d+", output.strip())
    if match is None:
        raise RuntimeError(f"Unrecognized speech.cpp version banner. {_INSTALL_GUIDANCE}")
    version = tuple(int(part) for part in match.groups())
    if version < MIN_SPEECH_CPP_VERSION:
        raise RuntimeError(f"speech.cpp {'.'.join(match.groups())} is too old. {_INSTALL_GUIDANCE}")
    return version


class SpeechCppCancelledError(RuntimeError):
    """An explicit cancellation invalidated the current request."""


class SpeechCppRuntime:
    """Own at most one direct child; cancellation never waits on the request lock.

    A generation spans all steps of a backend request, so cancellation between
    version checking and inference cannot accidentally start another process.
    One-shot stdout/stderr use temporary files. The worker uses a bounded,
    deadline-driven stream and a timer scheduled only between recognitions.
    """

    def __init__(self, *, executable: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._worker_socket: socket.socket | None = None
        self._worker_disabled = False
        self._worker_idle_timer: threading.Timer | None = None
        self._worker_idle_deadline: float | None = None
        self._worker_request_id = 0
        self._executable = executable
        self._generation = 0
        self._closed = False

    @property
    def executable(self) -> Path:
        with self._lock:
            if self._executable is None:
                raise RuntimeError("speech.cpp executable is unresolved; run preflight first")
            return self._executable

    @property
    def generation(self) -> int:
        with self._lock:
            self._check_generation(self._generation)
            return self._generation

    def _check_generation(self, generation: int) -> None:
        if self._closed or generation != self._generation:
            raise SpeechCppCancelledError("speech.cpp request cancelled or backend closed")

    @staticmethod
    def _kill_and_reap(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=_REAP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("speech.cpp did not exit after being killed") from exc

    def cancel(self) -> None:
        """Cancel active and intervening work; a later request may start afresh."""
        self._cancel("cancelled")

    def _cancel(self, reason: str) -> None:
        with self._lock:
            self._generation += 1
            if self._worker_socket is not None:
                self._stop_worker_locked(reason)
                return
            process = self._process
        if process is not None:
            self._kill_and_reap(process)
            with self._lock:
                if self._process is process:
                    self._process = None

    def close(self) -> None:
        """Permanently close this runtime and reap any active child."""
        with self._lock:
            self._closed = True
        self._cancel("shutdown")

    def check_version(self, *, generation: int) -> tuple[int, int, int]:
        return parse_speech_version(
            self.run(["--version"], timeout_seconds=_VERSION_TIMEOUT_SECONDS, generation=generation)
        )

    def _start_worker_locked(self, model_path: Path, device: str, language: str) -> None:
        # Preflight has already resolved and checked this exact executable.
        assert self._executable is not None
        if self._process is not None:
            raise RuntimeError("Previous speech.cpp process has not exited; close and retry")
        try:
            connection, child = socket.socketpair()
            with child:
                try:
                    self._process = subprocess.Popen(
                        [
                            str(self._executable),
                            "worker",
                            str(model_path),
                            "--device",
                            device,
                            "--language",
                            language,
                            "--no-warmup",
                        ],
                        stdin=child,
                        stdout=child,
                        stderr=subprocess.DEVNULL,
                        env=dict(os.environ, SPEECH_NO_UPDATE_CHECK="1", NO_COLOR="1"),
                        shell=False,
                        start_new_session=True,
                    )
                except BaseException:
                    connection.close()
                    raise
                self._worker_socket = connection
        except OSError:
            raise WorkerError("launch_failed") from None

    def _cancel_worker_timer_locked(self) -> None:
        if self._worker_idle_timer is not None:
            self._worker_idle_timer.cancel()
            self._worker_idle_timer = None
            self._worker_idle_deadline = None

    def _stop_worker_locked(self, reason: str) -> None:
        self._cancel_worker_timer_locked()
        connection = self._worker_socket
        process = self._process
        assert connection is not None and process is not None
        # Wake a request blocked on its own duplicate without closing its fd.
        with suppress(OSError):
            connection.shutdown(socket.SHUT_RDWR)
        connection.close()
        try:
            # Signal the private process group before reaping its leader. If the
            # executable is a wrapper, its children may still hold the stream.
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # macOS can deny the group signal after the leader has exited.
                    # Always check and reap the direct child in that case as well.
                    if process.poll() is None:
                        LOGGER.debug(
                            "haas_worker_lifecycle event=group_signal_denied reason=%s", reason
                        )
            self._kill_and_reap(process)
        except (OSError, RuntimeError):
            LOGGER.debug("haas_worker_lifecycle event=reap_failed reason=%s", reason)
            raise RuntimeError("Could not terminate and reap speech.cpp worker") from None
        self._worker_socket = None
        self._process = None
        LOGGER.debug("haas_worker_lifecycle event=reaped reason=%s", reason)

    def _arm_worker_timer_locked(self, idle_seconds: int, finished_at: float) -> None:
        def expire() -> None:
            with self._lock:
                # A cancelled callback may have already entered expire().
                if self._worker_idle_timer is timer:
                    with suppress(OSError, RuntimeError):  # Keep ownership on a failed reap.
                        self._stop_worker_locked("idle_timeout")

        deadline = finished_at + idle_seconds
        timer = threading.Timer(max(0.0, deadline - time.monotonic()), expire)
        timer.daemon = True
        self._worker_idle_timer = timer
        self._worker_idle_deadline = deadline
        timer.start()

    def _take_idle_worker_locked(self) -> None:
        if self._worker_socket is None:
            return
        deadline = self._worker_idle_deadline
        if deadline is None or time.monotonic() >= deadline:
            self._stop_worker_locked("idle_timeout")
            return
        try:
            check_idle_stream(self._worker_socket)
        except WorkerError as exc:
            self._stop_worker_locked(exc.reason)
            if exc.reason == "protocol_failure":
                self._worker_disabled = True
        else:
            self._cancel_worker_timer_locked()

    def transcribe_worker(
        self,
        pcm: memoryview,
        *,
        model_path: Path,
        device: str,
        language: str,
        transcript_mode: str,
        version: str,
        idle_seconds: int,
        deadline: float,
        generation: int,
    ) -> str | None:
        """Return None only when legacy inference is safe (no audio sent)."""
        with self._request_lock:
            started_at = time.monotonic()
            request_started_at = finished_at = None
            connection = None
            mode = "cold"
            outcome = "failed"
            try:
                with self._lock:
                    self._check_generation(generation)
                    if self._worker_disabled:
                        return None
                    self._take_idle_worker_locked()
                    if self._worker_disabled:
                        return None
                    if self._worker_socket is None:
                        self._start_worker_locked(model_path, device, language)
                    else:
                        mode = "warm"
                    connection = self._worker_socket
                    assert connection is not None
                    request_id = str(self._worker_request_id)
                    self._worker_request_id += 1
                    try:
                        stream_socket = connection.dup()
                    except OSError:
                        raise WorkerError("stream_closed") from None
                with stream_socket:
                    stream = WorkerStream(stream_socket)
                    if mode == "cold":
                        stream.handshake(
                            deadline=min(deadline, started_at + _WORKER_STARTUP_TIMEOUT_SECONDS),
                            version=version,
                            device=device,
                            language=language,
                        )
                    request_started_at = time.monotonic()
                    transcript = stream.transcribe(
                        pcm,
                        request_id=request_id,
                        deadline=deadline,
                        transcript_mode=transcript_mode,
                    )
                    finished_at = time.monotonic()
                with self._lock:
                    self._check_generation(generation)
                    self._arm_worker_timer_locked(idle_seconds, finished_at)
                    outcome = "ok"
                return transcript
            except WorkerError as exc:
                with self._lock:
                    outcome = "cancelled"
                    self._check_generation(generation)
                    outcome = exc.reason
                    startup_failed = mode == "cold" and request_started_at is None
                    if startup_failed or exc.reason == "protocol_failure":
                        self._worker_disabled = True
                    if startup_failed:
                        return None
                raise
            except SpeechCppCancelledError:
                outcome = "cancelled"
                raise
            finally:
                measured_at = finished_at if finished_at is not None else time.monotonic()
                if connection is not None and outcome != "ok":
                    with self._lock:
                        if self._worker_socket is connection:
                            self._stop_worker_locked(outcome)
                if LOGGER.isEnabledFor(logging.DEBUG) and (
                    connection is not None or (outcome == "launch_failed")
                ):
                    timing = active_utterance.get()
                    LOGGER.debug(
                        "haas_worker_timing task_id=%s worker=%s outcome=%s "
                        "startup_ms=%s request_ms=%s",
                        timing.task_id if timing is not None else "-",
                        mode,
                        outcome,
                        milliseconds(
                            (request_started_at or measured_at) - started_at
                            if mode == "cold"
                            else None
                        ),
                        milliseconds(
                            measured_at - request_started_at
                            if request_started_at is not None
                            else None
                        ),
                    )

    def run(
        self,
        args: list[str],
        *,
        timeout_seconds: float,
        generation: int,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Run an argv list, rejecting cancellation, failures, and invalid UTF-8."""
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("speech.cpp timeout must be finite and positive")
        with (
            self._request_lock,
            tempfile.TemporaryFile() as stdout,
            tempfile.TemporaryFile() as stderr,
        ):
            with self._lock:
                self._check_generation(generation)
                if cancel_event is not None and cancel_event.is_set():
                    raise SpeechCppCancelledError("speech.cpp request cancelled")
                if self._worker_socket is not None:
                    self._stop_worker_locked("one_shot")
                if self._process is not None:
                    raise RuntimeError(
                        "Previous speech.cpp process has not exited; close and retry"
                    )
                if self._executable is None:
                    self._executable = find_speech_executable()
                if self._executable is None:
                    raise RuntimeError(f"speech.cpp executable not found. {_INSTALL_GUIDANCE}")
                env = dict(os.environ, SPEECH_NO_UPDATE_CHECK="1", NO_COLOR="1")
                try:
                    process = subprocess.Popen(
                        [str(self._executable), *args],
                        stdin=subprocess.DEVNULL,
                        stdout=stdout,
                        stderr=stderr,
                        env=env,
                        shell=False,
                    )
                except OSError as exc:
                    raise RuntimeError(
                        f"Cannot start speech.cpp at {self._executable}: {exc}. {_INSTALL_GUIDANCE}"
                    ) from exc
                self._process = process
            try:
                try:
                    if cancel_event is None:
                        process.wait(timeout=timeout_seconds)
                    else:
                        deadline = time.monotonic() + timeout_seconds
                        while True:
                            if cancel_event.is_set():
                                raise SpeechCppCancelledError("speech.cpp request cancelled")
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise subprocess.TimeoutExpired(
                                    [str(self._executable), *args], timeout_seconds
                                )
                            try:
                                process.wait(timeout=min(0.05, remaining))
                                break
                            except subprocess.TimeoutExpired:
                                continue
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(
                        f"speech.cpp timed out after {timeout_seconds:.1f}s"
                    ) from exc
                with self._lock:
                    self._check_generation(generation)
                if cancel_event is not None and cancel_event.is_set():
                    raise SpeechCppCancelledError("speech.cpp request cancelled")
                if process.returncode != 0:
                    stderr.seek(0, os.SEEK_END)
                    stderr.seek(max(0, stderr.tell() - _MAX_DIAGNOSTIC_BYTES))
                    detail = stderr.read(_MAX_DIAGNOSTIC_BYTES).decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"speech.cpp exited with status {process.returncode}: {detail.strip()}"
                    )
                stdout.seek(0)
                payload = stdout.read(_MAX_STDOUT_BYTES + 1)
                if len(payload) > _MAX_STDOUT_BYTES:
                    raise RuntimeError("speech.cpp output exceeds the response size limit")
                try:
                    return payload.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise RuntimeError("speech.cpp returned invalid UTF-8") from exc
            finally:
                # Retain ownership if even SIGKILL cannot be reaped within the
                # bound. Never overwrite the handle with a second child.
                self._kill_and_reap(process)
                with self._lock:
                    if self._process is process:
                        self._process = None
