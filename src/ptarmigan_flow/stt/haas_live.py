"""Bounded, nonblocking JSON Lines transport for speech.cpp live dictation."""

from __future__ import annotations

import json
import math
import os
import selectors
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

from ptarmigan_flow.config import normalize_haas_transcript_mode

# Text appears once a chunk and its right context have been heard. The two add up
# to 560 ms, the shortest latency the Haas-ja-v1.5 model card recommends; below
# it accuracy drops sharply. speech.cpp's default right context is 640 ms.
_CHUNK_SIZE_MS = 160
_RIGHT_CONTEXT_MS = 400
_MAX_RESPONSE_BYTES = 1024 * 1024
_IO_BYTES = 32 * 1024
_STDERR_TAIL_BYTES = 2000
_CANCEL_CHECK_SECONDS = 0.05
_REAP_TIMEOUT_SECONDS = 2.0
_TRANSCRIPTION = "conversation.item.input_audio_transcription."
_ITEM_EVENTS = {
    "input_audio_buffer.speech_started",
    "input_audio_buffer.speech_stopped",
    "input_audio_buffer.committed",
    _TRANSCRIPTION + "delta",
    _TRANSCRIPTION + "completed",
}


class HaasLiveError(RuntimeError):
    """The live process failed, was cancelled, or violated the protocol."""


def _invalid_event() -> HaasLiveError:
    return HaasLiveError("Invalid speech.cpp live JSON event")


def _reject_constant(_value: str) -> None:
    raise _invalid_event()


class HaasLiveSession:
    """Own one process and the accumulated text for one recording."""

    def __init__(
        self,
        executable: Path,
        model_path: Path,
        device: str,
        language: str,
        sample_rate: int,
        max_speech_duration_s: float = 60.0,
        *,
        transcript_mode: str = "intended",
    ) -> None:
        self._argv = [
            str(executable),
            "asr",
            str(model_path),
            "-",
            "--format",
            "json",
            "--vad",
            "silero-vad",
            "--rate",
            str(sample_rate),
            "--device",
            device,
            "--language",
            language,
            "--transcript-mode",
            normalize_haas_transcript_mode(transcript_mode),
            "--chunk-size-ms",
            str(_CHUNK_SIZE_MS),
            "--right-context-ms",
            str(_RIGHT_CONTEXT_MS),
            "--max-speech-duration-s",
            format(max_speech_duration_s, "g"),
        ]
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr_tail: BinaryIO | None = None
        self._started = False
        self._finishing = False
        self._pending_pcm = bytearray()
        self._line = bytearray()
        self._response_bytes = 0
        self._items: dict[str, str] = {}
        self._completed: set[str] = set()
        self._stdout_eof = False

    @contextmanager
    def _operation(self) -> Iterator[None]:
        with self._lock:
            try:
                self._check_cancelled()
                yield
            except (HaasLiveError, OSError) as exc:
                message = (
                    str(exc) if isinstance(exc, HaasLiveError) else "speech.cpp live I/O failed"
                )
                # Capture diagnostics after stopping the process, then close all handles.
                try:
                    self._stop_process()
                    detail = self._diagnostic_tail()
                finally:
                    self._close_handles()
                raise HaasLiveError(f"{message}: {detail}" if detail else message) from None
            except BaseException:
                self._cleanup()
                raise

    def _check_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise HaasLiveError("speech.cpp live session cancelled")

    def start(self) -> None:
        with self._operation():
            if self._started:
                raise HaasLiveError("speech.cpp live session already started")
            self._started = True
            # Drain a nonblocking stderr pipe into a size-limited temporary file.
            # Redirecting the child straight to a regular file would grow it without bound.
            self._stderr_tail = tempfile.TemporaryFile()
            self._process = subprocess.Popen(
                self._argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=dict(os.environ, SPEECH_NO_UPDATE_CHECK="1", NO_COLOR="1"),
                shell=False,
                start_new_session=True,
            )
            for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
                assert stream is not None
                os.set_blocking(stream.fileno(), False)

    def _active_process(self) -> subprocess.Popen[bytes]:
        if self._process is None:
            raise HaasLiveError("speech.cpp live session is closed")
        return self._process

    def push_pcm(self, pcm: bytes) -> None:
        """Queue PCM and make a bounded nonblocking attempt to write it."""
        with self._operation():
            process = self._active_process()
            if self._finishing:
                raise HaasLiveError("speech.cpp live session is finishing")
            self._pending_pcm.extend(pcm)
            self._write_pcm(process)

    def _write_pcm(self, process: subprocess.Popen[bytes]) -> bool:
        assert process.stdin is not None
        if not self._pending_pcm:
            return False
        with memoryview(self._pending_pcm) as pending:
            try:
                written = os.write(process.stdin.fileno(), pending[:_IO_BYTES])
            except BlockingIOError:
                return False
        del self._pending_pcm[:written]
        return bool(written)

    def poll(self) -> list[str]:
        """Return cumulative updates from newly available complete event lines."""
        updates: list[str] = []
        with self._operation():
            process = self._active_process()
            if self._finishing:
                raise HaasLiveError("speech.cpp live session is finishing")
            self._drain_stderr(process)
            self._read_stdout(process, updates)
            if self._stdout_eof:
                raise HaasLiveError("speech.cpp live stdout closed before finish")
            self._write_pcm(process)
        return updates

    def _read_stdout(self, process: subprocess.Popen[bytes], updates: list[str] | None) -> bool:
        assert process.stdout is not None
        if self._stdout_eof:
            return False
        try:
            data = os.read(process.stdout.fileno(), _IO_BYTES)
        except BlockingIOError:
            return False
        if not data:
            self._stdout_eof = True
            if self._line:
                raise _invalid_event()
            return True
        self._response_bytes += len(data)
        if self._response_bytes > _MAX_RESPONSE_BYTES:
            raise HaasLiveError("speech.cpp live output exceeds the response size limit")

        lines = data.split(b"\n")
        self._line.extend(lines[0])
        if len(lines) > 1:
            self._read_event(self._line, updates)
            for line in lines[1:-1]:
                self._read_event(line, updates)
            self._line = bytearray(lines[-1])
        return True

    def _read_event(self, line: bytes | bytearray, updates: list[str] | None) -> None:
        try:
            event = json.loads(line.decode("utf-8"), parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            raise _invalid_event() from None
        if not isinstance(event, dict):
            raise _invalid_event()
        kind = event.get("type")
        if not isinstance(kind, str) or not kind:
            raise _invalid_event()
        if kind in {"error", _TRANSCRIPTION + "failed", _TRANSCRIPTION + "error"}:
            raise HaasLiveError("speech.cpp live transcription failed")
        if kind not in _ITEM_EVENTS:
            return
        item = event.get("item_id")
        if not isinstance(item, str) or not item:
            raise _invalid_event()
        self._items.setdefault(item, "")
        if kind == _TRANSCRIPTION + "delta":
            previous = self._items[item]
            self._items[item] = previous + self._event_text(event, "delta", item)
        elif kind == _TRANSCRIPTION + "completed":
            if event.get("stop") != "complete":
                raise HaasLiveError("speech.cpp live transcription was incomplete")
            previous = self._items[item]
            self._items[item] = self._event_text(event, "transcript", item)
            self._completed.add(item)
        else:
            return
        if updates is not None and self._items[item] != previous:
            updates.append(self._transcript())

    def _event_text(self, event: dict, field: str, item: str) -> str:
        text = event.get(field)
        index = event.get("content_index")
        if (
            not isinstance(text, str)
            or type(index) is not int
            or index < 0
            or item in self._completed
        ):
            raise _invalid_event()
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise _invalid_event() from None
        return text

    def _transcript(self) -> str:
        parts: list[str] = []
        for text in filter(None, self._items.values()):
            if parts:
                boundary = parts[-1][-1] + text[0]
                if boundary.isascii() and boundary.isalnum():
                    parts.append(" ")
            parts.append(text)
        return "".join(parts)

    def _drain_stderr(self, process: subprocess.Popen[bytes]) -> bool:
        assert process.stderr is not None and self._stderr_tail is not None
        if process.stderr.closed:
            return False
        try:
            chunk = os.read(process.stderr.fileno(), _IO_BYTES)
        except BlockingIOError:
            return False
        if not chunk:
            process.stderr.close()
            return True
        tail = self._stderr_tail
        tail.seek(0)
        data = tail.read() + chunk
        tail.seek(0)
        tail.write(data[-_STDERR_TAIL_BYTES:])
        return True

    def _diagnostic_tail(self) -> str:
        if self._process is None or self._stderr_tail is None:
            return ""
        with suppress(OSError):
            for _ in range(_MAX_RESPONSE_BYTES // _IO_BYTES):
                if not self._drain_stderr(self._process):
                    break
            self._stderr_tail.seek(0)
            detail = self._stderr_tail.read(_STDERR_TAIL_BYTES).decode("utf-8", errors="replace")
            return detail.strip()
        return ""

    def finish(self, tail_pcm: bytes, timeout_seconds: float) -> str:
        """Flush PCM, signal EOF, and require a completed transcript for every item."""
        deadline = time.monotonic() + timeout_seconds
        with self._operation():
            process = self._active_process()
            if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
                raise HaasLiveError("speech.cpp live timeout must be finite and positive")
            if self._finishing:
                raise HaasLiveError("speech.cpp live session is already finishing")
            self._read_stdout(process, None)
            if self._stdout_eof:
                raise HaasLiveError("speech.cpp live stdout closed before finish")
            self._finishing = True
            self._pending_pcm.extend(tail_pcm)

        while True:
            with self._operation():
                process = self._active_process()
                self._remaining(deadline)
                assert process.stdin is not None
                if not process.stdin.closed:
                    self._write_pcm(process)
                    if not self._pending_pcm:
                        process.stdin.close()
                progress = self._read_stdout(process, None)
                progress |= self._drain_stderr(process)
                if self._stdout_eof and process.stdin.closed and process.poll() is not None:
                    self._check_cancelled()
                    self._remaining(deadline)
                    if process.returncode:
                        raise HaasLiveError(
                            f"speech.cpp live exited with status {process.returncode}"
                        )
                    if len(self._completed) != len(self._items):
                        raise HaasLiveError("speech.cpp live transcription was incomplete")
                    text = self._transcript()
                    self._close_handles()
                    return text
                if not progress:
                    timeout = min(self._remaining(deadline), _CANCEL_CHECK_SECONDS)
                    self._wait_for_io(process, timeout)

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HaasLiveError("speech.cpp live transcription timed out")
        return remaining

    def _wait_for_io(self, process: subprocess.Popen[bytes], timeout: float) -> None:
        # Use short waits so cancelling from a separate thread never needs to
        # close descriptors while the finalizer has them registered.
        assert process.stdin is not None and process.stdout is not None
        assert process.stderr is not None
        with selectors.DefaultSelector() as selector:
            if not process.stdin.closed:
                selector.register(process.stdin, selectors.EVENT_WRITE)
            if not self._stdout_eof:
                selector.register(process.stdout, selectors.EVENT_READ)
            if not process.stderr.closed:
                selector.register(process.stderr, selectors.EVENT_READ)
            if selector.get_map():
                selector.select(timeout)
            else:
                self._cancelled.wait(timeout)

    def _stop_process(self) -> None:
        process = self._process
        if process is None:
            return
        # The process group may still contain descendants after its leader exits.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.kill()
        try:
            process.wait(timeout=_REAP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            raise HaasLiveError("Could not reap speech.cpp live process") from None

    def _close_handles(self) -> None:
        if self._process is not None:
            for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
                if stream is not None:
                    stream.close()
            self._process = None
        if self._stderr_tail is not None:
            self._stderr_tail.close()
            self._stderr_tail = None
        self._pending_pcm.clear()
        self._line.clear()
        self._items.clear()
        self._completed.clear()

    def _cleanup(self) -> None:
        try:
            self._stop_process()
        finally:
            self._close_handles()

    def cancel(self) -> None:
        self._cancelled.set()
        with self._lock:
            self._cleanup()

    close = cancel
