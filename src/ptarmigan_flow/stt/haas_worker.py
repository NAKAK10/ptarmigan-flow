"""Bounded JSON Lines transport for the speech.cpp protocol-4 Haas worker."""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import time
from typing import Literal

WORKER_IDLE_ENV = "PFLOW_HAAS_WORKER_IDLE_SECONDS"
_MAX_IDLE_SECONDS = 120
_MAX_RESPONSE_BYTES = 1024 * 1024
_CHUNK_BYTES = 32 * 1024
_READ_BYTES = 16 * 1024

WorkerFailure = Literal[
    "launch_failed", "stream_closed", "protocol_failure", "incomplete", "timeout"
]


def worker_idle_seconds() -> int:
    value = os.environ.get(WORKER_IDLE_ENV, "").strip()
    if re.fullmatch(r"[0-9]{1,3}", value) is None:
        return 0
    seconds = int(value)
    return seconds if seconds <= _MAX_IDLE_SECONDS else 0


class WorkerError(RuntimeError):
    def __init__(self, reason: WorkerFailure) -> None:
        self.reason = reason
        super().__init__(
            {
                "launch_failed": "Could not start speech.cpp worker",
                "stream_closed": "speech.cpp worker stream closed",
                "protocol_failure": "Invalid speech.cpp worker output (expected protocol 4)",
                "incomplete": "speech.cpp worker returned incomplete transcription output",
                "timeout": "speech.cpp worker timed out",
            }[reason]
        )


def check_idle_stream(connection: socket.socket) -> None:
    """Between messages there must be no unread bytes or EOF."""
    try:
        connection.setblocking(False)
        data = connection.recv(1, socket.MSG_PEEK)
    except BlockingIOError:
        return
    except OSError:
        raise WorkerError("stream_closed") from None
    raise WorkerError("protocol_failure" if data else "stream_closed")


class WorkerStream:
    def __init__(self, connection: socket.socket) -> None:
        self._connection = connection
        self._buffer = bytearray()
        self._bytes_read = 0

    def _set_timeout(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise WorkerError("timeout")
        self._connection.settimeout(remaining)

    def _send(self, message: dict[str, object], deadline: float) -> None:
        payload = json.dumps(message, separators=(",", ":")).encode("ascii") + b"\n"
        try:
            self._set_timeout(deadline)
            self._connection.sendall(payload)
        except TimeoutError:
            raise WorkerError("timeout") from None
        except OSError:
            raise WorkerError("stream_closed") from None

    def _receive(self, deadline: float) -> dict[str, object]:
        while (newline := self._buffer.find(b"\n")) < 0:
            remaining = _MAX_RESPONSE_BYTES - self._bytes_read
            if remaining <= 0:
                raise WorkerError("protocol_failure")
            try:
                self._set_timeout(deadline)
                data = self._connection.recv(min(_READ_BYTES, remaining))
            except TimeoutError:
                raise WorkerError("timeout") from None
            except OSError:
                raise WorkerError("stream_closed") from None
            if not data:
                raise WorkerError("stream_closed")
            self._bytes_read += len(data)
            self._buffer.extend(data)
        try:
            message = json.loads(self._buffer[:newline].decode("utf-8"))
        except (ValueError, RecursionError):
            raise WorkerError("protocol_failure") from None
        del self._buffer[: newline + 1]
        if not isinstance(message, dict) or "error" in message:
            raise WorkerError("protocol_failure")
        return message

    def _check_drained(self) -> None:
        if self._buffer:
            raise WorkerError("protocol_failure")
        check_idle_stream(self._connection)

    def handshake(self, *, deadline: float, version: str, language: str, device: str) -> None:
        ready = self._receive(deadline)
        model = ready.get("model")
        defaults = ready.get("defaults")
        if (
            ready.get("type") != "ready"
            or type(ready.get("protocol")) is not int
            or ready["protocol"] != 4
            or ready.get("version") != version
            or not isinstance(defaults, dict)
            or defaults.get("language") != language
            or not isinstance(model, dict)
            or model.get("task") != "recognition"
            or model.get("name") != "Haas-ja-v1.5"
            or model.get("weight_type") != "Q8_0"
            or model.get("sample_rate") != 16000
        ):
            raise WorkerError("protocol_failure")
        selected = model.get("device")
        if (
            not isinstance(selected, str)
            or not selected.strip()
            or (device == "cpu" and selected.strip().lower() != "cpu")
            or (device == "gpu" and selected.strip().lower() == "cpu")
        ):
            raise WorkerError("protocol_failure")
        self._check_drained()
        self._bytes_read = 0

    def transcribe(
        self, pcm: memoryview, *, request_id: str, deadline: float, transcript_mode: str
    ) -> str:
        for seq, offset in enumerate(range(0, len(pcm), _CHUNK_BYTES)):
            self._send(
                {
                    "type": "chunk",
                    "id": request_id,
                    "seq": seq,
                    "pcm": base64.b64encode(pcm[offset : offset + _CHUNK_BYTES]).decode("ascii"),
                },
                deadline,
            )
        self._send(
            {
                "type": "transcribe",
                "id": request_id,
                "sample_rate": 16000,
                "transcript_mode": transcript_mode,
            },
            deadline,
        )
        while True:
            message = self._receive(deadline)
            if message.get("id") != request_id:
                raise WorkerError("protocol_failure")
            if message.get("type") == "progress":
                continue
            text = message.get("text")
            stop = message.get("stop")
            if (
                message.get("type") != "end"
                or not isinstance(text, str)
                or not isinstance(stop, str)
            ):
                raise WorkerError("protocol_failure")
            if stop != "complete":
                raise WorkerError("incomplete")
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                raise WorkerError("protocol_failure") from None
            self._check_drained()
            self._set_timeout(deadline)
            return text
