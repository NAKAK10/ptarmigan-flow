"""Local DEBUG timing for one finalized utterance."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from uuid import uuid4

from ptarmigan_flow.text_processing.interfaces import TextPostProcessor


def milliseconds(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds * 1000:.1f}"


@dataclass(slots=True)
class UtteranceTiming:
    released_at: float
    task_id: str = field(default_factory=lambda: uuid4().hex)
    stop_lock_started_at: float | None = None
    stop_lock_seconds: float | None = None
    recorder_stop_seconds: float | None = None
    first_queued_at: float | None = None
    queued_at: float | None = None
    queued_seconds: float | None = None
    deferred_seconds: float | None = None
    worker_lock_seconds: float | None = None
    stt_seconds: float | None = None
    stt_step_finished_at: float | None = None
    first_result_at: float | None = None
    correction_seconds: float | None = None
    stt_done_at: float | None = None
    output_seconds: float | None = None
    first_output_done_at: float | None = None
    output_done_at: float | None = None

    def mark_queued(self, deferred_since: float | None) -> None:
        self.queued_at = time.monotonic()
        if self.first_queued_at is None:
            self.first_queued_at = self.queued_at
        if deferred_since is not None:
            self.add_deferred_time(self.queued_at - deferred_since)

    def add_deferred_time(self, seconds: float) -> None:
        self.deferred_seconds = (self.deferred_seconds or 0.0) + seconds

    def mark_result(self, at: float | None) -> None:
        if self.first_result_at is None:
            self.first_result_at = at

    @contextmanager
    def stt_step(self) -> Iterator[None]:
        started_at = time.monotonic()
        try:
            yield
        finally:
            self.stt_step_finished_at = time.monotonic()
            elapsed = self.stt_step_finished_at - started_at
            self.stt_seconds = (self.stt_seconds or 0.0) + elapsed

    def log(self, logger: logging.Logger, outcome: str) -> None:
        def since_release(at: float | None) -> str:
            return milliseconds(None if at is None else at - self.released_at)

        stt_seconds = self.stt_seconds
        if stt_seconds is not None:
            stt_seconds = max(0.0, stt_seconds - (self.correction_seconds or 0.0))
        logger.debug(
            "utterance_timing task_id=%s outcome=%s release_to_stop_lock_ms=%s "
            "stop_lock_wait_ms=%s recorder_stop_ms=%s release_to_queue_ms=%s "
            "queue_wait_ms=%s deferred_ms=%s worker_lock_wait_ms=%s "
            "stt_ms=%s release_to_first_result_ms=%s correction_ms=%s release_to_stt_done_ms=%s "
            "output_ms=%s release_to_first_output_done_ms=%s release_to_output_done_ms=%s",
            self.task_id,
            outcome,
            since_release(self.stop_lock_started_at),
            milliseconds(self.stop_lock_seconds),
            milliseconds(self.recorder_stop_seconds),
            since_release(self.first_queued_at),
            milliseconds(self.queued_seconds),
            milliseconds(self.deferred_seconds),
            milliseconds(self.worker_lock_seconds),
            milliseconds(stt_seconds),
            since_release(self.first_result_at),
            milliseconds(self.correction_seconds),
            since_release(self.stt_done_at),
            milliseconds(self.output_seconds),
            since_release(self.first_output_done_at),
            since_release(self.output_done_at),
        )


active_utterance: ContextVar[UtteranceTiming | None] = ContextVar("active_utterance", default=None)


class TimedPostProcessor:
    def __init__(self, processor: TextPostProcessor) -> None:
        self._processor = processor

    def apply(self, text: str) -> str:
        timing = active_utterance.get()
        if timing is None:
            return self._processor.apply(text)
        started_at = time.monotonic()
        if text:
            timing.mark_result(started_at)
        try:
            return self._processor.apply(text)
        finally:
            elapsed = time.monotonic() - started_at
            timing.correction_seconds = (timing.correction_seconds or 0.0) + elapsed

    def pending_match_start(self, text: str) -> int:
        pending_match_start = getattr(self._processor, "pending_match_start", None)
        return pending_match_start(text) if callable(pending_match_start) else len(text)
