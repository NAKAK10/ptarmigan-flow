"""Force-exit watchdog for app termination cleanup."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from threading import Event, Thread

LOGGER = logging.getLogger(__name__)
TERMINATION_WATCHDOG_TIMEOUT_SECONDS = 10.0


class TerminationWatchdog:
    """Exit the process if termination cleanup does not finish in time.

    A hung cleanup step (e.g. a CoreAudio deadlock) would otherwise keep the
    app alive forever and block the relaunch helper waiting for our pid.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = TERMINATION_WATCHDOG_TIMEOUT_SECONDS,
        exit_func: Callable[[int], object] = os._exit,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._exit_func = exit_func
        self._disarmed = Event()
        self._thread = Thread(
            target=self._run,
            name="ptarmigan-termination-watchdog",
            daemon=True,
        )

    def arm(self) -> TerminationWatchdog:
        self._thread.start()
        return self

    def disarm(self) -> None:
        self._disarmed.set()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def _run(self) -> None:
        if self._disarmed.wait(self._timeout_seconds):
            return
        LOGGER.error(
            "Termination cleanup did not finish within %.1fs; forcing process exit",
            self._timeout_seconds,
        )
        for handler in logging.getLogger().handlers:
            try:
                handler.flush()
            except Exception:
                pass
        self._exit_func(0)


def arm_termination_watchdog(
    *,
    timeout_seconds: float = TERMINATION_WATCHDOG_TIMEOUT_SECONDS,
    exit_func: Callable[[int], object] = os._exit,
) -> TerminationWatchdog:
    """Start and return a watchdog that force-exits unless disarmed in time."""
    return TerminationWatchdog(timeout_seconds=timeout_seconds, exit_func=exit_func).arm()
