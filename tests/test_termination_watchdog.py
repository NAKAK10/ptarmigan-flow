from __future__ import annotations

import threading

from ptarmigan_flow import termination_watchdog


def test_watchdog_fires_exit_when_not_disarmed() -> None:
    fired = threading.Event()
    codes: list[int] = []

    def fake_exit(code: int) -> None:
        codes.append(code)
        fired.set()

    watchdog = termination_watchdog.arm_termination_watchdog(
        timeout_seconds=0.05,
        exit_func=fake_exit,
    )

    assert fired.wait(2.0)
    watchdog.join(1.0)
    assert codes == [0]


def test_watchdog_does_not_fire_when_disarmed() -> None:
    codes: list[int] = []
    watchdog = termination_watchdog.arm_termination_watchdog(
        timeout_seconds=0.2,
        exit_func=codes.append,
    )

    watchdog.disarm()
    watchdog.join(2.0)

    assert codes == []
