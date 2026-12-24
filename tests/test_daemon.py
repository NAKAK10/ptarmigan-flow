from __future__ import annotations

import io
import logging
import re
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.modules.setdefault(
    "sounddevice",
    SimpleNamespace(
        CallbackStop=type("CallbackStop", (Exception,), {}),
        InputStream=object,
        default=SimpleNamespace(device=(None, None)),
        query_devices=lambda: [],
    ),
)
sys.modules.setdefault(
    "pynput",
    SimpleNamespace(
        keyboard=SimpleNamespace(
            Key=SimpleNamespace(
                cmd_r="cmd_r",
                cmd="cmd",
                shift_r="shift_r",
                shift="shift",
                alt_r="alt_r",
                alt_l="alt_l",
                ctrl_r="ctrl_r",
                ctrl_l="ctrl_l",
            ),
            KeyCode=SimpleNamespace(from_char=lambda char: char),
            Listener=lambda **_kwargs: SimpleNamespace(
                start=lambda: None,
                stop=lambda: None,
                join=lambda: None,
            ),
        )
    ),
)

import ptarmigan_flow.audio_recorder as audio_recorder_module  # noqa: E402
import ptarmigan_flow.daemon as daemon_module  # noqa: E402
from ptarmigan_flow.config import AppConfig  # noqa: E402
from ptarmigan_flow.ports.runtime import BackendWarmState  # noqa: E402
from ptarmigan_flow.stt.runtime_backend import (  # noqa: E402
    SpeechToTextRequestTimeoutError,
    STTRecoverySummary,
)


class _FakeRecorder:
    last_input_device_policy: str | None = None

    def __init__(
        self,
        sample_rate: int,
        channels: int,
        dtype: str,
        max_record_seconds: int,
        input_device: str | int | None = None,
        input_device_policy: str = "playback_friendly",
    ) -> None:
        del sample_rate, channels, dtype, max_record_seconds, input_device
        _FakeRecorder.last_input_device_policy = input_device_policy
        self.is_recording = False
        self.stream_active = True
        self.start_calls = 0
        self.stop_calls = 0
        self.close_calls = 0
        self.snapshot_calls = 0
        self.snapshot_audio = np.array([[0.1], [0.2]], dtype=np.float32)

    def start(self) -> None:
        self.start_calls += 1
        self.is_recording = True
        self.stream_active = True

    def stop(self, *, drain_started_at: float | None = None) -> np.ndarray:
        del drain_started_at
        self.stop_calls += 1
        self.is_recording = False
        self.stream_active = False
        return np.array([[0.25], [0.5]], dtype=np.float32)

    def close(self) -> None:
        self.close_calls += 1
        self.is_recording = False
        self.stream_active = False

    def is_stream_active(self) -> bool:
        return self.stream_active

    def snapshot(self) -> np.ndarray:
        self.snapshot_calls += 1
        return self.snapshot_audio.copy()


class _FakeTranscriber:
    def __init__(self, **kwargs) -> None:
        del kwargs
        self.calls: list[np.ndarray] = []
        self.idle_release_calls = 0
        self.warmup_calls = 0
        self.warmup_started = threading.Event()
        self.warmup_unblock = threading.Event()
        self.warmup_unblock.set()
        self._warm_state = BackendWarmState(
            resource_mode="in_process",
            ready=True,
            warmed=True,
            warmup_running=False,
            supports_keydown_warmup=False,
            last_activity_at_monotonic=time.monotonic(),
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        del sample_rate
        self.calls.append(audio)
        return "hello"

    def transcribe_stream(self, audio: np.ndarray, sample_rate: int):
        yield self.transcribe(audio, sample_rate)

    def supports_realtime_input(self) -> bool:
        return False

    def warm_state(self) -> BackendWarmState:
        return self._warm_state

    def warmup_for_low_latency(self) -> None:
        self.warmup_calls += 1
        self.warmup_started.set()
        self.warmup_unblock.wait(timeout=1.0)
        self._warm_state = BackendWarmState(
            resource_mode=self._warm_state.resource_mode,
            ready=True,
            warmed=True,
            warmup_running=False,
            supports_keydown_warmup=self._warm_state.supports_keydown_warmup,
            last_activity_at_monotonic=time.monotonic(),
        )

    def backend_summary(self) -> str:
        return "fake-backend"

    def maybe_release_idle_resources(self) -> None:
        self.idle_release_calls += 1

    def close(self) -> None:
        return None


class _FakeInjector:
    def __init__(self, **kwargs) -> None:
        del kwargs
        self.injected: list[str] = []

    def inject(self, text: str) -> None:
        self.injected.append(text)


class _FakeHotkeyMonitor:
    def __init__(
        self,
        key_name: str,
        on_press,
        on_release,
        *,
        max_hold_seconds: float | None = None,
        use_pynput_listener: bool = True,
    ) -> None:
        del key_name, max_hold_seconds
        self.on_press = on_press
        self.on_release = on_release
        self.use_pynput_listener = use_pynput_listener
        self.started = False
        self.pressed = False
        self.physical_state: bool | None = None

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def join(self) -> None:
        return None

    def is_pressed(self) -> bool:
        return self.pressed

    def notify_press(self) -> None:
        if self.pressed:
            return
        self.pressed = True
        self.on_press()

    def notify_release(self) -> bool:
        if not self.pressed:
            return False
        self.pressed = False
        self.on_release()
        return True

    def physical_pressed_state(self) -> bool | None:
        return self.physical_state


class _FakeActivityIndicator:
    def __init__(self) -> None:
        self.show_recording_calls = 0
        self.show_processing_calls = 0
        self.hide_calls = 0
        self.close_calls = 0

    def show_recording(self) -> None:
        self.show_recording_calls += 1

    def show_processing(self) -> None:
        self.show_processing_calls += 1

    def hide(self) -> None:
        self.hide_calls += 1

    def close(self) -> None:
        self.close_calls += 1


class _FakeTimer:
    instances: list[_FakeTimer] = []

    def __init__(self, interval, function, args=None, kwargs=None):
        self.interval = interval
        self.function = function
        self.args = tuple(args or ())
        self.kwargs = dict(kwargs or {})
        self.daemon = False
        self.started = False
        self.canceled = False
        _FakeTimer.instances.append(self)

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.canceled = True

    def fire(self) -> None:
        if self.canceled:
            return
        self.function(*self.args, **self.kwargs)


def _reset_fake_timer() -> None:
    _FakeTimer.instances = []


def test_stop_closes_cancellable_backend_before_waiting_for_transcription_lock(monkeypatch):
    daemon = _build_daemon(monkeypatch)
    events = []
    daemon._live_input_lock.acquire()

    def close():
        events.append("close")
        if daemon._live_input_lock.locked():
            daemon._live_input_lock.release()

    daemon.transcriber.cancel_pending_transcription = lambda: None
    daemon.transcriber.close = close
    daemon.stop()
    assert events
    assert daemon._stop_event.is_set()
    assert not daemon._live_input_lock.locked()


def _build_daemon(
    monkeypatch,
    *,
    config: AppConfig | None = None,
    use_pynput_listener: bool | None = None,
    post_processor=None,
    enable_streaming: bool = True,
    on_audio_input_unavailable=None,
) -> daemon_module.PtarmiganFlowDaemon:
    monkeypatch.setattr(daemon_module, "AudioRecorder", _FakeRecorder)

    def create_transcriber(_config, *, post_processor):
        transcriber = _FakeTranscriber()
        transcriber.post_processor = post_processor
        return transcriber

    monkeypatch.setattr(daemon_module, "create_runtime_stt_backend", create_transcriber)
    monkeypatch.setattr(daemon_module, "OutputInjector", _FakeInjector)
    monkeypatch.setattr(daemon_module, "HotkeyMonitor", _FakeHotkeyMonitor)
    monkeypatch.setattr(
        daemon_module,
        "create_activity_indicator",
        lambda *_args, **_kwargs: _FakeActivityIndicator(),
    )
    kwargs = {"use_pynput_listener": use_pynput_listener} if use_pynput_listener is not None else {}
    if on_audio_input_unavailable is not None:
        kwargs["on_audio_input_unavailable"] = on_audio_input_unavailable
    return daemon_module.PtarmiganFlowDaemon(
        config or AppConfig(),
        post_processor=post_processor,
        enable_streaming=enable_streaming,
        **kwargs,
    )


def _timeout_error(*, request_kind: str = "transcribe") -> SpeechToTextRequestTimeoutError:
    return SpeechToTextRequestTimeoutError(
        STTRecoverySummary(
            failure_kind="timeout",
            request_kind=request_kind,
            request_id=1,
            generation=1,
            backend_summary="backend=fake-backend",
            audio_seconds=1.0,
            timeout_seconds=0.1,
            started_at_monotonic=1.0,
            ended_at_monotonic=1.1,
            warm_state=None,
            restart_succeeded=True,
        )
    )


class _TTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_hotkey_down_ignored_while_transcription_busy(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    with daemon._state_lock:
        daemon._transcription_in_progress = True

    daemon._on_hotkey_down()

    assert daemon.recorder.start_calls == 0


def test_daemon_passes_explicit_pynput_listener_setting_to_hotkey_monitor(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch, use_pynput_listener=False)

    assert daemon.hotkey.use_pynput_listener is False


def test_hotkey_down_respects_cooldown(monkeypatch) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock.now)

    daemon.recorder.is_recording = True
    daemon._on_hotkey_up()
    assert daemon.recorder.stop_calls == 1

    clock.now = 10.1
    daemon._on_hotkey_down()
    assert daemon.recorder.start_calls == 0

    clock.now = 10.4
    daemon._on_hotkey_down()
    assert daemon.recorder.start_calls == 1


def test_hotkey_down_shows_recording_indicator(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)

    daemon._on_hotkey_down()

    assert daemon.recorder.start_calls == 1
    assert daemon.activity_indicator.show_recording_calls == 1


@pytest.mark.parametrize(
    ("enabled", "platform", "start_fails", "volume", "should_play"),
    [
        (False, "darwin", False, 0.65, False),
        (True, "linux", False, 0.65, False),
        (True, "darwin", True, 0.65, False),
        (True, "darwin", False, 0.0, False),
        (True, "darwin", False, 0.65, True),
    ],
)
def test_start_sound_only_plays_when_enabled_and_recording_starts(
    monkeypatch, enabled, platform, start_fails, volume, should_play
) -> None:
    config = AppConfig()
    config.audio.recording_start_sound = enabled
    config.audio.recording_start_sound_volume = volume
    events: list[object] = []

    class FakeStartSound:
        def __init__(self, sound_volume: float) -> None:
            events.append(("created", sound_volume))

        def play_in_background(self) -> None:
            assert daemon.recorder.is_recording
            events.append("sound")

    monkeypatch.setattr(daemon_module, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(daemon_module, "RecordingStartSound", FakeStartSound)
    daemon = _build_daemon(monkeypatch, config=config)
    monkeypatch.setattr(
        daemon.activity_indicator, "show_recording", lambda: events.append("indicator")
    )
    monkeypatch.setattr(daemon, "_maybe_start_keydown_warmup", lambda: events.append("warmup"))

    def fail_to_start() -> None:
        raise audio_recorder_module.AudioInputUnavailableError("unavailable")

    if start_fails:
        daemon.recorder.start = fail_to_start

    daemon._on_hotkey_down()
    daemon._on_hotkey_down()

    created = enabled and platform == "darwin" and volume > 0
    expected: list[object] = [("created", volume)] if created else []
    if should_play:
        expected.append("sound")
    if not start_fails:
        expected += ["indicator", "warmup"]
    assert events == expected


@pytest.mark.parametrize("enabled", [False, True])
def test_start_sound_is_loaded_when_the_daemon_runs(monkeypatch, enabled) -> None:
    config = AppConfig()
    config.audio.recording_start_sound = enabled
    monkeypatch.setattr(daemon_module, "sys", SimpleNamespace(platform="darwin"))
    daemon = _build_daemon(monkeypatch, config=config)
    loads: list[bool] = []
    if enabled:
        monkeypatch.setattr(
            daemon._recording_start_sound, "load_in_background", lambda: loads.append(True)
        )
    else:
        assert daemon._recording_start_sound is None
    monkeypatch.setattr(daemon, "_process_live_input_tick", daemon._stop_event.set)

    daemon.run_forever()

    assert loads == [True] * enabled


def test_hotkey_down_reports_wedged_audio_input_once(monkeypatch, caplog) -> None:
    calls: list[str] = []
    daemon = _build_daemon(monkeypatch, on_audio_input_unavailable=lambda: calls.append("wedged"))

    def raise_unavailable() -> None:
        daemon.recorder.start_calls += 1
        raise audio_recorder_module.AudioInputUnavailableError("wedged")

    daemon.recorder.start = raise_unavailable
    caplog.set_level(logging.ERROR, logger="ptarmigan_flow.daemon")

    daemon._on_hotkey_down()
    daemon._on_hotkey_down()

    assert daemon.recorder.start_calls == 2
    assert calls == ["wedged"]
    assert daemon.activity_indicator.show_recording_calls == 0
    assert daemon.activity_indicator.hide_calls >= 1
    assert "Audio input is wedged" in caplog.text
    assert "Failed to start recording" not in caplog.text


def test_wedged_audio_input_callback_errors_are_logged(monkeypatch, caplog) -> None:
    def failing_callback() -> None:
        raise RuntimeError("boom")

    daemon = _build_daemon(monkeypatch, on_audio_input_unavailable=failing_callback)

    def raise_unavailable() -> None:
        raise audio_recorder_module.AudioInputUnavailableError("wedged")

    daemon.recorder.start = raise_unavailable
    caplog.set_level(logging.ERROR, logger="ptarmigan_flow.daemon")

    daemon._on_hotkey_down()

    assert "Audio input unavailable callback failed" in caplog.text


def test_main_loop_reports_wedged_recorder_proactively_once(monkeypatch) -> None:
    calls: list[str] = []
    daemon = _build_daemon(monkeypatch)
    daemon._on_audio_input_unavailable = lambda: calls.append("wedged")
    monkeypatch.setattr(daemon_module, "_MAIN_LOOP_IDLE_SLEEP_SECONDS", 0.01)
    daemon.recorder.is_wedged = True
    ticks = SimpleNamespace(count=0)
    original_tick = daemon._report_audio_input_wedged_if_needed

    def counting_tick() -> None:
        original_tick()
        ticks.count += 1
        if ticks.count >= 3:
            daemon._stop_event.set()

    daemon._report_audio_input_wedged_if_needed = counting_tick

    daemon.run_forever()

    assert ticks.count == 3
    assert calls == ["wedged"]


def test_hotkey_press_wakes_idle_main_loop_for_live_input(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon._supports_realtime_input = True
    # Without the wake-up this idle sleep would outlast the test's wait below.
    monkeypatch.setattr(daemon_module, "_MAIN_LOOP_IDLE_SLEEP_SECONDS", 30.0)
    idle = threading.Event()
    ticked = threading.Event()

    def tick() -> None:
        (ticked if daemon.recorder.is_recording else idle).set()

    monkeypatch.setattr(daemon, "_process_live_input_tick", tick)
    loop = threading.Thread(target=daemon.run_forever, daemon=True)
    loop.start()
    try:
        assert idle.wait(5)
        daemon._on_hotkey_down()
        assert ticked.wait(5)
    finally:
        daemon.stop()
        loop.join(5)
    assert not loop.is_alive()


def test_live_tick_interval_comes_from_backend_when_it_offers_one(monkeypatch) -> None:
    default = _build_daemon(monkeypatch)
    assert default._live_tick_seconds == daemon_module._MAIN_LOOP_ACTIVE_SLEEP_SECONDS
    assert default._live_min_new_audio_seconds == daemon_module._LIVE_INPUT_MIN_NEW_AUDIO_SECONDS

    monkeypatch.setattr(_FakeTranscriber, "live_tick_seconds", lambda _self: 0.02, raising=False)
    config = AppConfig()
    config.audio.sample_rate = 16000
    daemon = _build_daemon(monkeypatch, config=config)
    daemon._supports_realtime_input = True
    daemon.recorder.is_recording = True
    pushed: list[int] = []

    def transcribe_stream(audio, _sample_rate):
        pushed.append(len(audio))
        return iter(())

    daemon.transcriber.transcribe_stream = transcribe_stream
    # One 32 ms microphone block is enough; the default would wait for 100 ms.
    for samples in (512, 1024, 1024):
        daemon.recorder.snapshot_audio = np.zeros((samples, 1), dtype=np.float32)
        daemon._process_live_input_tick()
    assert daemon._live_tick_seconds == 0.02
    assert pushed == [512, 1024]


def test_wedged_report_waits_for_in_flight_transcription(monkeypatch) -> None:
    calls: list[str] = []
    daemon = _build_daemon(monkeypatch, on_audio_input_unavailable=lambda: calls.append("wedged"))
    daemon.recorder.is_wedged = True

    daemon._transcription_in_progress = True
    daemon._report_audio_input_wedged_if_needed()
    assert calls == []

    daemon._transcription_in_progress = False
    daemon._audio_queue.put(object())
    daemon._report_audio_input_wedged_if_needed()
    assert calls == []

    daemon._audio_queue.get_nowait()
    daemon._report_audio_input_wedged_if_needed()
    assert calls == ["wedged"]


def test_main_loop_ignores_recorder_without_wedged_flag(monkeypatch) -> None:
    calls: list[str] = []
    daemon = _build_daemon(monkeypatch, on_audio_input_unavailable=lambda: calls.append("wedged"))

    daemon._report_audio_input_wedged_if_needed()
    daemon.recorder.is_wedged = False
    daemon._report_audio_input_wedged_if_needed()

    assert calls == []


def test_hotkey_down_starts_keydown_warmup_for_cold_backend(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.transcriber._warm_state = BackendWarmState(
        resource_mode="in_process",
        ready=True,
        warmed=False,
        warmup_running=False,
        supports_keydown_warmup=True,
        last_activity_at_monotonic=None,
    )

    daemon._on_hotkey_down()

    assert daemon.transcriber.warmup_started.wait(timeout=1.0) is True
    thread = daemon._keydown_warmup_thread
    if thread is not None:
        thread.join(timeout=1.0)
    assert daemon.transcriber.warmup_calls == 1


def test_keydown_warmup_skips_when_backend_is_recently_warm(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True
    daemon.transcriber._warm_state = BackendWarmState(
        resource_mode="in_process",
        ready=True,
        warmed=True,
        warmup_running=False,
        supports_keydown_warmup=True,
        last_activity_at_monotonic=100.0,
    )
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: 150.0)

    daemon._maybe_start_keydown_warmup()

    assert daemon.transcriber.warmup_calls == 0
    assert daemon._keydown_warmup_thread is None


def test_keydown_warmup_does_not_create_duplicate_workers(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True
    daemon.transcriber._warm_state = BackendWarmState(
        resource_mode="in_process",
        ready=True,
        warmed=False,
        warmup_running=False,
        supports_keydown_warmup=True,
        last_activity_at_monotonic=None,
    )
    daemon.transcriber.warmup_unblock.clear()

    daemon._maybe_start_keydown_warmup()
    assert daemon.transcriber.warmup_started.wait(timeout=1.0) is True

    daemon._maybe_start_keydown_warmup()

    thread = daemon._keydown_warmup_thread
    assert thread is not None
    daemon.transcriber.warmup_unblock.set()
    thread.join(timeout=1.0)
    assert daemon.transcriber.warmup_calls == 1


def test_keydown_warmup_aborts_if_recording_stops_before_lock(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True
    daemon.transcriber._warm_state = BackendWarmState(
        resource_mode="in_process",
        ready=True,
        warmed=False,
        warmup_running=False,
        supports_keydown_warmup=True,
        last_activity_at_monotonic=None,
    )
    daemon._live_input_lock.acquire()

    daemon._maybe_start_keydown_warmup()
    thread = daemon._keydown_warmup_thread
    assert thread is not None

    daemon.recorder.is_recording = False
    daemon._live_input_lock.release()
    thread.join(timeout=1.0)

    assert daemon.transcriber.warmup_calls == 0


def test_hotkey_up_schedules_delayed_stop(monkeypatch) -> None:
    _reset_fake_timer()
    monkeypatch.setattr(daemon_module.threading, "Timer", _FakeTimer)
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True

    daemon._on_hotkey_up()

    assert len(_FakeTimer.instances) == 1
    timer = _FakeTimer.instances[0]
    assert timer.started is True
    assert timer.interval == 0.25
    assert daemon.recorder.stop_calls == 0

    timer.fire()

    assert daemon.recorder.stop_calls == 1
    assert daemon._audio_queue.qsize() == 1


def test_hotkey_up_uses_short_tail_floor_for_default_realtime_model(monkeypatch) -> None:
    _reset_fake_timer()
    monkeypatch.setattr(daemon_module.threading, "Timer", _FakeTimer)
    config = AppConfig()
    config.stt.model = "voxtral:mistralai/Voxtral-Mini-4B-Realtime-2602"
    daemon = _build_daemon(monkeypatch, config=config)
    daemon.recorder.is_recording = True

    daemon._on_hotkey_up()

    assert len(_FakeTimer.instances) == 1
    timer = _FakeTimer.instances[0]
    assert timer.started is True
    assert timer.interval == 0.15
    assert daemon.recorder.stop_calls == 0

    timer.fire()

    assert daemon.recorder.stop_calls == 1
    assert daemon._audio_queue.qsize() == 1


def test_effective_release_tail_keeps_explicit_override_for_realtime(monkeypatch) -> None:
    config = AppConfig()
    config.stt.model = "voxtral:mistralai/Voxtral-Mini-4B-Realtime-2602"
    config.audio.release_tail_seconds = 0.1
    daemon = _build_daemon(monkeypatch, config=config)

    assert daemon._effective_release_tail_seconds() == 0.1


def test_effective_release_tail_keeps_default_for_granite(monkeypatch) -> None:
    config = AppConfig()
    config.stt.model = "granite:ibm-granite/granite-4.0-1b-speech"
    daemon = _build_daemon(monkeypatch, config=config)

    assert daemon._effective_release_tail_seconds() == 0.25


def test_hotkey_down_cancels_pending_delayed_stop(monkeypatch) -> None:
    _reset_fake_timer()
    monkeypatch.setattr(daemon_module.threading, "Timer", _FakeTimer)
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True

    daemon._on_hotkey_up()
    assert len(_FakeTimer.instances) == 1
    timer = _FakeTimer.instances[0]

    daemon._on_hotkey_down()

    assert timer.canceled is True
    assert daemon.recorder.stop_calls == 0


def test_stop_cancels_pending_delayed_stop(monkeypatch) -> None:
    _reset_fake_timer()
    monkeypatch.setattr(daemon_module.threading, "Timer", _FakeTimer)
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True

    daemon._on_hotkey_up()
    timer = _FakeTimer.instances[0]

    daemon.stop()

    assert timer.canceled is True
    assert daemon.recorder.close_calls == 1
    assert daemon.activity_indicator.hide_calls >= 1
    assert daemon.activity_indicator.close_calls == 1


def test_recover_stale_recording_closes_recorder(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    monotonic_values = iter([1.0, 1.2, 1.8, 2.4])
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: next(monotonic_values))

    daemon.recorder.is_recording = True
    daemon.recorder.stream_active = False

    daemon._recover_stale_recording_if_needed()
    daemon._recover_stale_recording_if_needed()
    daemon._recover_stale_recording_if_needed()
    assert daemon.recorder.close_calls == 0

    daemon._recover_stale_recording_if_needed()
    assert daemon.recorder.close_calls == 1
    assert daemon.recorder.is_recording is False


def test_live_input_tick_injects_delta_for_realtime_backend(monkeypatch) -> None:
    config = AppConfig()
    config.audio.sample_rate = 10
    daemon = _build_daemon(monkeypatch, config=config)
    daemon._supports_realtime_input = True
    daemon.recorder.is_recording = True
    daemon.recorder.snapshot_audio = np.arange(4, dtype=np.float32).reshape(-1, 1)

    daemon.transcriber.transcribe_stream = lambda *_args, **_kwargs: iter(["he"])

    daemon._process_live_input_tick()

    assert daemon.recorder.snapshot_calls == 1
    assert daemon.injector.injected == ["he"]
    assert daemon._live_emitted_text == "he"
    assert daemon._live_last_snapshot_samples == 4


def test_live_input_tick_applies_corrections_and_holds_partial_words(monkeypatch) -> None:
    from ptarmigan_flow.text_processing.repository import TomlCorrectionRepository

    rules = TomlCorrectionRepository().build_ruleset_from_tables(
        {"issue": ["一周"]}, {}, source_label="test"
    )
    config = AppConfig()
    config.audio.sample_rate = 10
    daemon = _build_daemon(monkeypatch, config=config, post_processor=rules)
    daemon._supports_realtime_input = True
    daemon.recorder.is_recording = True

    for samples, update in enumerate(["この一", "この一周", "この一周を作成"], start=1):
        daemon.recorder.snapshot_audio = np.zeros((samples * 4, 1), dtype=np.float32)
        daemon.transcriber.transcribe_stream = lambda *_a, _u=update, **_k: iter([_u])
        daemon._process_live_input_tick()

    assert "".join(daemon.injector.injected) == "このissueを作成"
    assert daemon._live_emitted_text == "このissueを作成"


def test_live_input_tick_skips_when_stop_requested(monkeypatch) -> None:
    config = AppConfig()
    config.audio.sample_rate = 10
    daemon = _build_daemon(monkeypatch, config=config)
    daemon._supports_realtime_input = True
    daemon.recorder.is_recording = True
    daemon.recorder.snapshot_audio = np.arange(4, dtype=np.float32).reshape(-1, 1)
    with daemon._state_lock:
        daemon._live_stop_requested = True

    daemon.transcriber.transcribe_stream = lambda *_args, **_kwargs: iter(["he"])

    daemon._process_live_input_tick()

    assert daemon.recorder.snapshot_calls == 0
    assert daemon.injector.injected == []
    assert daemon._live_emitted_text == ""


def test_stop_recording_queues_emitted_prefix_in_live_input_mode(monkeypatch) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon._supports_realtime_input = True
    daemon.recorder.is_recording = True
    with daemon._state_lock:
        daemon._live_emitted_text = "he"
        daemon._live_last_snapshot_samples = 10

    daemon._stop_recording_and_queue_audio(reason="hotkey-release")

    item = daemon._audio_queue.get_nowait()
    assert item.emitted_prefix == "he"
    assert item.audio.shape == (2, 1)
    assert daemon._live_emitted_text == ""
    assert daemon._live_last_snapshot_samples == 0


def test_stop_recording_queued_audio_shows_processing_indicator(monkeypatch) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon.recorder.is_recording = True

    daemon._stop_recording_and_queue_audio(reason="hotkey-release")

    assert daemon._audio_queue.qsize() == 1
    assert daemon.activity_indicator.show_processing_calls == 1


@pytest.mark.parametrize(
    ("release_tail", "lock_wait", "expected_sleeps"),
    [
        (0.25, 0.0, [0.06]),
        (0.25, 0.03, [0.03]),
        (0.25, 0.10, []),
        (0.0, 0.03, [0.03]),
    ],
)
def test_hotkey_release_overlaps_recorder_drain_with_transcriber_lock_wait(
    monkeypatch,
    release_tail,
    lock_wait,
    expected_sleeps,
) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = release_tail
    daemon = _build_daemon(monkeypatch, config=config)
    recorder = audio_recorder_module.AudioRecorder(16000, 1, "float32", 30)
    daemon.recorder = recorder
    clock = SimpleNamespace(now=0.0)
    tail_frames = np.array([[0.75]], dtype=np.float32)
    sleeps = []
    stream_events = []

    def advance(seconds: float) -> None:
        late_callback_at = release_tail + 0.055
        if clock.now < late_callback_at <= clock.now + seconds:
            recorder._callback(tail_frames, 1, None, 0)
        clock.now += seconds

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        advance(seconds)

    def acquire(*, timeout: float) -> bool:
        assert clock.now == pytest.approx(release_tail)
        assert timeout == daemon_module._LIVE_INPUT_STOP_LOCK_TIMEOUT_SECONDS
        advance(lock_wait)
        return True

    stream = SimpleNamespace(
        start=lambda: None,
        stop=lambda: stream_events.append(("stop", clock.now)),
        close=lambda: stream_events.append(("close", clock.now)),
    )
    monkeypatch.setattr(audio_recorder_module.sd, "InputStream", lambda **_kwargs: stream)
    monkeypatch.setattr(recorder, "_resolve_input_device", lambda: None)
    monkeypatch.setattr(
        audio_recorder_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep),
    )
    monkeypatch.setattr(daemon_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(daemon_module.threading, "Timer", _FakeTimer)
    daemon._live_input_lock = SimpleNamespace(acquire=acquire, release=lambda: None)

    recorder.start()
    daemon._on_hotkey_up()
    if release_tail:
        timer = daemon._pending_stop_timer
        assert timer is not None and timer.started
        assert not stream_events
        advance(timer.interval)
        timer.fire()

    assert sleeps == pytest.approx(expected_sleeps)
    assert [event for event, _ in stream_events] == ["stop", "close"]
    expected_stop_at = release_tail + max(0.06, lock_wait)
    assert [when for _, when in stream_events] == pytest.approx([expected_stop_at] * 2)
    np.testing.assert_array_equal(daemon._audio_queue.get_nowait().audio, tail_frames)


def _run_one_queued_item(daemon, monkeypatch) -> None:
    task_done = daemon._audio_queue.task_done

    def finish():
        task_done()
        daemon._stop_event.set()

    with monkeypatch.context() as patch:
        patch.setattr(daemon._audio_queue, "task_done", finish)
        daemon._worker_loop()
    daemon._stop_event.clear()
    assert daemon._audio_queue.unfinished_tasks == 0


def _utterance_timing(caplog) -> list[dict[str, str]]:
    summaries = []
    for record in caplog.records:
        message = record.getMessage()
        if message.startswith("utterance_timing "):
            assert record.levelno == logging.DEBUG
            assert record.exc_info is None and record.stack_info is None
            fields = dict(field.split("=", 1) for field in message.split()[1:])
            assert re.fullmatch("[0-9a-f]{32}", fields.pop("task_id"))
            summaries.append(fields)
    return summaries


def test_debug_release_timing_separates_stream_steps_correction_and_output(monkeypatch, caplog):
    config = AppConfig()
    config.audio.release_tail_seconds = 0.25
    clock = SimpleNamespace(now=100.0)

    def correct(text):
        clock.now += 0.02
        return text.upper()

    daemon = _build_daemon(
        monkeypatch, config=config, post_processor=SimpleNamespace(apply=correct)
    )
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(daemon_module.threading, "Timer", _FakeTimer)
    caplog.set_level(logging.DEBUG, logger=daemon_module.__name__)
    stop = daemon.recorder.stop

    def stop_with_delay(**kwargs):
        clock.now += 0.06
        return stop(**kwargs)

    def acquire(*, timeout):
        stop_timeout = daemon_module._LIVE_INPUT_STOP_LOCK_TIMEOUT_SECONDS
        clock.now += 0.04 if timeout == stop_timeout else 0.03
        return True

    def stream(*_args):
        processor = daemon.transcriber.post_processor
        clock.now += 0.12
        yield processor.apply("private")
        clock.now += 0.08
        yield processor.apply("private transcript")
        clock.now += 0.03

    injected = []

    def inject(text):
        assert _utterance_timing(caplog) == []
        clock.now += 0.05
        injected.append(text)
        return True

    daemon.recorder.stop = stop_with_delay
    daemon._live_input_lock = SimpleNamespace(acquire=acquire, release=lambda: None)
    daemon.transcriber.transcribe_stream = stream
    daemon.injector.inject = inject

    daemon.recorder.start()
    daemon._on_hotkey_up()
    clock.now += 0.26
    daemon._pending_stop_timer.fire()
    clock.now += 0.10
    _run_one_queued_item(daemon, monkeypatch)

    assert injected == ["PRIVATE", " TRANSCRIPT"]
    assert _utterance_timing(caplog) == [
        {
            "outcome": "output_completed",
            "release_to_stop_lock_ms": "260.0",
            "stop_lock_wait_ms": "40.0",
            "recorder_stop_ms": "60.0",
            "release_to_queue_ms": "360.0",
            "queue_wait_ms": "100.0",
            "deferred_ms": "-",
            "worker_lock_wait_ms": "30.0",
            "stt_ms": "230.0",
            "release_to_first_result_ms": "610.0",
            "correction_ms": "40.0",
            "release_to_stt_done_ms": "860.0",
            "output_ms": "100.0",
            "release_to_first_output_done_ms": "680.0",
            "release_to_output_done_ms": "830.0",
        }
    ]
    assert daemon_module.active_utterance.get() is None


def test_debug_release_timing_accumulates_deferred_and_queue_waits(monkeypatch, caplog):
    config = AppConfig()
    config.audio.release_tail_seconds = 0
    daemon = _build_daemon(monkeypatch, config=config, enable_streaming=False)
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock.now)
    caplog.set_level(logging.DEBUG, logger=daemon_module.__name__)
    acquisitions = iter([(0.35, False), (0, True), (2, False), (0, True), (0.02, True)])

    def acquire(**_kwargs):
        seconds, acquired = next(acquisitions)
        clock.now += seconds
        return acquired

    def transcribe(*_args):
        clock.now += 0.05
        return "private transcript"

    def inject(_text):
        clock.now += 0.06
        return True

    daemon._live_input_lock = SimpleNamespace(acquire=acquire, release=lambda: None)
    daemon.transcriber.transcribe = transcribe
    daemon.injector.inject = inject
    daemon.recorder.start()
    daemon._on_hotkey_up()
    clock.now += 0.30
    daemon._flush_pending_final_audio_if_ready()
    clock.now += 0.10
    _run_one_queued_item(daemon, monkeypatch)
    assert _utterance_timing(caplog) == []
    clock.now += 0.40
    daemon._flush_pending_final_audio_if_ready()
    clock.now += 0.20
    _run_one_queued_item(daemon, monkeypatch)

    (summary,) = _utterance_timing(caplog)
    assert summary["outcome"] == "output_completed"
    assert summary["stop_lock_wait_ms"] == "350.0"
    assert summary["release_to_queue_ms"] == "650.0"
    assert summary["queue_wait_ms"] == "300.0"
    assert summary["deferred_ms"] == "700.0"
    assert summary["worker_lock_wait_ms"] == "2020.0"
    assert summary["stt_ms"] == "50.0"
    assert summary["release_to_stt_done_ms"] == "3420.0"
    assert summary["correction_ms"] == "-"
    assert summary["output_ms"] == "60.0"
    assert summary["release_to_output_done_ms"] == "3480.0"


@pytest.mark.parametrize(
    ("scenario", "outcome", "stt_ms", "stt_done_ms", "output_ms"),
    [
        ("empty_audio", "empty_audio", "-", "-", "-"),
        ("stop_failed", "recorder_stop_failed", "-", "-", "-"),
        ("stt_empty", "no_result", "25.0", "25.0", "-"),
        ("unchanged_prefix", "no_output", "25.0", "25.0", "-"),
        ("stt_failed", "failed", "25.0", "-", "-"),
        ("correction_failed", "failed", "25.0", "-", "-"),
        ("output_skipped", "no_output", "25.0", "25.0", "40.0"),
        ("output_failed", "failed", "25.0", "25.0", "40.0"),
    ],
)
def test_debug_release_timing_without_completed_output(
    monkeypatch, caplog, scenario, outcome, stt_ms, stt_done_ms, output_ms
):
    config = AppConfig()
    config.audio.release_tail_seconds = 0
    clock = SimpleNamespace(now=100.0)

    def correct(_text):
        clock.now += 0.03
        raise RuntimeError("private correction prompt")

    daemon = _build_daemon(
        monkeypatch,
        config=config,
        enable_streaming=scenario == "unchanged_prefix",
        post_processor=SimpleNamespace(apply=correct),
    )
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock.now)
    caplog.set_level(logging.DEBUG, logger=daemon_module.__name__)
    stop = daemon.recorder.stop

    def stop_capture(**kwargs):
        audio = stop(**kwargs)
        if scenario == "stop_failed":
            raise RuntimeError("/private/audio.wav")
        return audio[:0] if scenario == "empty_audio" else audio

    def transcribe(*_args):
        clock.now += 0.025
        if scenario == "stt_failed":
            raise RuntimeError("private prompt and API response")
        if scenario == "correction_failed":
            return daemon.transcriber.post_processor.apply("private transcript")
        return "" if scenario == "stt_empty" else "private transcript"

    def inject(text):
        clock.now += 0.04
        if scenario == "output_failed":
            raise RuntimeError(f"private command containing {text}")
        return False

    daemon.recorder.stop = stop_capture
    daemon.transcriber.transcribe = transcribe
    daemon.injector.inject = inject
    if scenario == "unchanged_prefix":
        daemon._supports_realtime_input = True
        daemon._live_emitted_text = "private transcript"
    daemon.recorder.start()
    daemon._on_hotkey_up()
    if not daemon._audio_queue.empty():
        _run_one_queued_item(daemon, monkeypatch)

    (summary,) = _utterance_timing(caplog)
    saw_result = scenario in {
        "unchanged_prefix",
        "correction_failed",
        "output_skipped",
        "output_failed",
    }
    assert summary == {
        "outcome": outcome,
        "release_to_stop_lock_ms": "0.0",
        "stop_lock_wait_ms": "0.0",
        "recorder_stop_ms": "0.0",
        "release_to_queue_ms": "0.0" if stt_ms != "-" else "-",
        "queue_wait_ms": "0.0" if stt_ms != "-" else "-",
        "deferred_ms": "-",
        "worker_lock_wait_ms": "0.0" if stt_ms != "-" else "-",
        "stt_ms": stt_ms,
        "release_to_first_result_ms": "25.0" if saw_result else "-",
        "correction_ms": "30.0" if scenario == "correction_failed" else "-",
        "release_to_stt_done_ms": stt_done_ms,
        "output_ms": output_ms,
        "release_to_first_output_done_ms": "-",
        "release_to_output_done_ms": "-",
    }


def test_release_does_not_create_timing_at_info_level(monkeypatch, caplog):
    config = AppConfig()
    config.audio.release_tail_seconds = 0
    daemon = _build_daemon(monkeypatch, config=config)
    caplog.set_level(logging.INFO, logger=daemon_module.__name__)

    daemon.recorder.start()
    daemon._on_hotkey_up()

    assert daemon._audio_queue.get_nowait().timing is None
    assert _utterance_timing(caplog) == []


def test_worker_streaming_skips_already_emitted_prefix(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.transcriber.transcribe_stream = lambda *_args, **_kwargs: iter(["hello"])
    daemon._audio_queue.put(
        daemon_module._QueuedAudio(
            audio=np.array([[0.25], [0.5]], dtype=np.float32),
            emitted_prefix="he",
        )
    )

    worker = threading.Thread(target=daemon._worker_loop, daemon=True)
    worker.start()
    daemon._audio_queue.join()
    daemon._stop_event.set()
    worker.join(timeout=1.0)

    assert daemon.injector.injected == ["llo"]
    assert daemon.activity_indicator.hide_calls == 1


def test_worker_runs_final_transcription_after_keydown_warmup(monkeypatch) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon.recorder.is_recording = True
    daemon.transcriber._warm_state = BackendWarmState(
        resource_mode="in_process",
        ready=True,
        warmed=False,
        warmup_running=False,
        supports_keydown_warmup=True,
        last_activity_at_monotonic=None,
    )

    daemon._maybe_start_keydown_warmup()
    assert daemon.transcriber.warmup_started.wait(timeout=1.0) is True
    warmup_thread = daemon._keydown_warmup_thread
    if warmup_thread is not None:
        warmup_thread.join(timeout=1.0)

    daemon._stop_recording_and_queue_audio(reason="hotkey-release")

    worker = threading.Thread(target=daemon._worker_loop, daemon=True)
    worker.start()
    daemon._audio_queue.join()
    daemon._stop_event.set()
    worker.join(timeout=1.0)

    assert daemon.transcriber.warmup_calls == 1
    assert len(daemon.transcriber.calls) == 1
    assert daemon.injector.injected == ["hello"]


def test_worker_waits_for_live_input_lock_before_transcribing(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon._audio_queue.put(
        daemon_module._QueuedAudio(
            audio=np.array([[0.25], [0.5]], dtype=np.float32),
            emitted_prefix="",
        )
    )

    daemon._live_input_lock.acquire()
    worker = threading.Thread(target=daemon._worker_loop, daemon=True)
    worker.start()
    time.sleep(0.05)

    assert daemon.transcriber.calls == []

    daemon._live_input_lock.release()
    daemon._audio_queue.join()
    daemon._stop_event.set()
    worker.join(timeout=1.0)

    assert len(daemon.transcriber.calls) == 1


def test_indicator_stays_visible_until_inject_finishes(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.transcriber.transcribe_stream = lambda *_args, **_kwargs: iter(["hello"])
    daemon._audio_queue.put(
        daemon_module._QueuedAudio(
            audio=np.array([[0.25], [0.5]], dtype=np.float32),
            emitted_prefix="",
        )
    )
    entered = threading.Event()
    unblock = threading.Event()

    def _blocking_inject(text: str) -> None:
        entered.set()
        unblock.wait(timeout=1.0)
        daemon.injector.injected.append(text)

    daemon.injector.inject = _blocking_inject
    worker = threading.Thread(target=daemon._worker_loop, daemon=True)
    worker.start()

    assert entered.wait(timeout=1.0) is True
    assert daemon.activity_indicator.hide_calls == 0

    unblock.set()
    daemon._audio_queue.join()
    daemon._stop_event.set()
    worker.join(timeout=1.0)

    assert daemon.activity_indicator.hide_calls == 1


def test_recover_missed_hotkey_release_stops_recording(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True
    daemon.hotkey.pressed = False

    monotonic_values = iter([1.0, 1.4, 1.4, 1.41])
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: next(monotonic_values))

    daemon._recover_missed_hotkey_release_if_needed()
    assert daemon._audio_queue.qsize() == 0

    daemon._recover_missed_hotkey_release_if_needed()
    assert daemon.recorder.stop_calls == 1
    assert daemon._audio_queue.qsize() == 1


def test_recover_missed_hotkey_release_clears_hotkey_state_for_next_press(
    monkeypatch,
) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock.now)

    daemon.hotkey.notify_press()
    assert daemon.recorder.start_calls == 1
    assert daemon.hotkey.is_pressed() is True

    daemon.hotkey.pressed = False
    clock.now = 10.1
    daemon._recover_missed_hotkey_release_if_needed()
    clock.now = 10.5
    daemon._recover_missed_hotkey_release_if_needed()

    assert daemon.hotkey.is_pressed() is False
    assert daemon.recorder.stop_calls == 1

    clock.now = 10.8
    daemon.hotkey.notify_press()

    assert daemon.recorder.start_calls == 2


def test_recover_missed_hotkey_release_prefers_physical_pressed_state(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True
    daemon.hotkey.pressed = False
    daemon.hotkey.physical_state = True

    monotonic_values = iter([1.0, 1.4])
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: next(monotonic_values))

    daemon._recover_missed_hotkey_release_if_needed()
    daemon._recover_missed_hotkey_release_if_needed()

    assert daemon.recorder.stop_calls == 0
    assert daemon._audio_queue.qsize() == 0


def test_recover_missed_hotkey_release_preserves_pending_delayed_stop_after_notify_release(
    monkeypatch,
) -> None:
    _reset_fake_timer()
    monkeypatch.setattr(daemon_module.threading, "Timer", _FakeTimer)
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True
    daemon.hotkey.pressed = False
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock.now)

    def notify_release_already_consumed() -> bool:
        daemon._on_hotkey_up()
        return False

    daemon.hotkey.notify_release = notify_release_already_consumed

    daemon._recover_missed_hotkey_release_if_needed()
    clock.now = 1.4
    daemon._recover_missed_hotkey_release_if_needed()

    assert len(_FakeTimer.instances) == 1
    timer = _FakeTimer.instances[0]
    assert timer.started is True
    assert daemon.recorder.stop_calls == 0
    assert daemon._audio_queue.qsize() == 0

    timer.fire()

    assert daemon.recorder.stop_calls == 1
    assert daemon._audio_queue.qsize() == 1


def test_recover_missed_hotkey_release_transient_physical_false_keeps_recording(
    monkeypatch,
) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.recorder.is_recording = True
    daemon.hotkey.pressed = True
    daemon.hotkey.physical_state = False
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock.now)

    daemon._recover_missed_hotkey_release_if_needed()

    daemon.hotkey.physical_state = True
    clock.now = 1.4
    daemon._recover_missed_hotkey_release_if_needed()

    assert daemon.hotkey.is_pressed() is True
    assert daemon.recorder.stop_calls == 0
    assert daemon._audio_queue.qsize() == 0
    assert daemon._hotkey_not_pressed_since_monotonic is None


def test_recover_missed_hotkey_release_sustained_physical_false_keeps_recording_after_debounce(
    monkeypatch,
) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon.recorder.is_recording = True
    daemon.hotkey.pressed = True
    daemon.hotkey.physical_state = False

    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: clock.now)

    daemon._recover_missed_hotkey_release_if_needed()
    clock.now = 1.4
    daemon._recover_missed_hotkey_release_if_needed()

    assert daemon.hotkey.is_pressed() is True
    assert daemon.recorder.stop_calls == 0
    assert daemon._audio_queue.qsize() == 0
    assert daemon._hotkey_not_pressed_since_monotonic is None


def test_append_only_delta_tolerates_non_monotonic_tail() -> None:
    delta = daemon_module.PtarmiganFlowDaemon._append_only_delta("hellp", "hello world")
    assert delta == "o world"


def test_append_only_delta_keeps_phrase_overlap_without_aggressive_trim() -> None:
    previous = "同じ情報が2度入力される場合があるのでその対策を行います"
    current = (
        "同じ情報が2度入力される場合があるのでその対策を行います"
        "場合があるのでその対策を行ってください"
    )
    delta = daemon_module.PtarmiganFlowDaemon._append_only_delta(previous, current)
    assert delta == "場合があるのでその対策を行ってください"


def test_worker_uses_final_transcribe_once_when_emitted_prefix_exists(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon.transcriber.transcribe_stream = lambda *_args, **_kwargs: iter(["WRONG"])
    daemon.transcriber.transcribe = lambda *_args, **_kwargs: "hello"
    daemon._audio_queue.put(
        daemon_module._QueuedAudio(
            audio=np.array([[0.25], [0.5]], dtype=np.float32),
            emitted_prefix="he",
        )
    )

    worker = threading.Thread(target=daemon._worker_loop, daemon=True)
    worker.start()
    daemon._audio_queue.join()
    daemon._stop_event.set()
    worker.join(timeout=1.0)

    assert daemon.injector.injected == ["llo"]


def test_realtime_backend_finalizes_with_no_emitted_prefix(monkeypatch) -> None:
    monkeypatch.setattr(_FakeTranscriber, "supports_realtime_input", lambda _: True)
    daemon = _build_daemon(monkeypatch)
    audio = np.zeros((16, 1), dtype=np.float32)
    calls = []

    def transcribe(snapshot, sample_rate):
        assert snapshot is audio
        assert sample_rate == daemon.config.audio.sample_rate
        calls.append("final")
        return "hello"

    def unexpected_stream(*args):
        pytest.fail("Final transcription must finalize the realtime session")

    daemon.transcriber.transcribe = transcribe
    daemon.transcriber.transcribe_stream = unexpected_stream
    daemon._transcribe_final_audio(daemon_module._QueuedAudio(audio=audio))

    assert calls == ["final"]
    assert daemon.injector.injected == ["hello"]


def test_worker_skips_consecutive_duplicate_streaming_delta(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon._audio_queue.put(
        daemon_module._QueuedAudio(
            audio=np.array([[0.25], [0.5]], dtype=np.float32),
            emitted_prefix="",
        )
    )
    daemon.transcriber.transcribe_stream = lambda *_args, **_kwargs: iter(["a", "b", "c"])
    daemon._append_only_delta = lambda *_args, **_kwargs: "dup"  # type: ignore[method-assign]

    worker = threading.Thread(target=daemon._worker_loop, daemon=True)
    worker.start()
    daemon._audio_queue.join()
    daemon._stop_event.set()
    worker.join(timeout=1.0)

    assert daemon.injector.injected == ["dup"]


def test_daemon_passes_audio_input_device_policy_to_recorder(monkeypatch) -> None:
    config = AppConfig()
    config.audio.input_device_policy = "external_preferred"
    _build_daemon(monkeypatch, config=config)

    assert _FakeRecorder.last_input_device_policy == "external_preferred"


def test_release_idle_transcriber_resources_when_idle(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon._release_idle_transcriber_resources_if_needed()

    assert daemon.transcriber.idle_release_calls == 1


def test_release_idle_transcriber_resources_skips_when_busy(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)

    daemon.recorder.is_recording = True
    daemon._release_idle_transcriber_resources_if_needed()
    assert daemon.transcriber.idle_release_calls == 0

    daemon.recorder.is_recording = False
    with daemon._state_lock:
        daemon._transcription_in_progress = True
    daemon._release_idle_transcriber_resources_if_needed()
    assert daemon.transcriber.idle_release_calls == 0

    with daemon._state_lock:
        daemon._transcription_in_progress = False
    daemon._audio_queue.put(object())
    daemon._release_idle_transcriber_resources_if_needed()
    assert daemon.transcriber.idle_release_calls == 0


def test_stop_recording_defers_final_transcription_when_live_lock_is_busy(monkeypatch) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon._supports_realtime_input = True
    daemon.recorder.is_recording = True
    with daemon._state_lock:
        daemon._live_emitted_text = "latest-prefix"

    monkeypatch.setattr(daemon_module, "_LIVE_INPUT_STOP_LOCK_TIMEOUT_SECONDS", 0.01)
    daemon._live_input_lock.acquire()
    try:
        daemon._stop_recording_and_queue_audio(reason="hotkey-release-reconciled")
    finally:
        if daemon._live_input_lock.locked():
            daemon._live_input_lock.release()

    assert daemon.recorder.stop_calls == 1
    assert daemon._audio_queue.qsize() == 0
    assert daemon.activity_indicator.show_processing_calls == 1
    assert daemon._pending_final_audio is not None
    assert daemon._pending_final_audio.emitted_prefix == "latest-prefix"


def test_stop_recording_defers_final_transcription_when_non_realtime_lock_is_busy(
    monkeypatch,
) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon.recorder.is_recording = True

    monkeypatch.setattr(daemon_module, "_LIVE_INPUT_STOP_LOCK_TIMEOUT_SECONDS", 0.01)
    daemon._live_input_lock.acquire()
    try:
        daemon._stop_recording_and_queue_audio(reason="hotkey-release-reconciled")
    finally:
        if daemon._live_input_lock.locked():
            daemon._live_input_lock.release()

    assert daemon.recorder.stop_calls == 1
    assert daemon._audio_queue.qsize() == 0
    assert daemon.activity_indicator.show_processing_calls == 1
    assert daemon._pending_final_audio is not None
    assert daemon._pending_final_audio.emitted_prefix == ""
    assert daemon._pending_final_audio_reason == "hotkey-release-reconciled"
    assert daemon._pending_final_audio_created_at_monotonic is not None


def test_flush_pending_final_audio_queues_after_live_lock_releases(monkeypatch) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon._supports_realtime_input = True
    daemon.recorder.is_recording = True
    with daemon._state_lock:
        daemon._live_emitted_text = "latest-prefix"

    monkeypatch.setattr(daemon_module, "_LIVE_INPUT_STOP_LOCK_TIMEOUT_SECONDS", 0.01)
    daemon._live_input_lock.acquire()
    daemon._stop_recording_and_queue_audio(reason="hotkey-release-reconciled")
    daemon._live_input_lock.release()

    daemon._flush_pending_final_audio_if_ready()

    item = daemon._audio_queue.get_nowait()
    assert item.emitted_prefix == "latest-prefix"
    assert daemon._pending_final_audio is None
    assert daemon._pending_final_audio_reason is None


def test_flush_pending_final_audio_drops_stale_audio_and_allows_next_recording(
    monkeypatch, caplog
) -> None:
    daemon = _build_daemon(monkeypatch)
    caplog.set_level(logging.DEBUG, logger=daemon_module.__name__)
    with daemon._state_lock:
        daemon._pending_final_audio = daemon_module._QueuedAudio(
            audio=np.array([[0.25], [0.5]], dtype=np.float32),
            timing=daemon_module.UtteranceTiming(released_at=0.95),
        )
        daemon._pending_final_audio_reason = "hotkey-release-reconciled"
        daemon._pending_final_audio_created_at_monotonic = 1.0

    monkeypatch.setattr(daemon_module, "_PENDING_FINAL_AUDIO_TIMEOUT_SECONDS", 0.1, raising=False)
    monkeypatch.setattr(daemon_module.time, "monotonic", lambda: 1.2)

    daemon._flush_pending_final_audio_if_ready()

    assert daemon._audio_queue.qsize() == 0
    assert daemon._pending_final_audio is None
    assert daemon._pending_final_audio_reason is None
    assert daemon._pending_final_audio_created_at_monotonic is None
    assert daemon.activity_indicator.hide_calls == 1
    (summary,) = _utterance_timing(caplog)
    assert summary["outcome"] == "deferred_timeout"
    assert summary["deferred_ms"] == "200.0"
    assert summary["release_to_queue_ms"] == "-"
    assert summary["release_to_output_done_ms"] == "-"

    daemon._on_hotkey_down()

    assert daemon.recorder.start_calls == 1
    assert daemon.activity_indicator.show_recording_calls == 1


def test_hotkey_down_ignores_press_while_final_transcription_is_pending(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    with daemon._state_lock:
        daemon._pending_final_audio = daemon_module._QueuedAudio(audio=np.zeros((2, 1)))

    daemon._on_hotkey_down()

    assert daemon.recorder.start_calls == 0


def test_stop_recording_logs_info_when_keydown_warmup_holds_lock(monkeypatch, caplog) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon.recorder.is_recording = True
    daemon.transcriber._warm_state = BackendWarmState(
        resource_mode="in_process",
        ready=True,
        warmed=False,
        warmup_running=False,
        supports_keydown_warmup=True,
        last_activity_at_monotonic=None,
    )

    monkeypatch.setattr(daemon_module, "_LIVE_INPUT_STOP_LOCK_TIMEOUT_SECONDS", 0.01)
    daemon.transcriber.warmup_unblock.clear()
    daemon._maybe_start_keydown_warmup()
    assert daemon.transcriber.warmup_started.wait(timeout=1.0) is True

    with caplog.at_level(logging.INFO, logger=daemon_module.__name__):
        daemon._stop_recording_and_queue_audio(reason="hotkey-release-reconciled")

    daemon.transcriber.warmup_unblock.set()
    thread = daemon._keydown_warmup_thread
    if thread is not None:
        thread.join(timeout=1.0)

    assert any(
        "Keydown warmup still held transcriber lock during stop" in entry.message
        for entry in caplog.records
    )


def test_worker_defers_audio_instead_of_blocking_forever_when_live_lock_is_busy(
    monkeypatch,
) -> None:
    daemon = _build_daemon(monkeypatch)
    daemon._audio_queue.put(
        daemon_module._QueuedAudio(
            audio=np.array([[0.25], [0.5]], dtype=np.float32),
            emitted_prefix="",
        )
    )

    monkeypatch.setattr(
        daemon_module,
        "_WORKER_LIVE_INPUT_LOCK_TIMEOUT_SECONDS",
        0.01,
        raising=False,
    )
    daemon._live_input_lock.acquire()
    worker = threading.Thread(target=daemon._worker_loop, daemon=True)
    try:
        worker.start()
        time.sleep(0.05)

        assert daemon._audio_queue.unfinished_tasks == 0
        assert daemon._pending_final_audio is not None
        assert daemon._pending_final_audio_reason == "worker-live-lock-timeout"
        assert daemon._transcription_in_progress is False
    finally:
        if daemon._live_input_lock.locked():
            daemon._live_input_lock.release()
        daemon._stop_event.set()
        worker.join(timeout=1.0)


def test_stop_recording_force_closes_recorder_when_stop_fails(monkeypatch) -> None:
    config = AppConfig()
    config.audio.release_tail_seconds = 0.0
    daemon = _build_daemon(monkeypatch, config=config)
    daemon.recorder.is_recording = True

    def _raising_stop(*, drain_started_at: float | None = None) -> np.ndarray:
        del drain_started_at
        daemon.recorder.stop_calls += 1
        raise RuntimeError("stop failed")

    daemon.recorder.stop = _raising_stop  # type: ignore[method-assign]

    daemon._stop_recording_and_queue_audio(reason="hotkey-release")

    assert daemon.recorder.stop_calls == 1
    assert daemon.recorder.close_calls == 1
    assert daemon.recorder.is_recording is False
    assert daemon.activity_indicator.hide_calls == 1
    assert daemon._audio_queue.qsize() == 0


def test_worker_recovers_from_recoverable_stt_failure(monkeypatch) -> None:
    daemon = _build_daemon(monkeypatch)
    stderr = _TTYBuffer()
    monkeypatch.setattr(daemon_module.sys, "stderr", stderr)

    def _raise_timeout(*_args, **_kwargs) -> str:
        raise _timeout_error()

    daemon.transcriber.transcribe = _raise_timeout  # type: ignore[method-assign]
    daemon._audio_queue.put(
        daemon_module._QueuedAudio(
            audio=np.array([[0.25], [0.5]], dtype=np.float32),
            emitted_prefix="he",
        )
    )

    worker = threading.Thread(target=daemon._worker_loop, daemon=True)
    worker.start()
    daemon._audio_queue.join()
    daemon._stop_event.set()
    worker.join(timeout=1.0)

    assert daemon.injector.injected == []
    assert daemon.activity_indicator.hide_calls == 1
    assert daemon._transcription_in_progress is False
    assert len(daemon._recoverable_stt_failures) == 1
    assert "Recovered from STT timeout" in stderr.getvalue()


def test_stop_does_not_hang_when_live_input_lock_is_held_elsewhere(monkeypatch, caplog) -> None:
    monkeypatch.setattr(daemon_module, "_SHUTDOWN_LIVE_INPUT_LOCK_TIMEOUT_SECONDS", 0.05)
    daemon = _build_daemon(monkeypatch)
    holding = threading.Event()
    release = threading.Event()

    def hold_lock() -> None:
        with daemon._live_input_lock:
            holding.set()
            release.wait(5.0)

    holder = threading.Thread(target=hold_lock, daemon=True)
    holder.start()
    assert holding.wait(1.0)

    caplog.set_level(logging.WARNING, logger="ptarmigan_flow.daemon")
    started = time.monotonic()
    try:
        daemon.stop()
        elapsed = time.monotonic() - started

        assert elapsed < 1.0
        assert daemon._stop_event.is_set()
        assert daemon._live_input_lock.locked()
        assert "Live input lock still busy" in caplog.text
    finally:
        release.set()
        holder.join(1.0)
    assert not daemon._live_input_lock.locked()
