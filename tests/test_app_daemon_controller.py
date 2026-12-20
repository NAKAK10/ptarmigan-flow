from __future__ import annotations

import signal
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import ptarmigan_flow.app_daemon_controller as controller_module
from ptarmigan_flow.app_daemon_controller import (
    DaemonController,
    InProcessDaemonController,
    build_daemon_from_config,
    daemon_run_command,
)
from ptarmigan_flow.config import AppConfig
from ptarmigan_flow.presentation.cli import commands as cli_commands
from ptarmigan_flow.stt.haas_artifact import HAAS_MODEL_TOKEN
from ptarmigan_flow.stt.haas_worker import WORKER_IDLE_ENV


class _FakeDaemon:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.stopped = threading.Event()
        self.run_calls = 0
        self.stop_calls = 0
        self.transcriber = SimpleNamespace(
            preflight_model=lambda: "fake-backend",
            runtime_status=lambda: "fake runtime ready",
        )

    def run_forever(self) -> None:
        self.run_calls += 1
        self.started.set()
        self.stopped.wait(timeout=1.0)

    def stop(self) -> None:
        self.stop_calls += 1
        self.stopped.set()


class _FakeProcess:
    def __init__(self, *, returncode: int | None = None, wait_times_out: bool = False) -> None:
        self.returncode = returncode
        self.wait_times_out = wait_times_out
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_timeouts: list[float | None] = []

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1
        if not self.wait_times_out:
            self.returncode = 0

    def wait(self, timeout: float | None = None) -> int | None:
        self.wait_timeouts.append(timeout)
        if self.wait_times_out and self.kill_calls == 0:
            raise subprocess.TimeoutExpired(cmd="ptarmigan-flow", timeout=timeout)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = -9


class _FakeHotkey:
    def __init__(self) -> None:
        self.press_calls = 0
        self.release_calls = 0

    def notify_press(self) -> None:
        self.press_calls += 1

    def notify_release(self) -> None:
        self.release_calls += 1


def test_daemon_run_command_routes_cli_run_through_current_executable(
    monkeypatch, tmp_path
) -> None:
    executable = tmp_path / "PtarmiganFlow"
    monkeypatch.setattr(controller_module.sys, "executable", str(executable))

    assert daemon_run_command("~/ptarmigan/config.toml") == [
        str(executable),
        "-m",
        "ptarmigan_flow.cli",
        "run",
        "--config",
        str(Path("~/ptarmigan/config.toml").expanduser()),
    ]


def test_daemon_controller_starts_subprocess_with_built_command() -> None:
    process = _FakeProcess()
    commands: list[list[str]] = []

    def runner(command: list[str]) -> _FakeProcess:
        commands.append(command)
        return process

    controller = DaemonController(lambda: ["pflow", "run"], runner=runner)
    controller.start()

    assert controller.is_running is True
    assert controller.last_error is None
    assert commands == [["pflow", "run"]]


def test_daemon_controller_ignores_second_start_while_running() -> None:
    process = _FakeProcess()
    commands: list[list[str]] = []

    def runner(command: list[str]) -> _FakeProcess:
        commands.append(command)
        return process

    controller = DaemonController(lambda: ["pflow", "run"], runner=runner)
    controller.start()
    controller.start()

    assert commands == [["pflow", "run"]]


def test_daemon_controller_stop_terminates_subprocess_and_clears_reference() -> None:
    process = _FakeProcess()
    controller = DaemonController(lambda: ["pflow", "run"], runner=lambda _command: process)

    controller.start()
    controller.stop()

    assert process.terminate_calls == 1
    assert process.kill_calls == 0
    assert process.wait_timeouts == [5.0]
    assert controller.is_running is False


def test_daemon_controller_stop_kills_subprocess_after_timeout() -> None:
    process = _FakeProcess(wait_times_out=True)
    controller = DaemonController(
        lambda: ["pflow", "run"],
        runner=lambda _command: process,
        join_timeout=0.25,
    )

    controller.start()
    controller.stop()

    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert process.wait_timeouts == [0.25, 0.25]
    assert controller.is_running is False


def test_daemon_controller_records_runner_error_without_raising() -> None:
    expected = RuntimeError("runner failed")

    def runner(_command: list[str]) -> _FakeProcess:
        raise expected

    controller = DaemonController(lambda: ["pflow", "run"], runner=runner)

    controller.start()

    assert controller.last_error is expected
    assert controller.is_running is False


def test_daemon_controller_records_immediate_nonzero_exit() -> None:
    process = _FakeProcess(returncode=2)
    controller = DaemonController(lambda: ["pflow", "run"], runner=lambda _command: process)

    controller.start()

    assert isinstance(controller.last_error, RuntimeError)
    assert "return code 2" in str(controller.last_error)
    assert controller.is_running is False


def test_in_process_daemon_controller_forwards_hotkey_press_and_release(tmp_path) -> None:
    controller = InProcessDaemonController(tmp_path / "config.toml")
    hotkey = _FakeHotkey()
    with controller._lock:
        controller._daemon = SimpleNamespace(hotkey=hotkey)

    controller.notify_hotkey_press()
    controller.notify_hotkey_release()

    assert hotkey.press_calls == 1
    assert hotkey.release_calls == 1


def test_in_process_daemon_controller_builds_daemon_with_pynput_disabled(
    monkeypatch,
    tmp_path,
) -> None:
    config_path = tmp_path / "config.toml"
    config = AppConfig()
    daemon = _FakeDaemon()
    build_calls: list[dict[str, object]] = []

    monkeypatch.setattr(controller_module, "ensure_config_exists", lambda _path: None)
    monkeypatch.setattr(controller_module, "load_config", lambda _path: config)

    def fake_build_daemon(loaded_config: AppConfig, **kwargs) -> _FakeDaemon:
        build_calls.append({"config": loaded_config, **kwargs})
        return daemon

    monkeypatch.setattr(controller_module, "build_daemon", fake_build_daemon)

    controller = InProcessDaemonController(config_path)
    controller.start()
    try:
        assert daemon.started.wait(timeout=1.0)
    finally:
        controller.stop()

    assert len(build_calls) == 1
    assert build_calls[0]["config"] is config
    assert build_calls[0]["use_pynput_listener"] is False


def test_in_process_daemon_controller_hotkey_notifications_are_noops_without_hotkey(
    tmp_path,
) -> None:
    controller = InProcessDaemonController(tmp_path / "config.toml")

    controller.notify_hotkey_press()
    controller.notify_hotkey_release()

    with controller._lock:
        controller._daemon = SimpleNamespace()

    controller.notify_hotkey_press()
    controller.notify_hotkey_release()


def test_build_daemon_from_config_ensures_loads_and_builds_daemon(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "config.toml"
    config = AppConfig()
    daemon = _FakeDaemon()
    calls: list[tuple[str, Path] | tuple[str, AppConfig]] = []

    def fake_ensure(path: Path) -> None:
        calls.append(("ensure", path))

    def fake_load(path: Path) -> AppConfig:
        calls.append(("load", path))
        return config

    def fake_build(loaded_config: AppConfig, **kwargs) -> _FakeDaemon:
        assert kwargs["use_pynput_listener"] is True
        assert "post_processor" in kwargs
        assert "enable_streaming" in kwargs
        calls.append(("build", loaded_config))
        return daemon

    monkeypatch.setattr(controller_module, "ensure_config_exists", fake_ensure)
    monkeypatch.setattr(controller_module, "load_config", fake_load)
    monkeypatch.setattr(controller_module, "build_daemon", fake_build)

    result = build_daemon_from_config(config_path)

    assert result is daemon
    assert calls == [
        ("ensure", config_path),
        ("load", config_path),
        ("build", config),
    ]


def test_build_daemon_from_config_wires_llm_post_processor(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "config.toml"
    config = AppConfig()
    config.text.llm_correction.mode = "always"
    config.text.llm_correction.provider = "ollama"
    config.text.llm_correction.base_url = "http://localhost:11434"
    config.text.llm_correction.model = "test-model"
    daemon = _FakeDaemon()
    captured: dict[str, object] = {}

    class _FakeLLMProcessor:
        def __init__(self, settings) -> None:
            captured["settings"] = settings

        def preflight(self) -> None:
            return None

        def apply(self, text: str) -> str:
            return text

    def fake_build(loaded_config: AppConfig, **kwargs) -> _FakeDaemon:
        captured.update(kwargs)
        return daemon

    monkeypatch.setattr(controller_module, "ensure_config_exists", lambda _path: None)
    monkeypatch.setattr(controller_module, "load_config", lambda _path: config)
    monkeypatch.setattr(controller_module, "build_daemon", fake_build)
    monkeypatch.setattr(
        "ptarmigan_flow.application.use_cases.llm_runtime.LLMPostProcessor",
        _FakeLLMProcessor,
    )

    result = build_daemon_from_config(config_path)

    assert result is daemon
    # mode=always must produce a chained post-processor and disable streaming.
    assert captured["enable_streaming"] is False
    assert captured["post_processor"] is not None
    assert getattr(captured["settings"], "model", None) == "test-model"


def test_build_daemon_from_config_ask_mode_disables_llm(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "config.toml"
    config = AppConfig()
    config.text.llm_correction.mode = "ask"
    config.text.llm_correction.provider = "ollama"
    config.text.llm_correction.base_url = "http://localhost:11434"
    config.text.llm_correction.model = "test-model"
    daemon = _FakeDaemon()
    captured: dict[str, object] = {}

    def fake_build(loaded_config: AppConfig, **kwargs) -> _FakeDaemon:
        captured.update(kwargs)
        return daemon

    monkeypatch.setattr(controller_module, "ensure_config_exists", lambda _path: None)
    monkeypatch.setattr(controller_module, "load_config", lambda _path: config)
    monkeypatch.setattr(controller_module, "build_daemon", fake_build)

    result = build_daemon_from_config(config_path)

    assert result is daemon
    # The app has no terminal, so ask cannot prompt and resolves to disabled.
    assert captured["enable_streaming"] is True


def test_build_daemon_from_config_ask_mode_uses_app_override(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "config.toml"
    config = AppConfig()
    config.text.llm_correction.mode = "ask"
    config.text.llm_correction.provider = "ollama"
    config.text.llm_correction.base_url = "http://localhost:11434"
    config.text.llm_correction.model = "test-model"
    captured: dict[str, object] = {}

    class _FakeLLMProcessor:
        def __init__(self, settings) -> None:
            captured["settings"] = settings

        def preflight(self) -> None:
            return None

        def apply(self, text: str) -> str:
            return text

    def fake_build(_loaded_config: AppConfig, **kwargs) -> _FakeDaemon:
        captured.update(kwargs)
        return _FakeDaemon()

    monkeypatch.setattr(controller_module, "ensure_config_exists", lambda _path: None)
    monkeypatch.setattr(controller_module, "load_config", lambda _path: config)
    monkeypatch.setattr(controller_module, "build_daemon", fake_build)
    monkeypatch.setattr(
        "ptarmigan_flow.application.use_cases.llm_runtime.LLMPostProcessor",
        _FakeLLMProcessor,
    )

    build_daemon_from_config(config_path, llm_enabled_override=True)

    assert captured["enable_streaming"] is False
    assert getattr(captured["settings"], "model", None) == "test-model"
    # The override is a per-run decision; the configured mode stays "ask".
    assert config.text.llm_correction.mode == "ask"

    captured.clear()
    build_daemon_from_config(config_path, llm_enabled_override=False)

    assert captured["enable_streaming"] is True
    assert "settings" not in captured


def test_in_process_daemon_controller_forwards_llm_override(monkeypatch, tmp_path) -> None:
    daemon = _FakeDaemon()
    build_calls: list[dict[str, object]] = []

    def fake_build_daemon_from_config(config_path, **kwargs) -> _FakeDaemon:
        build_calls.append(kwargs)
        return daemon

    monkeypatch.setattr(
        controller_module, "build_daemon_from_config", fake_build_daemon_from_config
    )

    controller = InProcessDaemonController(tmp_path / "config.toml")
    controller.start(llm_enabled_override=True)
    try:
        assert daemon.started.wait(timeout=1.0)
    finally:
        controller.stop()

    assert build_calls == [
        {
            "use_pynput_listener": False,
            "llm_enabled_override": True,
            "on_audio_input_unavailable": None,
        }
    ]


def test_in_process_daemon_controller_forwards_audio_unavailable_callback(
    monkeypatch, tmp_path
) -> None:
    daemon = _FakeDaemon()
    build_calls: list[dict[str, object]] = []

    def fake_build_daemon_from_config(config_path, **kwargs) -> _FakeDaemon:
        build_calls.append(kwargs)
        return daemon

    monkeypatch.setattr(
        controller_module, "build_daemon_from_config", fake_build_daemon_from_config
    )

    def callback() -> None:
        return None

    controller = InProcessDaemonController(
        tmp_path / "config.toml", on_audio_input_unavailable=callback
    )
    controller.start()
    try:
        assert daemon.started.wait(timeout=1.0)
    finally:
        controller.stop()

    assert build_calls[0]["on_audio_input_unavailable"] is callback


def test_build_daemon_from_config_forwards_audio_unavailable_callback(
    monkeypatch, tmp_path
) -> None:
    captured: dict[str, object] = {}

    def fake_build(loaded_config: AppConfig, **kwargs) -> _FakeDaemon:
        del loaded_config
        captured.update(kwargs)
        return _FakeDaemon()

    def callback() -> None:
        return None

    monkeypatch.setattr(controller_module, "ensure_config_exists", lambda path: None)
    monkeypatch.setattr(controller_module, "load_config", lambda path: AppConfig())
    monkeypatch.setattr(controller_module, "build_daemon", fake_build)

    build_daemon_from_config(tmp_path / "config.toml", on_audio_input_unavailable=callback)

    assert captured["on_audio_input_unavailable"] is callback


@pytest.mark.parametrize(
    ("model", "idle_seconds", "handle_sigterm"),
    [
        ("moonshine:tiny", "30", False),
        (HAAS_MODEL_TOKEN, "0", False),
        (HAAS_MODEL_TOKEN, "30", True),
    ],
)
def test_cli_run_uses_shared_daemon_builder(
    model, idle_seconds, handle_sigterm, monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv(WORKER_IDLE_ENV, idle_seconds)
    config_path = tmp_path / "config.toml"
    config = AppConfig()
    config.stt.model = model
    if model.startswith("haas:"):
        config.language = "ja"
    downloads = []
    monkeypatch.setattr(cli_commands.availability, "backend_runtime_guidance", lambda _: None)
    monkeypatch.setattr(cli_commands.model_download, "is_model_downloaded", lambda _: False)
    monkeypatch.setattr(
        cli_commands.model_download,
        "download_model",
        lambda token, **kwargs: downloads.append(token),
    )
    rules = object()
    post_processor = object()
    daemon = _FakeDaemon()
    build_calls: list[dict[str, object]] = []

    def fake_build_daemon(loaded_config: AppConfig, **kwargs) -> _FakeDaemon:
        build_calls.append({"config": loaded_config, **kwargs})
        return daemon

    monkeypatch.setattr(cli_commands, "_remove_stale_pyc_modules", lambda _names: None)
    monkeypatch.setattr(cli_commands, "_resolve_config_path", lambda _value: config_path)
    monkeypatch.setattr(cli_commands, "load_config", lambda path: config)
    monkeypatch.setattr(cli_commands, "configure_logging", lambda _level: None)
    monkeypatch.setattr(
        cli_commands,
        "_load_corrections_with_diagnostics",
        lambda _config, *, config_path: (
            SimpleNamespace(
                warnings=[],
                loaded=False,
                rules=rules,
                path=config_path,
                disabled_regex_count=0,
            ),
            None,
        ),
    )
    for name in (
        "_is_moonshine_stt_model",
        "_is_vllm_stt_model",
        "_is_voxtral_stt_model",
        "_is_granite_stt_model",
        "_is_mlx_stt_model",
    ):
        monkeypatch.setattr(cli_commands, name, lambda _config: False)
    monkeypatch.setattr(
        cli_commands,
        "check_all_permissions",
        lambda: SimpleNamespace(all_granted=True),
    )
    monkeypatch.setattr(cli_commands, "_llm_enabled_for_this_run", lambda _config: False)
    monkeypatch.setattr(
        cli_commands,
        "_build_runtime_post_processor",
        lambda _config, *, base_processor, llm_enabled_override: post_processor,
    )
    monkeypatch.setattr(cli_commands, "_streaming_supported_by_output_mode", lambda _config: True)
    monkeypatch.setattr(cli_commands, "_log_stt_startup_download_if_needed", lambda _model: None)
    monkeypatch.setattr(cli_commands, "_stt_model_from_config", lambda _config: config.stt.model)
    monkeypatch.setattr(cli_commands, "build_daemon", fake_build_daemon)

    original_sigterm = signal.getsignal(signal.SIGTERM)

    def run_forever():
        daemon.run_calls += 1
        handler = signal.getsignal(signal.SIGTERM)
        if handle_sigterm:
            assert callable(handler) and handler is not original_sigterm
            handler(signal.SIGTERM, None)
        else:
            assert handler is original_sigterm

    monkeypatch.setattr(daemon, "run_forever", run_forever)
    args = SimpleNamespace(config=str(config_path))
    if handle_sigterm:
        with pytest.raises(SystemExit) as exc:
            cli_commands.cmd_run(args)
        assert exc.value.code == 128 + signal.SIGTERM
    else:
        assert cli_commands.cmd_run(args) == 0
    assert signal.getsignal(signal.SIGTERM) is original_sigterm
    assert build_calls == [
        {
            "config": config,
            "post_processor": post_processor,
            "enable_streaming": True,
        }
    ]
    assert daemon.run_calls == 1
    assert daemon.stop_calls == 1
    assert downloads == ([model] if model.startswith("haas:") else [])


def test_haas_gui_preflight_runs_in_background_before_recording(monkeypatch, tmp_path) -> None:
    from ptarmigan_flow.stt.haas_artifact import HAAS_MODEL_TOKEN

    daemon = _FakeDaemon()
    daemon.config = AppConfig(language="ja", stt={"model": HAAS_MODEL_TOKEN})
    events = []
    main_thread = threading.get_ident()

    def preflight():
        assert threading.get_ident() != main_thread
        assert daemon.run_calls == 0
        events.append("preflight")

    daemon.transcriber.preflight_model = preflight
    monkeypatch.setattr(controller_module, "build_daemon_from_config", lambda *a, **k: daemon)
    controller = InProcessDaemonController(tmp_path / "config.toml")
    controller.start()
    try:
        assert daemon.started.wait(timeout=1)
        assert events == ["preflight"]
    finally:
        controller.stop()


def test_haas_gui_preflight_failure_is_visible_and_cleans_daemon(monkeypatch, tmp_path) -> None:
    from ptarmigan_flow.stt.haas_artifact import HAAS_MODEL_TOKEN

    daemon = _FakeDaemon()
    daemon.config = AppConfig(language="ja", stt={"model": HAAS_MODEL_TOKEN})

    def preflight():
        raise RuntimeError("speech.cpp version too old; install >=0.20.0")

    daemon.transcriber.preflight_model = preflight
    monkeypatch.setattr(controller_module, "build_daemon_from_config", lambda *a, **k: daemon)
    controller = InProcessDaemonController(tmp_path / "config.toml")
    controller.start()
    assert daemon.stopped.wait(timeout=1)
    controller._thread.join(timeout=1)
    assert "version too old" in str(controller.last_error)
    assert not controller.is_running
    assert daemon.run_calls == 0
    controller.stop()


def test_haas_gui_stop_during_preflight_never_starts_recording(monkeypatch, tmp_path) -> None:
    from ptarmigan_flow.stt.haas_artifact import HAAS_MODEL_TOKEN

    daemon = _FakeDaemon()
    daemon.config = AppConfig(language="ja", stt={"model": HAAS_MODEL_TOKEN})
    probing = threading.Event()

    def preflight():
        probing.set()
        assert daemon.stopped.wait(timeout=1)
        raise RuntimeError("cancelled")

    daemon.transcriber.preflight_model = preflight
    monkeypatch.setattr(controller_module, "build_daemon_from_config", lambda *a, **k: daemon)
    controller = InProcessDaemonController(tmp_path / "config.toml")
    controller.start()
    assert probing.wait(timeout=1)
    controller.stop()
    assert daemon.run_calls == 0
    assert controller.last_error is None


def test_gui_start_preflights_and_warms_any_backend_before_recording(monkeypatch, tmp_path) -> None:
    daemon = _FakeDaemon()
    daemon.config = AppConfig()
    events: list[str] = []
    main_thread = threading.get_ident()

    def preflight():
        assert threading.get_ident() != main_thread
        assert daemon.run_calls == 0
        events.append("preflight")

    def warmup():
        assert threading.get_ident() != main_thread
        assert daemon.run_calls == 0
        events.append("warmup")

    def run_forever():
        events.append("run")
        daemon.run_calls += 1
        daemon.started.set()

    daemon.transcriber.preflight_model = preflight
    daemon.transcriber.warmup_for_low_latency = warmup
    daemon.run_forever = run_forever
    monkeypatch.setattr(controller_module, "build_daemon_from_config", lambda *a, **k: daemon)
    controller = InProcessDaemonController(tmp_path / "config.toml")
    controller.start()
    try:
        assert daemon.started.wait(timeout=1)
        assert events == ["preflight", "warmup", "run"]
        assert controller.last_error is None
    finally:
        controller.stop()


def test_gui_start_warmup_failure_still_starts_daemon(monkeypatch, tmp_path) -> None:
    daemon = _FakeDaemon()
    daemon.config = AppConfig()
    events: list[str] = []

    def preflight():
        events.append("preflight")

    def warmup():
        events.append("warmup")
        raise RuntimeError("warmup failed")

    daemon.transcriber.preflight_model = preflight
    daemon.transcriber.warmup_for_low_latency = warmup
    monkeypatch.setattr(controller_module, "build_daemon_from_config", lambda *a, **k: daemon)
    controller = InProcessDaemonController(tmp_path / "config.toml")
    controller.start()
    try:
        assert daemon.started.wait(timeout=1)
        assert events == ["preflight", "warmup"]
        assert controller.last_error is None
    finally:
        controller.stop()


def test_gui_stop_while_building_prevents_late_preflight_and_recording(monkeypatch, tmp_path):
    daemon = _FakeDaemon()
    building = threading.Event()
    controller = InProcessDaemonController(tmp_path / "config.toml")

    def build(*args, **kwargs):
        building.set()
        assert controller._stop_requested.wait(timeout=1)
        return daemon

    monkeypatch.setattr(controller_module, "build_daemon_from_config", build)
    controller.start()
    assert building.wait(timeout=1)
    controller.stop()
    assert daemon.stopped.is_set()
    assert daemon.run_calls == 0
    assert controller.last_error is None
