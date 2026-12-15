"""Daemon lifecycle helpers for the macOS app."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from ptarmigan_flow.application.use_cases.llm_runtime import (
    build_runtime_post_processor,
    llm_enabled_for_this_run,
)
from ptarmigan_flow.config import AppConfig, ensure_config_exists, load_config
from ptarmigan_flow.text_processing.interfaces import TextPostProcessor
from ptarmigan_flow.text_processing.service import CorrectionService

LOGGER = logging.getLogger(__name__)


class DaemonLike(Protocol):
    """Small protocol used by the app controller."""

    def run_forever(self) -> None:
        """Run the daemon until stopped."""

    def stop(self) -> None:
        """Request daemon shutdown."""


class ProcessLike(Protocol):
    """Small subprocess protocol used by the app controller."""

    returncode: int | None

    def poll(self) -> int | None:
        """Return the process exit code when it has exited."""

    def terminate(self) -> None:
        """Request graceful process termination."""

    def wait(self, timeout: float | None = None) -> int | None:
        """Wait for process exit."""

    def kill(self) -> None:
        """Force process termination."""


class DaemonController:
    """Start and stop the daemon as a signed child process."""

    def __init__(
        self,
        command_builder: Callable[[], list[str]],
        *,
        runner: Callable[[list[str]], ProcessLike] = subprocess.Popen,
        join_timeout: float | None = 5.0,
    ) -> None:
        self._command_builder = command_builder
        self._runner = runner
        self._join_timeout = join_timeout
        self._lock = threading.Lock()
        self._process: ProcessLike | None = None
        self._last_error: Exception | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            process = self._process
            if process is None:
                return False
            returncode = process.poll()
            self._record_exit_error_locked(returncode)
            return returncode is None

    @property
    def last_error(self) -> Exception | None:
        with self._lock:
            return self._last_error

    def start(self) -> None:
        """Start the daemon worker unless one is already active."""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return
            self._last_error = None

        try:
            command = self._command_builder()
            if self._runner is subprocess.Popen:
                process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
                if process.stderr is not None:
                    threading.Thread(
                        target=self._drain_stderr,
                        args=(process,),
                        daemon=True,
                    ).start()
            else:
                process = self._runner(command)
        except Exception as exc:
            LOGGER.exception("Failed to start app daemon subprocess")
            with self._lock:
                self._process = None
                self._last_error = exc
            return

        with self._lock:
            self._process = process
            self._record_exit_error_locked(process.poll())

    def stop(self) -> None:
        """Stop the daemon subprocess and wait briefly for it to exit."""
        with self._lock:
            process = self._process
        if process is None:
            return

        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=self._join_timeout)
                except subprocess.TimeoutExpired:
                    pass
            if process.poll() is None:
                process.kill()
                try:
                    process.wait(timeout=self._join_timeout)
                except subprocess.TimeoutExpired as exc:
                    LOGGER.exception("Timed out waiting for app daemon subprocess to exit")
                    with self._lock:
                        self._last_error = exc
        except Exception as exc:
            LOGGER.exception("Failed to stop app daemon subprocess")
            with self._lock:
                self._last_error = exc
        finally:
            with self._lock:
                if self._process is process:
                    self._process = None

    def _record_exit_error_locked(self, returncode: int | None) -> None:
        if returncode is not None and returncode != 0:
            self._last_error = RuntimeError(
                f"App daemon subprocess exited with return code {returncode}"
            )

    @staticmethod
    def _drain_stderr(process: ProcessLike) -> None:
        try:
            for line in process.stderr:
                line = line.rstrip()
                if line:
                    LOGGER.warning("daemon stderr: %s", line)
        except Exception:
            pass


class InProcessDaemonController:
    """Start and stop the daemon as an in-process background thread."""

    def __init__(
        self,
        config_path: Path | str,
        *,
        on_audio_input_unavailable: Callable[[], None] | None = None,
    ) -> None:
        self._config_path = Path(config_path)
        self._on_audio_input_unavailable = on_audio_input_unavailable
        self._daemon: DaemonLike | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_error: Exception | None = None
        self._stop_requested = threading.Event()

    @property
    def is_running(self) -> bool:
        with self._lock:
            t = self._thread
        return t is not None and t.is_alive()

    @property
    def last_error(self) -> Exception | None:
        with self._lock:
            return self._last_error

    def start(self, *, llm_enabled_override: bool | None = None) -> None:
        """Start the daemon on a background thread unless one is already active.

        ``llm_enabled_override`` carries the app's answer for ``mode = "ask"``;
        ``None`` leaves the decision to the config mode.
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._last_error = None
            stop_requested = threading.Event()
            self._stop_requested = stop_requested

        def _run() -> None:
            try:
                daemon = build_daemon_from_config(
                    self._config_path,
                    use_pynput_listener=False,
                    llm_enabled_override=llm_enabled_override,
                    on_audio_input_unavailable=self._on_audio_input_unavailable,
                )
            except Exception as exc:
                if not stop_requested.is_set():
                    LOGGER.exception("Failed to build in-process daemon")
                    with self._lock:
                        self._last_error = exc
                return
            with self._lock:
                cancelled = stop_requested.is_set()
                if not cancelled:
                    self._daemon = daemon
            try:
                if cancelled:
                    daemon.stop()
                    return
                preflight = getattr(daemon.transcriber, "preflight_model", None)
                if callable(preflight):
                    # Preload the configured model once on the daemon thread so
                    # the first hotkey hold does not pay model-load latency.
                    preflight()
                    warmup = getattr(daemon.transcriber, "warmup_for_low_latency", None)
                    if callable(warmup) and not stop_requested.is_set():
                        try:
                            warmup()
                        except Exception:
                            LOGGER.warning("Startup model warmup failed", exc_info=True)
                if not stop_requested.is_set():
                    daemon.run_forever()
            except Exception as exc:
                if not stop_requested.is_set():
                    LOGGER.exception("In-process daemon exited with error")
                    with self._lock:
                        self._last_error = exc
                daemon.stop()

        t = threading.Thread(target=_run, daemon=True, name="ptarmigan-daemon")
        with self._lock:
            self._thread = t
        t.start()

    def stop(self) -> None:
        """Stop the in-process daemon and wait briefly for its thread to exit."""
        with self._lock:
            self._stop_requested.set()
            daemon = self._daemon
            thread = self._thread
        if daemon is not None:
            try:
                daemon.stop()
            except Exception:
                LOGGER.exception("Failed to stop in-process daemon")
        if thread is not None:
            thread.join(timeout=5.0)
        with self._lock:
            self._daemon = None
            self._thread = None

    def notify_hotkey_press(self) -> None:
        with self._lock:
            daemon = self._daemon
        hotkey = getattr(daemon, "hotkey", None)
        notify_press = getattr(hotkey, "notify_press", None)
        if callable(notify_press):
            notify_press()

    def notify_hotkey_release(self) -> None:
        with self._lock:
            daemon = self._daemon
        hotkey = getattr(daemon, "hotkey", None)
        notify_release = getattr(hotkey, "notify_release", None)
        if callable(notify_release):
            notify_release()


def daemon_run_command(config_path: Path | str) -> list[str]:
    """Build the child-process command that runs the daemon through the CLI."""
    return [
        sys.executable,
        "-m",
        "ptarmigan_flow.cli",
        "run",
        "--config",
        str(Path(config_path).expanduser()),
    ]


def build_daemon(
    config: AppConfig,
    *,
    post_processor: TextPostProcessor | None = None,
    enable_streaming: bool = True,
    use_pynput_listener: bool = True,
    on_audio_input_unavailable: Callable[[], None] | None = None,
) -> DaemonLike:
    """Build the runtime daemon shared by CLI and macOS app entry points."""
    from ptarmigan_flow.daemon import PtarmiganFlowDaemon

    return PtarmiganFlowDaemon(
        config,
        post_processor=post_processor,
        enable_streaming=enable_streaming,
        use_pynput_listener=use_pynput_listener,
        on_audio_input_unavailable=on_audio_input_unavailable,
    )


def build_daemon_from_config(
    config_path: Path | str,
    *,
    use_pynput_listener: bool = True,
    llm_enabled_override: bool | None = None,
    on_audio_input_unavailable: Callable[[], None] | None = None,
) -> DaemonLike:
    """Ensure, load, and build a daemon from a config path.

    Mirrors the CLI ``run`` wiring: correction rules and optional LLM
    post-processing are applied here too, so the in-process app daemon
    behaves the same as ``pflow run``. The app has no terminal, so
    ``mode = "ask"`` cannot prompt here; the app asks with a modal and passes
    the answer as ``llm_enabled_override``. Without an override, ask resolves
    to disabled.
    """
    resolved_path = Path(config_path).expanduser()
    ensure_config_exists(resolved_path)
    config = load_config(resolved_path)

    correction_result = CorrectionService.create_default().load_for_config(
        config=config,
        config_path=resolved_path,
    )
    llm_enabled = llm_enabled_override
    if llm_enabled is None:
        llm_enabled = llm_enabled_for_this_run(
            config,
            is_interactive_session=lambda: False,
            prompt_llm_for_this_run=lambda: False,
        )
    post_processor = build_runtime_post_processor(
        config,
        base_processor=correction_result.rules,
        llm_enabled_override=llm_enabled,
        is_interactive_session=lambda: False,
        prompt_llm_for_this_run=lambda: False,
    )
    output_cfg = getattr(config, "output", None)
    output_mode = str(getattr(output_cfg, "mode", "direct_typing")).strip().lower()
    enable_streaming = (not llm_enabled) and output_mode == "direct_typing"
    if llm_enabled:
        LOGGER.info("LLM correction is enabled; STT streaming output is disabled for this run")
    return build_daemon(
        config,
        post_processor=post_processor,
        enable_streaming=enable_streaming,
        use_pynput_listener=use_pynput_listener,
        on_audio_input_unavailable=on_audio_input_unavailable,
    )
