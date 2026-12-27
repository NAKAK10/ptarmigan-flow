"""PyObjC WKWebView app used by notarized macOS release builds."""

from __future__ import annotations

import copy
import dataclasses
import importlib.resources
import json
import logging
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ptarmigan_flow import (
    app_relaunch,
    app_updater,
    login_item,
    onboarding_strings,
    setup_status,
    termination_watchdog,
)
from ptarmigan_flow import onboarding_flow as onboarding_flow_module
from ptarmigan_flow.app_daemon_controller import (
    InProcessDaemonController,
)
from ptarmigan_flow.app_icon import (
    APP_ICON_FILE,
    APP_ICON_RESOURCE_PACKAGE,
    STATUS_BAR_ICON_FILE,
)
from ptarmigan_flow.application.use_cases.llm_runtime import LLMAskSessionMemory
from ptarmigan_flow.config import (
    CLI_LLM_PROVIDERS,
    default_config_path,
    ensure_config_exists,
)
from ptarmigan_flow.hotkey_monitor import macos_keycode_for_hotkey
from ptarmigan_flow.onboarding_flow import OnboardingFlow
from ptarmigan_flow.permissions import (
    PermissionReport,
    check_accessibility_permission,
    check_all_permissions,
    check_all_permissions_subprocess,
    check_input_monitoring_permission,
    request_accessibility_permission,
    request_input_monitoring_permission,
    request_microphone_permission,
)
from ptarmigan_flow.process_memory import sample_process_memory
from ptarmigan_flow.stt import availability, haas_runtime, model_download
from ptarmigan_flow.stt.factory import parse_stt_model
from ptarmigan_flow.stt.kanaria_artifact import KANARIA_MODEL_TOKEN
from ptarmigan_flow.stt.model_catalog import TINYASR_JA_MODEL_TOKEN
from ptarmigan_flow.stt.model_families import COHERE_NANO_MODEL_TOKEN
from ptarmigan_flow.transcription_corrections import resolve_dictionary_path
from ptarmigan_flow.web_bridge import BridgeDependencies, WebBridgeDispatcher

LOGGER = logging.getLogger(__name__)

APP_NAME = "PtarmiganFlow"
# Delay before the one-shot update check after launch, so startup work settles first.
_STARTUP_UPDATE_CHECK_DELAY_SECONDS = 5.0
_MEMORY_SAMPLE_INTERVAL_SECONDS = 5.0
_NS_ALERT_FIRST_BUTTON_RETURN = 1000
_UPDATE_LOG_PATH = Path.home() / "Library" / "Logs" / "ptarmigan-flow" / "update.log"
_HOTKEY_KEYCODE_TO_MODIFIER_FLAG = {
    54: 1 << 20,
    55: 1 << 20,
    60: 1 << 17,
    56: 1 << 17,
    61: 1 << 19,
    58: 1 << 19,
    62: 1 << 18,
    59: 1 << 18,
}


def _speech_cpp_runtime_status(cancel_event: threading.Event) -> dict[str, Any]:
    """Background-only bounded runtime probe, separate from the GGUF cache."""
    from ptarmigan_flow.stt.speech_cpp_installer import (
        managed_speech_cpp_path,
        speech_cpp_install_supported,
    )

    supported = speech_cpp_install_supported()
    override = os.environ.get(haas_runtime.SPEECH_CPP_PATH_ENV) is not None
    result: dict[str, Any] = {
        "status": "missing" if supported else "unsupported",
        "install_supported": supported,
        "install_allowed": supported and not override,
        "source": "override" if override else None,
        "target_version": "0.20.0",
    }
    try:
        path = haas_runtime.find_speech_executable()
    except (OSError, RuntimeError) as exc:
        return dict(result, status="override_invalid" if override else "failed", message=str(exc))
    if path is None:
        return result
    result.update(
        path=str(path),
        source="override"
        if override
        else ("managed" if path == managed_speech_cpp_path() else "external"),
    )
    runtime = haas_runtime.SpeechCppRuntime(executable=path)
    try:
        if cancel_event.is_set():
            return result
        version = haas_runtime.parse_speech_version(
            runtime.run(
                ["--version"],
                timeout_seconds=5.0,
                generation=runtime.generation,
                cancel_event=cancel_event,
            )
        )
        return dict(
            result, status="available", version=".".join(map(str, version)), install_allowed=False
        )
    except (OSError, RuntimeError) as exc:
        status = "old" if "too old" in str(exc) else "failed"
        if override:
            status = "override_invalid"
        return dict(result, status=status, message=str(exc))
    finally:
        runtime.close()


def _install_managed_speech_cpp(progress_callback, cancel_event) -> Path:
    # Lazy import allows the UI/bridge to load independently of installer work.
    from ptarmigan_flow.stt.speech_cpp_installer import install_speech_cpp

    return install_speech_cpp(progress_callback=progress_callback, cancel_event=cancel_event)


def _set_application_icon(app: object, ns_image_cls: object, ns_data_cls: object) -> None:
    try:
        icon_resource = importlib.resources.files(APP_ICON_RESOURCE_PACKAGE).joinpath(APP_ICON_FILE)
        icon_bytes = icon_resource.read_bytes()
    except OSError:
        return

    icon_data = ns_data_cls.dataWithBytes_length_(icon_bytes, len(icon_bytes))
    icon_image = ns_image_cls.alloc().initWithData_(icon_data)
    if icon_image is not None:
        app.setApplicationIconImage_(icon_image)


_STATUS_BAR_ICON_POINTS = 18.0


def _load_status_bar_icon(ns_image_cls: object, ns_data_cls: object) -> object | None:
    try:
        icon_resource = importlib.resources.files(APP_ICON_RESOURCE_PACKAGE).joinpath(
            STATUS_BAR_ICON_FILE
        )
        icon_bytes = icon_resource.read_bytes()
    except OSError:
        return None

    icon_data = ns_data_cls.dataWithBytes_length_(icon_bytes, len(icon_bytes))
    icon_image = ns_image_cls.alloc().initWithData_(icon_data)
    if icon_image is not None:
        icon_image.setSize_((_STATUS_BAR_ICON_POINTS, _STATUS_BAR_ICON_POINTS))
        # Template images are tinted by macOS to match light/dark menu bars.
        icon_image.setTemplate_(True)
    return icon_image


_EDIT_MENU_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("Undo", "undo:", "z"),
    ("Redo", "redo:", "Z"),
    ("Cut", "cut:", "x"),
    ("Copy", "copy:", "c"),
    ("Paste", "paste:", "v"),
    ("Select All", "selectAll:", "a"),
)


def _install_edit_menu(app: object, ns_menu_cls: object, ns_menu_item_cls: object) -> None:
    """Install a main menu with a standard Edit menu.

    The app is an accessory (menu-bar) app with no visible menu bar, but
    Cmd+C/V/X/A key equivalents are still resolved through the main menu.
    Without this, paste does nothing inside WKWebView text fields.
    """
    main_menu = ns_menu_cls.alloc().init()
    edit_root = ns_menu_item_cls.alloc().initWithTitle_action_keyEquivalent_("Edit", None, "")
    edit_menu = ns_menu_cls.alloc().initWithTitle_("Edit")
    for title, action, key in _EDIT_MENU_ITEMS:
        edit_menu.addItem_(
            ns_menu_item_cls.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
        )
    edit_root.setSubmenu_(edit_menu)
    main_menu.addItem_(edit_root)
    app.setMainMenu_(main_menu)


def open_config() -> Path:
    """Ensure the user config exists and open it with the default macOS editor."""
    config_path = default_config_path()
    ensure_config_exists(config_path)
    if sys.platform == "darwin":
        subprocess.run(["open", str(config_path)], check=False)
    return config_path


def _dispatch_cli_args(argv: list[str]) -> int | None:
    """Route `<bundle exe> -m <module>` argv into the matching in-process entry point.

    The frozen executable stands in for the Python interpreter wherever the
    daemon builds child commands as ``[sys.executable, "-m", <module>, ...]``
    (launchd fallback and the activity-overlay subprocess).
    """
    if len(argv) < 2 or argv[0] != "-m":
        return None

    module_name = argv[1]
    if module_name == "ptarmigan_flow.cli":
        from ptarmigan_flow.cli import main as cli_main

        original_argv = sys.argv[:]
        try:
            sys.argv = [original_argv[0], *argv[2:]]
            return int(cli_main())
        finally:
            sys.argv = original_argv

    if module_name == "ptarmigan_flow.activity_overlay":
        from ptarmigan_flow.activity_overlay import main as overlay_main

        return int(overlay_main(argv[2:]))

    return None


def _combine_permission_reports(
    report: PermissionReport | None,
    *,
    accessibility_in_process: bool,
    input_monitoring_in_process: bool,
) -> PermissionReport | None:
    if report is None:
        return None
    return PermissionReport(
        microphone=report.microphone,
        accessibility=report.accessibility or accessibility_in_process,
        input_monitoring=report.input_monitoring or input_monitoring_in_process,
    )


def _run_appkit_app() -> int:
    from ptarmigan_flow.logging_setup import configure_app_file_logging

    log_path = configure_app_file_logging("DEBUG")
    logging.getLogger(__name__).info("PtarmiganFlow GUI app starting; logging to %s", log_path)

    import objc
    from AppKit import (
        NSAlert,
        NSApplication,
        NSApplicationActivationPolicyAccessory,
        NSControlStateValueOff,
        NSControlStateValueOn,
        NSEvent,
        NSEventMaskFlagsChanged,
        NSImage,
        NSImageLeft,
        NSMenu,
        NSMenuItem,
        NSStatusBar,
        NSVariableStatusItemLength,
        NSWorkspace,
    )
    from Foundation import NSURL, NSData, NSObject, NSTimer

    from ptarmigan_flow.web_ui import WebUIController

    class OnboardingController(NSObject):
        """Menu-bar controller whose presentation layer is WKWebView."""

        # Keep permission names discoverable for packaging smoke tests:
        # Microphone, Accessibility, Input Monitoring.
        _permission_step_config = {
            "microphone": {
                "settings_url": (
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
                ),
            },
            "accessibility": {
                "settings_url": (
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
                ),
            },
            "input_monitoring": {
                "settings_url": (
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
                ),
            },
        }

        def init(self):  # noqa: N802 - PyObjC follows Objective-C naming.
            self = objc.super(OnboardingController, self).init()
            if self is None:
                return None
            self.onboarding_flow = OnboardingFlow()
            self.daemon_controller = InProcessDaemonController(
                default_config_path(),
                on_audio_input_unavailable=self._schedule_audio_wedged_restart,
            )
            self._hotkey_global_monitor = None
            self._hotkey_local_monitor = None
            self._hotkey_capture_active = False
            self._hotkey_capture_started_at: float | None = None
            self.daemon_status_timer = None
            self._memory_bytes: int | None = None
            self._memory_sampled = False
            self._memory_sample_in_progress = False
            self._memory_last_sample_at: float | None = None
            self._memory_terminated = False
            self.permission_timer = None
            self._permission_check_in_progress = False
            self._setup_permission_report: PermissionReport | None = None
            self._pending_permission_start: tuple[str, str | None] | None = None
            self._model_download_process: subprocess.Popen[str] | None = None
            self._model_download_success_message_key = "voice_input_started_message"
            self._model_download_thread: threading.Thread | None = None
            self._speech_cpp_status: dict[str, Any] = {
                "status": "checking",
                "install_allowed": False,
                "operation_id": 0,
            }
            self._speech_cpp_operation_id = 0
            self._speech_cpp_busy = False
            self._speech_cpp_checked_at = 0.0
            self._speech_cpp_cancel_event = threading.Event()
            self._speech_cpp_terminated = False
            self._speech_cpp_start_when_ready = False
            self._speech_cpp_thread: threading.Thread | None = None
            # Preserve automatic startup until the user explicitly chooses Stop.
            # Internal daemon cleanup/restarts must leave this intent unchanged.
            self._dictation_requested = True
            self._dictation_request_generation = 0
            self._daemon_error_message: str | None = None
            self._update_check_in_progress = False
            self._update_prepare_in_progress = False
            self._update_prepare_manual = False
            # Newer release found by the last successful check; drives the update menu item.
            self._update_result: app_updater.UpdateCheckResult | None = None
            # Download percent text while an update is being prepared in the background.
            self._update_progress: str | None = None
            # Bundle the prepared update replaces; set when preparation starts.
            self._update_bundle: Path | None = None
            # Downloaded and verified update, applied on "restart to update" or on quit (#41).
            self._update_prepared: app_updater.PreparedUpdate | None = None
            self._update_helper_launched = False
            self._restart_scheduled = False
            self._update_terminated = False
            self._update_startup_timer = None
            self._update_recheck_timer = None
            # Answer to LLM correction mode=ask, kept for this app session (#38).
            self._llm_ask_memory = LLMAskSessionMemory()
            self._llm_prompt_in_progress = False
            self.web_ui = None
            self.bridge = WebBridgeDispatcher(
                deps=BridgeDependencies(
                    config_path=default_config_path,
                    check_permissions=self._permission_snapshot,
                    refresh_permissions=self._start_permission_check,
                    available_model_entries=availability.available_model_entries,
                    is_model_downloaded=model_download.is_model_downloaded,
                    resolve_dictionary_path=self._dictionary_path,
                    request_permission=self._request_permission,
                    open_system_settings=self._open_system_settings,
                    open_config_file=open_config,
                    start_dictation=self._request_dictation_start,
                    stop_dictation=self._request_dictation_stop,
                    start_model_download=lambda token: self._start_model_download(
                        token, "voice_input_started_message"
                    ),
                    speech_cpp_status=self._cached_speech_cpp_status,
                    start_speech_cpp_install=self._start_speech_cpp_install,
                    daemon_is_running=lambda: self.daemon_controller.is_running,
                    login_is_enabled=login_item.is_enabled,
                    login_register=login_item.register,
                    login_unregister=login_item.unregister,
                    restart_app=self._restart_app,
                    mark_language_selected=onboarding_flow_module.mark_language_selected,
                    mark_hotkey_confirmed=onboarding_flow_module.mark_hotkey_confirmed,
                    set_hotkey_capture_active=self._set_hotkey_capture_active,
                    llm_mode_saved=self._llm_ask_memory.observe_mode,
                )
            )
            return self

        def applicationDidFinishLaunching_(self, _notification):  # noqa: N802
            self._build_status_item()
            self._start_daemon_status_timer()
            self._start_memory_sample()
            self.onboarding_flow.start(
                language_already_selected=onboarding_flow_module.language_was_selected(),
                hotkey_already_confirmed=onboarding_flow_module.hotkey_was_confirmed(),
            )
            self.bridge.set_onboarding_flow(self.onboarding_flow)
            self.web_ui = WebUIController.alloc().initWithBridge_title_(self.bridge, APP_NAME)
            if self.onboarding_flow.current_step in self._permission_step_config:
                self._start_permission_check()
            else:
                self._show_onboarding_window_if_needed()
            self._schedule_startup_update_check()

        def applicationWillTerminate_(self, _notification):  # noqa: N802
            watchdog = termination_watchdog.arm_termination_watchdog()
            self._memory_terminated = True
            self._update_terminated = True
            self._cancel_startup_update_check()
            self._cancel_update_recheck()
            self._stop_daemon_status_timer()
            self._stop_permission_timer()
            self._terminate_model_download_process()
            self._cancel_speech_cpp_work()
            self._remove_hotkey_event_monitor()
            self.daemon_controller.stop()
            self._install_prepared_update_on_quit()
            watchdog.disarm()

        def applicationDidBecomeActive_(self, _notification):  # noqa: N802
            self._start_permission_check()
            self._cached_speech_cpp_status()

        def applicationShouldHandleReopen_hasVisibleWindows_(  # noqa: N802
            self,
            _application,
            _has_visible_windows,
        ):
            if self.onboarding_flow.is_complete:
                self._set_route("settings")
            else:
                self._set_route("onboarding")
            return True

        @objc.python_method
        def _strings(self) -> dict[str, str]:
            try:
                language = self.bridge.current_language()
            except Exception:
                language = "en"
            return onboarding_strings.strings_for(str(language))

        @objc.python_method
        def _menu_item(self, title: str, action: str | None):
            item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, "")
            item.setTarget_(self)
            return item

        @objc.python_method
        def _build_status_item(self) -> None:
            strings = self._strings()
            self.status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(
                NSVariableStatusItemLength
            )
            self.status_bar_icon = _load_status_bar_icon(NSImage, NSData)
            status_button = self.status_item.button()
            if status_button is not None:
                if self.status_bar_icon is not None:
                    status_button.setImage_(self.status_bar_icon)
                    status_button.setImagePosition_(NSImageLeft)
                status_button.setTitle_(self._status_button_title(setup_status.STATUS_BUTTON_TITLE))

            self.status_menu = NSMenu.alloc().init()
            self.dictation_status_menu_item = self._menu_item(
                strings["dictation_stopped_menu"],
                None,
            )
            self.dictation_status_menu_item.setEnabled_(False)
            self.status_menu.addItem_(self.dictation_status_menu_item)
            self.memory_menu_item = self._menu_item(strings["memory_measuring_menu"], None)
            self.memory_menu_item.setEnabled_(False)
            self.memory_menu_item.setToolTip_(strings["memory_tooltip"])
            self.status_menu.addItem_(self.memory_menu_item)
            self.open_setup_menu_item = self._menu_item(strings["open_setup_menu"], "showSetup:")
            self.open_setup_menu_item.setHidden_(True)
            self.status_menu.addItem_(self.open_setup_menu_item)
            self.status_menu.addItem_(NSMenuItem.separatorItem())
            self.settings_menu_item = self._menu_item(strings["settings_menu"], "showSettings:")
            self.status_menu.addItem_(self.settings_menu_item)
            self.dictionary_menu_item = self._menu_item(
                strings["edit_dictionary_menu"],
                "showDictionaryEditor:",
            )
            self.status_menu.addItem_(self.dictionary_menu_item)
            self.login_menu_item = self._menu_item(
                strings["login_at_startup_menu"],
                "toggleLoginAtStartup:",
            )
            self.status_menu.addItem_(self.login_menu_item)
            self.status_menu.addItem_(NSMenuItem.separatorItem())
            self.update_available_menu_item = self._menu_item(
                strings["update_available_menu"].format(version=""),
                "installUpdate:",
            )
            self.update_available_menu_item.setHidden_(True)
            self.status_menu.addItem_(self.update_available_menu_item)
            self.check_updates_menu_item = self._menu_item(
                strings["check_updates_menu"],
                "checkForUpdates:",
            )
            self.status_menu.addItem_(self.check_updates_menu_item)
            self.restart_menu_item = self._menu_item(strings["restart_menu"], "restartApp:")
            self.status_menu.addItem_(self.restart_menu_item)
            self.quit_menu_item = self._menu_item(strings["quit_menu"], "quit:")
            self.status_menu.addItem_(self.quit_menu_item)
            self.status_menu.setDelegate_(self)
            self.status_item.setMenu_(self.status_menu)
            self._update_status_menu()
            self._update_login_menu_state()

        @objc.python_method
        def _status_button_title(self, title: str) -> str:
            if self.status_bar_icon is not None:
                return title
            fallback = setup_status.STATUS_BUTTON_FALLBACK_TITLE
            return f"{fallback} {title}" if title else fallback

        @objc.python_method
        def _update_status_menu(self) -> None:
            if not hasattr(self, "status_menu"):
                return
            strings = self._strings()
            menu_state = setup_status.status_menu_state(
                self._missing_setup_items(),
                daemon_running=self.daemon_controller.is_running,
                strings=strings,
            )
            self.dictation_status_menu_item.setTitle_(menu_state.status_title)
            self._update_memory_menu()
            self.open_setup_menu_item.setTitle_(strings["open_setup_menu"])
            self.open_setup_menu_item.setHidden_(not menu_state.show_open_setup)
            status_button = self.status_item.button()
            if status_button is not None:
                status_button.setTitle_(self._status_button_title(menu_state.button_title))
            self.settings_menu_item.setTitle_(strings["settings_menu"])
            self.dictionary_menu_item.setTitle_(strings["edit_dictionary_menu"])
            self.login_menu_item.setTitle_(strings["login_at_startup_menu"])
            self._update_updater_menu_items(strings)
            self.restart_menu_item.setTitle_(strings["restart_menu"])
            self.quit_menu_item.setTitle_(strings["quit_menu"])

        @objc.python_method
        def _update_memory_menu(self) -> None:
            if self._memory_terminated or not hasattr(self, "memory_menu_item"):
                return
            strings = self._strings()
            if not self._memory_sampled:
                title = strings["memory_measuring_menu"]
            elif self._memory_bytes is None:
                title = strings["memory_unavailable_menu"]
            else:
                mib = self._memory_bytes / (1024**2)
                value, unit = (mib / 1024, "GiB") if mib >= 1024 else (mib, "MiB")
                title = strings["memory_value_menu"].format(value=f"{value:.1f}", unit=unit)
            self.memory_menu_item.setTitle_(title)
            self.memory_menu_item.setToolTip_(strings["memory_tooltip"])

        @objc.python_method
        def _start_memory_sample(self) -> None:
            if self._memory_terminated or self._memory_sample_in_progress:
                return
            now = time.monotonic()
            last = self._memory_last_sample_at
            if last is not None and now - last < _MEMORY_SAMPLE_INTERVAL_SECONDS:
                return
            self._memory_last_sample_at = now
            self._memory_sample_in_progress = True
            try:
                threading.Thread(
                    target=self._sample_memory_in_background, args=(), daemon=True
                ).start()
            except RuntimeError:
                self.applyMemorySample_({"bytes": None})

        @objc.python_method
        def _sample_memory_in_background(self) -> None:
            if self._memory_terminated:
                return
            try:
                memory_bytes = sample_process_memory()
            except Exception:
                memory_bytes = None
            if self._memory_terminated:
                return
            try:
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "applyMemorySample:", {"bytes": memory_bytes}, False
                )
            except Exception:
                self._memory_sample_in_progress = False

        def applyMemorySample_(self, payload):  # noqa: N802
            if self._memory_terminated:
                return
            self._memory_sample_in_progress = False
            self._memory_sampled = True
            self._memory_bytes = payload["bytes"]
            self._update_memory_menu()

        @objc.python_method
        def _update_updater_menu_items(self, strings: dict[str, str]) -> None:
            update_item = self.update_available_menu_item
            title, action = self._update_menu_title_and_action(strings)
            if title is None:
                update_item.setHidden_(True)
            else:
                update_item.setTitle_(title)
                # Without an action the auto-enabling menu greys the item out.
                update_item.setAction_(action)
                update_item.setHidden_(False)
            self.check_updates_menu_item.setTitle_(
                strings["update_checking_menu"]
                if self._update_check_in_progress
                else strings["check_updates_menu"]
            )

        @objc.python_method
        def _update_menu_title_and_action(
            self,
            strings: dict[str, str],
        ) -> tuple[str | None, str | None]:
            if self._has_pending_prepared_update():
                version = self._update_prepared.version
                return strings["update_restart_menu"].format(version=version), "installUpdate:"
            result = self._update_result
            if result is None or result.release is None or result.is_dev_build:
                return None, None
            version = result.release.version
            if app_updater.classify_check_result(result) == app_updater.CHECK_OUTCOME_BLOCKED:
                return strings["update_available_menu"].format(version=version), "installUpdate:"
            title = strings["update_preparing_menu"].format(
                version=version,
                percent=self._update_progress or "",
            )
            return title.rstrip(), None

        @objc.python_method
        def _update_login_menu_state(self) -> None:
            # SMAppService.status() makes backgroundtaskmanagementd re-verify the
            # app signature, so only query it on demand, never from timers (#29).
            if not hasattr(self, "status_menu"):
                return
            login_state = (
                NSControlStateValueOn if login_item.is_enabled() else NSControlStateValueOff
            )
            self.login_menu_item.setState_(login_state)

        @objc.python_method
        def _missing_setup_items(self) -> list[str]:
            return setup_status.missing_setup_items(
                self.onboarding_flow.current_step,
                self._setup_permission_report,
            )

        @objc.python_method
        def _show_onboarding_window_if_needed(self) -> None:
            if not self.onboarding_flow.is_complete and self.web_ui is not None:
                self.web_ui.show(route="onboarding")
                NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

        @objc.python_method
        def _set_route(self, route: str) -> None:
            if self.web_ui is None:
                return
            if route == "settings":
                self.web_ui.show(route="settings")
            elif route == "dictionary":
                self.web_ui.show(route="dictionary")
            else:
                self.web_ui.show(route="onboarding")
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            self._start_permission_check()

        @objc.python_method
        def _state_payload(self, *, refresh_login: bool = False) -> dict[str, Any]:
            payload = self.bridge.get_state(use_cached_login=not refresh_login)
            if self._daemon_error_message:
                payload["daemon_error_message"] = self._daemon_error_message
            return payload

        @objc.python_method
        def _push_event(self, event: str, payload: dict[str, Any]) -> None:
            if self.web_ui is not None:
                self.web_ui.push_event(event, payload)

        @objc.python_method
        def _push_daemon_state(self) -> None:
            self._reconcile_daemon_status()
            self._update_status_menu()
            self._push_event("daemonState", self._state_payload())

        @objc.python_method
        def _missing_permissions_message(self, report: PermissionReport) -> str:
            strings = self._strings()
            missing_labels: list[str] = []
            if not report.microphone:
                missing_labels.append(strings["microphone_title"])
            if not report.accessibility:
                missing_labels.append(strings["accessibility_title"])
            if not report.input_monitoring:
                missing_labels.append(strings["input_monitoring_title"])
            message = strings["grant_permissions_message"]
            if missing_labels:
                message = f"{message} ({', '.join(missing_labels)})"
            return message

        @objc.python_method
        def _push_daemon_error(self, message: str) -> None:
            self._daemon_error_message = message
            self._push_daemon_state()

        # Auto-heals a stuck capture flag (e.g. the JS side never called
        # endHotkeyCapture because of a crash/navigation edge case) so the
        # dictation hotkey doesn't stay suppressed indefinitely.
        _HOTKEY_CAPTURE_TIMEOUT_SECONDS = 30.0

        @objc.python_method
        def _set_hotkey_capture_active(self, active: bool) -> None:
            self._hotkey_capture_active = bool(active)
            self._hotkey_capture_started_at = time.monotonic() if active else None

        @objc.python_method
        def _is_hotkey_capture_active(self) -> bool:
            if not self._hotkey_capture_active:
                return False
            started_at = self._hotkey_capture_started_at
            if (
                started_at is not None
                and time.monotonic() - started_at > self._HOTKEY_CAPTURE_TIMEOUT_SECONDS
            ):
                self._set_hotkey_capture_active(False)
                return False
            return True

        @objc.python_method
        def _install_hotkey_event_monitor(self) -> None:
            if self._hotkey_global_monitor is not None or self._hotkey_local_monitor is not None:
                return
            try:
                key_name = str(self.bridge._load_config().hotkey.key)
            except Exception:
                key_name = "right_cmd"
            keycode = macos_keycode_for_hotkey(key_name)
            if keycode is None:
                logging.getLogger(__name__).warning("No keycode mapping for hotkey %s", key_name)
                return
            flag_bit = _HOTKEY_KEYCODE_TO_MODIFIER_FLAG.get(keycode)

            def _handle(event):
                try:
                    if self._is_hotkey_capture_active():
                        return
                    if int(event.keyCode()) != keycode:
                        return
                    if flag_bit is not None:
                        pressed = bool(int(event.modifierFlags()) & flag_bit)
                    else:
                        pressed = False
                    if pressed:
                        self.daemon_controller.notify_hotkey_press()
                    else:
                        self.daemon_controller.notify_hotkey_release()
                except Exception:
                    logging.getLogger(__name__).exception("Hotkey NSEvent handler failed")

            def _handle_local(event):
                _handle(event)
                return event

            self._hotkey_global_monitor = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                NSEventMaskFlagsChanged,
                _handle,
            )
            self._hotkey_local_monitor = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
                NSEventMaskFlagsChanged,
                _handle_local,
            )
            logging.getLogger(__name__).info(
                "Installed NSEvent hotkey monitor for %s (keycode=%s)",
                key_name,
                keycode,
            )

        @objc.python_method
        def _remove_hotkey_event_monitor(self) -> None:
            for monitor in (self._hotkey_global_monitor, self._hotkey_local_monitor):
                if monitor is not None:
                    try:
                        NSEvent.removeMonitor_(monitor)
                    except Exception:
                        logging.getLogger(__name__).exception("Failed to remove hotkey monitor")
            self._hotkey_global_monitor = None
            self._hotkey_local_monitor = None

        @objc.python_method
        def _start_daemon_status_timer(self) -> None:
            if self._memory_terminated or self.daemon_status_timer is not None:
                return
            schedule_timer = (
                NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_
            )
            self.daemon_status_timer = schedule_timer(1.75, self, "pollDaemonStatus:", None, True)

        @objc.python_method
        def _stop_daemon_status_timer(self) -> None:
            if self.daemon_status_timer is not None:
                self.daemon_status_timer.invalidate()
                self.daemon_status_timer = None

        @objc.python_method
        def _reconcile_daemon_status(self) -> bool:
            if self._hotkey_global_monitor is None and self._hotkey_local_monitor is None:
                return False
            if self.daemon_controller.is_running:
                return False
            last_error = getattr(self.daemon_controller, "last_error", None)
            error = str(last_error) if last_error is not None else None
            if not error:
                error = self._strings()["daemon_not_running_message"]
            self._daemon_error_message = self._strings()["daemon_start_failed_message"].format(
                error=error
            )
            self._remove_hotkey_event_monitor()
            return True

        @objc.python_method
        def _dictionary_path(self) -> Path:
            path, _explicit = resolve_dictionary_path(None)
            return path

        @objc.python_method
        def _stop_permission_timer(self) -> None:
            if self.permission_timer is not None:
                self.permission_timer.invalidate()
                self.permission_timer = None

        @objc.python_method
        def _sync_permission_timer(self) -> None:
            if self.onboarding_flow.current_step not in self._permission_step_config:
                self._stop_permission_timer()
                return
            if self.permission_timer is not None:
                return
            schedule_timer = (
                NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_
            )
            self.permission_timer = schedule_timer(1.75, self, "pollPermissions:", None, True)

        @objc.python_method
        def _start_permission_check(self) -> None:
            if self._memory_terminated or self._permission_check_in_progress:
                return
            if self.onboarding_flow.current_step in ("language", "hotkey"):
                if self._pending_permission_start is None:
                    return
            self._sync_permission_timer()
            self._permission_check_in_progress = True
            thread = threading.Thread(
                target=self._check_permissions_in_background,
                daemon=True,
            )
            try:
                thread.start()
            except RuntimeError:
                self._permission_check_in_progress = False

        @objc.python_method
        def _permission_snapshot(self) -> PermissionReport:
            return self._setup_permission_report or PermissionReport(
                microphone=False, accessibility=False, input_monitoring=False
            )

        @objc.python_method
        def _combined_permission_report(self) -> PermissionReport:
            report = check_all_permissions_subprocess()
            if report is None:
                return check_all_permissions()
            return _combine_permission_reports(
                report,
                accessibility_in_process=check_accessibility_permission(),
                input_monitoring_in_process=check_input_monitoring_permission(),
            )

        @objc.python_method
        def _check_permissions_in_background(self) -> None:
            try:
                report = self._combined_permission_report()
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "applyPermissionCheckResult:",
                    {"report": report},
                    False,
                )
            except Exception:
                self._permission_check_in_progress = False

        def applyPermissionCheckResult_(self, payload):  # noqa: N802
            self._permission_check_in_progress = False
            if not self._memory_terminated:
                self._refresh_onboarding_permissions(payload["report"])

        @objc.python_method
        def _refresh_onboarding_permissions(self, report: PermissionReport) -> None:
            previous_report = self._setup_permission_report
            self._setup_permission_report = report
            pending_start = self._pending_permission_start
            self._pending_permission_start = None
            before_step = self.onboarding_flow.current_step
            self.onboarding_flow.rewind_to_missing_permission(report)
            self.onboarding_flow.refresh(report)
            after_step = self.onboarding_flow.current_step
            self._sync_permission_timer()
            if after_step in self._permission_step_config and (
                previous_report is None
                or (before_step in self._permission_step_config and after_step != before_step)
            ):
                self._show_onboarding_window_if_needed()
            if report != previous_report or after_step != before_step:
                self._push_event("permissionsChanged", self._state_payload())
                self._update_status_menu()
            success_message_key = None
            if pending_start is not None:
                message_key, expected_model = pending_start
                if expected_model is None or expected_model == self._configured_model_token():
                    success_message_key = message_key
            if (
                success_message_key is None
                and self.onboarding_flow.is_complete
                and before_step != "done"
            ):
                success_message_key = "all_permissions_granted_started_message"
            if success_message_key is not None:
                self._start_daemon_if_ready(report, success_message_key=success_message_key)

        @objc.python_method
        def _terminate_model_download_process(self) -> None:
            process = self._model_download_process
            if process is None:
                return
            if process.poll() is None:
                process.terminate()
            self._model_download_process = None

        @objc.python_method
        def _configured_model_token(self) -> str | None:
            try:
                config = self.bridge._load_config()
                model_token = str(config.stt.model)
                parse_stt_model(model_token)
            except Exception:
                self._push_daemon_state()
                return None
            return model_token

        @objc.python_method
        def _configured_backend_is_available(self) -> bool:
            try:
                config = self.bridge._load_config()
                model_token = str(config.stt.model)
                backend, _model_id = parse_stt_model(model_token)
            except Exception:
                self._push_daemon_state()
                return False
            if availability.is_backend_available(backend):
                guidance = availability.backend_runtime_guidance(backend)
                if guidance:
                    self._push_daemon_error(guidance)
                    return False
                if backend == "haas":
                    status = self._cached_speech_cpp_status()
                    if status["status"] != "available":
                        self._speech_cpp_start_when_ready = status["status"] == "checking"
                        if status.get("message"):
                            self._push_daemon_error(str(status["message"]))
                        return False
                return True
            self._push_daemon_error(
                self._strings()["model_unavailable_message"].format(model=model_token)
            )
            return False

        @objc.python_method
        def _cached_speech_cpp_status(self) -> dict[str, Any]:
            if (
                not self._speech_cpp_terminated
                and not self._speech_cpp_busy
                and time.monotonic() - self._speech_cpp_checked_at >= 60
            ):
                self._begin_speech_cpp_work(install=False)
            return dict(self._speech_cpp_status)

        @objc.python_method
        def _start_speech_cpp_install(self) -> dict[str, Any]:
            if self._speech_cpp_busy:
                return {
                    "started": False,
                    "errors": ["busy"],
                    "speech_cpp": dict(self._speech_cpp_status),
                }
            # Recheck overrides even when the UI holds an older allowed snapshot.
            if (
                not self._speech_cpp_terminated
                and os.environ.get(haas_runtime.SPEECH_CPP_PATH_ENV) is not None
            ):
                self._begin_speech_cpp_work(install=False)
                return {
                    "started": False,
                    "errors": ["override"],
                    "speech_cpp": dict(self._speech_cpp_status),
                }
            if self._speech_cpp_terminated or not self._speech_cpp_status.get("install_allowed"):
                return {
                    "started": False,
                    "errors": ["unavailable"],
                    "speech_cpp": dict(self._speech_cpp_status),
                }
            self._begin_speech_cpp_work(install=True)
            return {"started": True, "speech_cpp": dict(self._speech_cpp_status)}

        @objc.python_method
        def _begin_speech_cpp_work(self, *, install: bool) -> None:
            self._speech_cpp_operation_id += 1
            operation_id = self._speech_cpp_operation_id
            self._speech_cpp_busy = True
            if install:
                self._speech_cpp_status = dict(
                    self._speech_cpp_status,
                    status="installing",
                    phase="downloading",
                    downloaded_bytes=0,
                    total_bytes=None,
                    install_allowed=False,
                    operation_id=operation_id,
                    message=None,
                )
            else:
                self._speech_cpp_status = dict(
                    self._speech_cpp_status,
                    status="checking",
                    install_allowed=False,
                    operation_id=operation_id,
                )
            try:
                self._speech_cpp_thread = threading.Thread(
                    target=self._run_speech_cpp_work,
                    args=(operation_id, install),
                    daemon=True,
                )
                self._speech_cpp_thread.start()
            except Exception as exc:
                self.applySpeechCppStatus_(
                    {
                        "operation_id": operation_id,
                        "finished": True,
                        "status": dict(
                            self._speech_cpp_status,
                            status="failed",
                            message=str(exc),
                            install_allowed=install,
                        ),
                    }
                )

        @objc.python_method
        def _run_speech_cpp_work(self, operation_id: int, install: bool) -> None:
            cancel = self._speech_cpp_cancel_event

            def progress(payload):
                if cancel.is_set() or payload.get("status") == "complete":
                    return
                self._send_speech_cpp_status(
                    {
                        "operation_id": operation_id,
                        "status": {
                            "status": "installing",
                            "phase": payload.get("status"),
                            "downloaded_bytes": payload.get("downloaded_bytes", 0),
                            "total_bytes": payload.get("total_bytes"),
                            "install_allowed": False,
                        },
                    }
                )

            try:
                if install:
                    _install_managed_speech_cpp(progress, cancel)
                if cancel.is_set():
                    return
                status = _speech_cpp_runtime_status(cancel)
                if install and status["status"] == "missing":
                    status = dict(
                        status,
                        status="failed",
                        message=(
                            "Installation finished but speech.cpp was not found. "
                            "Retry installation."
                        ),
                    )
            except Exception as exc:
                override = os.environ.get(haas_runtime.SPEECH_CPP_PATH_ENV) is not None
                status = {
                    "status": "failed",
                    "message": str(exc),
                    "install_allowed": install and not override,
                    "source": "override" if override else None,
                    "target_version": "0.20.0",
                }
            if not cancel.is_set():
                self._send_speech_cpp_status(
                    {
                        "operation_id": operation_id,
                        "status": status,
                        "finished": True,
                        "recover": install,
                    }
                )

        @objc.python_method
        def _send_speech_cpp_status(self, payload: dict[str, Any]) -> None:
            try:
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "applySpeechCppStatus:",
                    payload,
                    False,
                )
            except Exception:
                LOGGER.debug("Could not deliver speech.cpp status", exc_info=True)

        def applySpeechCppStatus_(self, payload):  # noqa: N802
            if (
                self._speech_cpp_terminated
                or not self._speech_cpp_busy
                or payload.get("operation_id") != self._speech_cpp_operation_id
            ):
                return
            self._speech_cpp_status = dict(
                payload["status"],
                operation_id=self._speech_cpp_operation_id,
            )
            finished = bool(payload.get("finished"))
            if finished:
                self._speech_cpp_busy = False
                self._speech_cpp_checked_at = time.monotonic()
            self._push_event("speechCppStatus", dict(self._speech_cpp_status))
            if finished:
                recover = payload.get("recover") or self._speech_cpp_start_when_ready
                self._speech_cpp_start_when_ready = False
                if (
                    self._dictation_requested
                    and recover
                    and self._speech_cpp_status.get("status") == "available"
                ):
                    model_token = self._configured_model_token()
                    if model_token and model_token.startswith("haas:"):
                        self._start_daemon_if_ready(expected_model=model_token)

        @objc.python_method
        def _cancel_speech_cpp_work(self) -> None:
            self._speech_cpp_terminated = True
            self._speech_cpp_operation_id += 1
            self._speech_cpp_cancel_event.set()

        @objc.python_method
        def _start_model_download(self, model_token: str, success_message_key: str) -> bool:
            process = self._model_download_process
            if process is not None and process.poll() is None:
                return False

            self._model_download_success_message_key = success_message_key
            self._push_event(
                "downloadProgress",
                {"type": "progress", "model": model_token, "fraction": None},
            )
            try:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "ptarmigan_flow.cli",
                        "download-model",
                        "--model",
                        model_token,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            except Exception as exc:
                self._push_event(
                    "downloadProgress",
                    {"type": "error", "model": model_token, "message": str(exc)},
                )
                self._push_daemon_state()
                return True

            self._model_download_process = process
            thread = threading.Thread(
                target=self._read_model_download_progress,
                args=(process, model_token, success_message_key),
                daemon=True,
            )
            self._model_download_thread = thread
            try:
                thread.start()
            except RuntimeError as exc:
                self._terminate_model_download_process()
                self._push_event(
                    "downloadProgress",
                    {"type": "error", "model": model_token, "message": str(exc)},
                )
                self._push_daemon_state()
            return True

        @objc.python_method
        def _read_model_download_progress(
            self,
            process: subprocess.Popen[str],
            model_token: str,
            success_message_key: str,
        ) -> None:
            saw_terminal_event = False
            stream = process.stdout
            if stream is not None:
                for line in stream:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    payload["model"] = model_token
                    payload["success_message_key"] = success_message_key
                    if payload.get("type") in {"done", "error"}:
                        saw_terminal_event = True
                    self._send_model_download_event(payload)
            return_code = process.wait()
            if saw_terminal_event:
                return
            if return_code == 0:
                self._send_model_download_event(
                    {
                        "type": "done",
                        "model": model_token,
                        "success_message_key": success_message_key,
                    }
                )
                return
            self._send_model_download_event(
                {
                    "type": "error",
                    "model": model_token,
                    "message": f"download-model exited with status {return_code}",
                    "success_message_key": success_message_key,
                }
            )

        @objc.python_method
        def _send_model_download_event(self, payload: dict[str, object]) -> None:
            try:
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "applyModelDownloadProgress:",
                    payload,
                    False,
                )
            except Exception:
                return

        def applyModelDownloadProgress_(self, payload):  # noqa: N802
            try:
                event_type = str(payload.get("type", ""))
            except Exception:
                return
            self._push_event("downloadProgress", payload)
            if event_type == "done":
                self._model_download_process = None
                success_key = str(
                    payload.get(
                        "success_message_key",
                        self._model_download_success_message_key,
                    )
                )
                downloaded_model = str(payload.get("model", ""))
                if downloaded_model == self._configured_model_token():
                    self._start_daemon_if_ready(
                        success_message_key=success_key, expected_model=downloaded_model
                    )
                else:
                    self._push_daemon_state()
                return
            if event_type == "error":
                self._model_download_process = None
                self._push_event("daemonState", self._state_payload())

        @objc.python_method
        def _start_daemon_if_ready(
            self,
            report: PermissionReport | None = None,
            *,
            success_message_key: str = "voice_input_started_message",
            expected_model: str | None = None,
        ) -> str | None:
            if not self._dictation_requested or self._speech_cpp_terminated:
                return None
            if report is None:
                self._pending_permission_start = (success_message_key, expected_model)
                self._start_permission_check()
                return None
            if not report.all_granted:
                message = self._missing_permissions_message(report)
                self._push_daemon_error(message)
                return message
            self._daemon_error_message = None
            if not self._configured_backend_is_available():
                self._push_daemon_state()
                return None
            model_token = self._configured_model_token()
            if model_token is None:
                self._push_daemon_state()
                return None
            if not model_download.is_model_downloaded(model_token):
                if model_token in {
                    COHERE_NANO_MODEL_TOKEN,
                    KANARIA_MODEL_TOKEN,
                    TINYASR_JA_MODEL_TOKEN,
                }:
                    message = self._strings()["selected_model_download_required_message"]
                    self._push_daemon_error(message)
                    return message
                self._start_model_download(model_token, success_message_key)
                self._push_daemon_state()
                return None
            if not self.daemon_controller.is_running:
                if self._llm_prompt_in_progress:
                    # The outer call revalidates startup after the modal run loop exits.
                    return None
                request_generation = self._dictation_request_generation
                runtime_generation = self._speech_cpp_operation_id
                try:
                    config_before_prompt = copy.deepcopy(self.bridge._load_config())
                except Exception:
                    config_before_prompt = None
                llm_enabled_override = self._llm_enabled_override_for_start()
                if not self._dictation_requested or self._speech_cpp_terminated:
                    return None
                if request_generation != self._dictation_request_generation:
                    # An explicit Start during the prompt needs fresh preflight checks.
                    return self._start_daemon_if_ready(success_message_key=success_message_key)
                if runtime_generation != self._speech_cpp_operation_id:
                    return None
                try:
                    config_after_prompt = self.bridge._load_config()
                except Exception:
                    config_after_prompt = None
                if config_before_prompt != config_after_prompt:
                    return None
                try:
                    self.daemon_controller.start(llm_enabled_override=llm_enabled_override)
                except Exception as exc:
                    message = self._strings()["daemon_start_failed_message"].format(error=exc)
                    self._push_daemon_error(message)
                    return message
            if not self.daemon_controller.is_running:
                last_error = getattr(self.daemon_controller, "last_error", None)
                error = str(last_error) if last_error is not None else None
                if not error:
                    error = self._strings()["daemon_not_running_message"]
                message = self._strings()["daemon_start_failed_message"].format(error=error)
                self._push_daemon_error(message)
                return message
            self._install_hotkey_event_monitor()
            self._start_daemon_status_timer()
            self._push_daemon_state()
            return None

        @objc.python_method
        def _llm_enabled_override_for_start(self) -> bool | None:
            try:
                llm_cfg = self.bridge._load_config().text.llm_correction
            except Exception:
                return None
            self._llm_prompt_in_progress = True
            try:
                provider = str(getattr(llm_cfg, "provider", "")).strip().lower()
                cli_label = CLI_LLM_PROVIDERS.get(provider)
                return self._llm_ask_memory.resolve(
                    llm_cfg.mode,
                    lambda: self._prompt_llm_for_this_session(
                        cli_label or str(llm_cfg.model), uses_cli=cli_label is not None
                    ),
                    provider=provider,
                )
            finally:
                self._llm_prompt_in_progress = False

        @objc.python_method
        def _prompt_llm_for_this_session(self, model: str, *, uses_cli: bool = False) -> bool:
            strings = self._strings()
            body = strings["llm_ask_body"].format(model=model)
            if uses_cli:
                body += "\n\n" + strings["llm_cli_privacy_note"]
            choice = self._run_alert(
                strings["llm_ask_title"],
                body,
                [strings["llm_ask_use_button"], strings["llm_ask_skip_button"]],
            )
            enabled = choice == 0
            LOGGER.info("LLM correction mode=ask answered in app: enabled=%s", enabled)
            return enabled

        @objc.python_method
        def _request_dictation_start(self) -> str | None:
            self._dictation_request_generation += 1
            self._dictation_requested = True
            return self._start_daemon_if_ready()

        @objc.python_method
        def _request_dictation_stop(self) -> None:
            self._dictation_request_generation += 1
            self._dictation_requested = False
            self._pending_permission_start = None
            self._speech_cpp_start_when_ready = False
            self._stop_daemon()

        @objc.python_method
        def _stop_daemon(self) -> None:
            self.daemon_controller.stop()
            self._remove_hotkey_event_monitor()
            self._push_daemon_state()

        @objc.python_method
        def _request_permission(self, kind: str) -> None:
            if kind == "microphone":
                request_microphone_permission()
            elif kind == "accessibility":
                request_accessibility_permission()
            elif kind == "input_monitoring":
                request_input_monitoring_permission()
            self._start_permission_check()

        @objc.python_method
        def _open_system_settings(self, kind: str) -> None:
            settings_url = self._permission_step_config.get(kind, {}).get("settings_url")
            if settings_url is None:
                return
            url = NSURL.URLWithString_(settings_url)
            if url is not None:
                NSWorkspace.sharedWorkspace().openURL_(url)

        @objc.python_method
        def _current_app_bundle(self) -> Path | None:
            if not getattr(sys, "frozen", False):
                return None
            return app_relaunch.current_app_bundle_path()

        @objc.python_method
        def _current_app_version(self) -> str:
            return app_updater.running_app_version(self._current_app_bundle())

        @objc.python_method
        def _auto_update_supported(self) -> bool:
            # Only frozen release builds check (and recheck) on their own.
            if not getattr(sys, "frozen", False):
                return False
            return app_updater.is_release_version(self._current_app_version())

        @objc.python_method
        def _schedule_startup_update_check(self) -> None:
            if not self._auto_update_supported():
                return
            schedule_timer = (
                NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_
            )
            self._update_startup_timer = schedule_timer(
                _STARTUP_UPDATE_CHECK_DELAY_SECONDS,
                self,
                "startupUpdateCheck:",
                None,
                False,
            )

        @objc.python_method
        def _cancel_startup_update_check(self) -> None:
            timer = self._update_startup_timer
            self._update_startup_timer = None
            if timer is not None:
                timer.invalidate()

        @objc.python_method
        def _schedule_update_recheck(self) -> None:
            if (
                self._update_terminated
                or self._update_recheck_timer is not None
                or self._update_prepared is not None
                or not self._auto_update_supported()
            ):
                return
            LOGGER.info(
                "Update recheck scheduled in %.0f seconds",
                app_updater.UPDATE_RECHECK_DELAY_SECONDS,
            )
            schedule_timer = (
                NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_
            )
            self._update_recheck_timer = schedule_timer(
                app_updater.UPDATE_RECHECK_DELAY_SECONDS,
                self,
                "updateRecheck:",
                None,
                False,
            )

        @objc.python_method
        def _cancel_update_recheck(self) -> None:
            timer = self._update_recheck_timer
            if timer is None:
                return
            self._update_recheck_timer = None
            timer.invalidate()
            LOGGER.info("Update recheck cancelled")

        @objc.python_method
        def _start_update_check(self, *, source: str) -> None:
            manual = source == "manual"
            if self._update_terminated or self._update_prepared is not None:
                return
            if self._update_check_in_progress or self._update_prepare_in_progress:
                LOGGER.info("Update check (%s) skipped: another update task is running", source)
                return
            self._cancel_startup_update_check()
            self._cancel_update_recheck()
            LOGGER.info("Update check started (%s)", source)
            self._update_check_in_progress = True
            self._update_status_menu()
            thread = threading.Thread(
                target=self._check_updates_in_background,
                args=(manual,),
                daemon=True,
            )
            try:
                thread.start()
            except RuntimeError as exc:
                LOGGER.warning("Could not start the update check thread", exc_info=True)
                result = app_updater.UpdateCheckResult(
                    current_version=self._current_app_version(), error=str(exc)
                )
                self.applyUpdateCheckResult_({"manual": manual, "result": result})

        @objc.python_method
        def _check_updates_in_background(self, manual: bool) -> None:
            bundle = self._current_app_bundle()
            current_version = app_updater.running_app_version(bundle)
            try:
                result = app_updater.check_for_update(
                    current_version,
                    frozen=bool(getattr(sys, "frozen", False)),
                    bundle_path=bundle,
                )
            except Exception as exc:  # never let the worker thread die silently
                LOGGER.warning("Update check raised unexpectedly", exc_info=True)
                result = app_updater.UpdateCheckResult(
                    current_version=current_version,
                    error=str(exc),
                )
            try:
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "applyUpdateCheckResult:",
                    {"manual": manual, "result": result},
                    False,
                )
            except Exception:
                LOGGER.warning("Could not post the update check result", exc_info=True)
                self._update_check_in_progress = False

        def applyUpdateCheckResult_(self, payload):  # noqa: N802
            self._update_check_in_progress = False
            if self._update_terminated:
                return
            try:
                manual = bool(payload["manual"])
                result = payload["result"]
            except Exception:
                return
            if not isinstance(result, app_updater.UpdateCheckResult):
                return
            if result.error is None:
                self._update_result = result if result.update_available else None
            else:
                LOGGER.warning("Update check failed: %s", result.error)
            outcome = app_updater.classify_check_result(result)
            LOGGER.info("Update check outcome: %s (manual %s)", outcome, manual)
            self._handle_update_check_outcome(result, outcome, manual=manual)
            self._update_status_menu()
            if manual:
                self._show_update_check_result(result, outcome)

        @objc.python_method
        def _handle_update_check_outcome(
            self,
            result: app_updater.UpdateCheckResult,
            outcome: str,
            *,
            manual: bool,
        ) -> None:
            if outcome == app_updater.CHECK_OUTCOME_RETRY:
                known_result = self._update_result
                if (
                    known_result is None
                    or app_updater.classify_check_result(known_result)
                    != app_updater.CHECK_OUTCOME_BLOCKED
                ):
                    self._schedule_update_recheck()
                return
            self._cancel_update_recheck()
            if outcome != app_updater.CHECK_OUTCOME_PREPARE or result.release is None:
                return
            version = result.release.version
            prepared = self._update_prepared
            if prepared is not None:
                if prepared.version == version:
                    LOGGER.info("Update v%s is already prepared", version)
                    return
                LOGGER.info("Discarding prepared v%s for newer v%s", prepared.version, version)
                app_updater.discard_prepared_update(prepared)
                self._update_prepared = None
            self._start_update_prepare(result, manual=manual)

        @objc.python_method
        def _run_alert(self, title: str, body: str, buttons: list[str]) -> int:
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            alert = NSAlert.alloc().init()
            alert.setMessageText_(title)
            alert.setInformativeText_(body)
            for button in buttons:
                alert.addButtonWithTitle_(button)
            return int(alert.runModal()) - _NS_ALERT_FIRST_BUTTON_RETURN

        @objc.python_method
        def _open_release_page(self, result: app_updater.UpdateCheckResult | None) -> None:
            page = result.release_page_url if result is not None else app_updater.RELEASES_PAGE_URL
            url = NSURL.URLWithString_(page)
            if url is not None:
                NSWorkspace.sharedWorkspace().openURL_(url)

        @objc.python_method
        def _show_update_check_result(
            self,
            result: app_updater.UpdateCheckResult,
            outcome: str,
        ) -> None:
            strings = self._strings()
            if result.error is not None:
                self._run_alert(
                    strings["update_check_failed_title"],
                    result.error,
                    [strings["update_ok_button"]],
                )
                return
            if not result.update_available:
                self._run_alert(
                    strings["update_up_to_date_title"],
                    strings["update_up_to_date_body"].format(version=result.current_version),
                    [strings["update_ok_button"]],
                )
                return
            if outcome == app_updater.CHECK_OUTCOME_PREPARE:
                # Preparation runs in the background; the ready dialog follows.
                return
            self._show_update_blocked(result)

        @objc.python_method
        def _update_blocker_message(
            self,
            result: app_updater.UpdateCheckResult,
            strings: dict[str, str],
        ) -> str:
            blocker = result.install_blocker
            if blocker == app_updater.INSTALL_BLOCK_TRANSLOCATED:
                return strings["update_blocked_translocated"]
            if blocker == app_updater.INSTALL_BLOCK_NOT_WRITABLE:
                bundle = self._current_app_bundle()
                location = str(bundle.parent) if bundle is not None else ""
                return strings["update_blocked_not_writable"].format(path=location)
            if blocker == app_updater.INSTALL_BLOCK_NO_ASSET:
                return strings["update_blocked_no_asset"]
            return strings["update_blocked_dev_build"]

        @objc.python_method
        def _show_update_blocked(self, result: app_updater.UpdateCheckResult) -> None:
            """Explain why the update can't be installed in place and offer the release page."""
            if result.release is None:
                return
            strings = self._strings()
            version = result.release.version
            if result.is_dev_build:
                choice = self._run_alert(
                    strings["update_dev_build_title"],
                    strings["update_dev_build_body"].format(
                        current=result.current_version,
                        version=version,
                    ),
                    [strings["update_release_notes_button"], strings["update_ok_button"]],
                )
            else:
                choice = self._run_alert(
                    strings["update_available_title"].format(version=version),
                    self._update_blocker_message(result, strings),
                    [strings["update_release_notes_button"], strings["update_later_button"]],
                )
            if choice == 0:
                self._open_release_page(result)

        @objc.python_method
        def _start_update_prepare(
            self,
            result: app_updater.UpdateCheckResult,
            *,
            manual: bool,
        ) -> None:
            if (
                self._update_terminated
                or self._update_check_in_progress
                or self._update_prepare_in_progress
                or self._update_prepared is not None
            ):
                return
            bundle = self._current_app_bundle()
            blocker = app_updater.install_blocker(
                current_version=result.current_version,
                frozen=bool(getattr(sys, "frozen", False)),
                bundle_path=bundle,
            )
            if blocker is not None:
                LOGGER.warning(
                    "Update preparation blocked (%s) for bundle %s",
                    blocker,
                    bundle,
                )
                blocked_result = dataclasses.replace(result, install_blocker=blocker)
                self._update_result = blocked_result
                self._update_status_menu()
                if manual:
                    self._show_update_blocked(blocked_result)
                return
            LOGGER.info(
                "Update preparation started: %s -> %s (bundle %s, manual %s)",
                result.current_version,
                result.release.version if result.release is not None else None,
                bundle,
                manual,
            )
            self._update_prepare_in_progress = True
            self._update_prepare_manual = manual
            self._update_bundle = bundle
            self._update_progress = ""
            self._update_status_menu()
            thread = threading.Thread(
                target=self._prepare_update_in_background,
                args=(result, bundle),
                daemon=True,
            )
            try:
                thread.start()
            except RuntimeError as exc:
                LOGGER.warning("Could not start the update preparation thread", exc_info=True)
                self._on_update_prepare_failed(str(exc))

        @objc.python_method
        def _post_update_event(self, payload: dict[str, object]) -> bool:
            if self._update_terminated:
                return False
            try:
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "applyUpdateEvent:",
                    payload,
                    False,
                )
            except Exception:
                LOGGER.exception("Could not post update event")
                return False
            return True

        @objc.python_method
        def _prepare_update_in_background(
            self,
            result: app_updater.UpdateCheckResult,
            bundle: Path,
        ) -> None:
            last_percent = {"value": -1}

            def on_progress(downloaded: int, total: int | None) -> None:
                if not total:
                    return
                percent = min(100, int(downloaded * 100 / total))
                if percent == last_percent["value"]:
                    return
                last_percent["value"] = percent
                self._post_update_event({"kind": "progress", "percent": f"{percent}%"})

            def on_verify() -> None:
                self._post_update_event({"kind": "progress", "percent": ""})

            try:
                prepared = app_updater.prepare_update(
                    result,
                    bundle,
                    progress=on_progress,
                    on_verify=on_verify,
                )
            except Exception as exc:
                LOGGER.warning("Update preparation failed: %s", exc, exc_info=True)
                self._post_update_event({"kind": "failed", "error": str(exc)})
                return
            if not self._post_update_event({"kind": "prepared", "prepared": prepared}):
                app_updater.discard_prepared_update(prepared)

        def applyUpdateEvent_(self, payload):  # noqa: N802
            try:
                kind = payload["kind"]
            except Exception:
                return
            if self._update_terminated:
                if kind == "prepared":
                    app_updater.discard_prepared_update(payload["prepared"])
                return
            if kind == "progress":
                self._update_progress = str(payload.get("percent") or "")
                self._update_status_menu()
                return
            if kind == "prepared":
                self._on_update_prepared(payload["prepared"])
                return
            if kind == "failed":
                self._on_update_prepare_failed(str(payload.get("error") or ""))

        @objc.python_method
        def _on_update_prepared(self, prepared: app_updater.PreparedUpdate) -> None:
            manual = self._update_prepare_manual
            self._update_prepare_in_progress = False
            self._update_prepare_manual = False
            self._update_progress = None
            self._update_prepared = prepared
            self._update_helper_launched = False
            self._cancel_update_recheck()
            LOGGER.info(
                "Update v%s prepared and verified at %s; it is applied on restart or quit",
                prepared.version,
                prepared.new_app,
            )
            self._update_status_menu()
            if manual:
                self._offer_restart_to_update()

        @objc.python_method
        def _on_update_prepare_failed(self, error: str) -> None:
            manual = self._update_prepare_manual
            self._update_prepare_in_progress = False
            self._update_prepare_manual = False
            self._update_progress = None
            self._update_bundle = None
            self._schedule_update_recheck()
            self._update_status_menu()
            if manual:
                self._show_update_failed(error)

        @objc.python_method
        def _show_update_failed(self, error: str) -> None:
            strings = self._strings()
            self._run_alert(
                strings["update_failed_title"],
                strings["update_failed_body"].format(error=error),
                [strings["update_ok_button"]],
            )

        @objc.python_method
        def _has_pending_prepared_update(self) -> bool:
            return self._update_prepared is not None and not self._update_helper_launched

        @objc.python_method
        def _launch_prepared_update(self, *, relaunch: bool) -> str | None:
            """Start the install helper for the prepared update; return an error or ``None``."""
            prepared = self._update_prepared
            bundle = self._update_bundle
            if prepared is None or self._update_helper_launched:
                return "no prepared update"
            try:
                if bundle is None:
                    raise app_updater.UpdateError("app bundle location is unknown")
                app_updater.launch_install_helper(
                    prepared,
                    bundle,
                    log_path=_UPDATE_LOG_PATH,
                    relaunch=relaunch,
                )
            except Exception as exc:
                LOGGER.warning("Update helper launch failed (relaunch %s)", relaunch, exc_info=True)
                app_updater.discard_prepared_update(prepared)
                self._update_prepared = None
                return str(exc)
            self._update_helper_launched = True
            return None

        @objc.python_method
        def _restart_to_update(self) -> bool:
            if not self._has_pending_prepared_update():
                return False
            version = self._update_prepared.version
            error = self._launch_prepared_update(relaunch=True)
            if error is not None:
                self._update_status_menu()
                self._schedule_update_recheck()
                self._show_update_failed(error)
                return False
            LOGGER.info("Terminating so the update helper can install v%s and relaunch", version)
            # The helper waits for this process to exit before swapping the bundle.
            NSApplication.sharedApplication().terminate_(self)
            return True

        @objc.python_method
        def _install_prepared_update_on_quit(self) -> None:
            if self._restart_scheduled:
                return
            if not self._has_pending_prepared_update():
                return
            version = self._update_prepared.version
            LOGGER.info("Quitting with prepared update v%s; installing without relaunch", version)
            error = self._launch_prepared_update(relaunch=False)
            if error is not None:
                LOGGER.warning("Could not install v%s on quit: %s", version, error)

        @objc.python_method
        def _offer_restart_to_update(self) -> None:
            prepared = self._update_prepared
            if prepared is None:
                return
            strings = self._strings()
            choice = self._run_alert(
                strings["update_ready_title"].format(version=prepared.version),
                strings["update_ready_body"].format(version=prepared.version),
                [strings["update_restart_button"], strings["update_later_button"]],
            )
            if choice == 0:
                self._restart_to_update()

        def startupUpdateCheck_(self, timer):  # noqa: N802
            if timer is None or timer is not self._update_startup_timer:
                return
            self._update_startup_timer = None
            self._start_update_check(source="startup")

        def updateRecheck_(self, timer):  # noqa: N802
            if timer is None or timer is not self._update_recheck_timer:
                return
            self._update_recheck_timer = None
            self._start_update_check(source="recheck")

        def checkForUpdates_(self, _sender):  # noqa: N802
            if self._has_pending_prepared_update():
                LOGGER.info(
                    "Manual update check: v%s is already prepared", self._update_prepared.version
                )
                self._offer_restart_to_update()
                return
            self._start_update_check(source="manual")

        def installUpdate_(self, _sender):  # noqa: N802
            if self._has_pending_prepared_update():
                LOGGER.info("Restart to update requested from the menu")
                self._restart_to_update()
                return
            result = self._update_result
            if result is None or result.release is None or self._update_prepare_in_progress:
                return
            LOGGER.info("Update menu item selected (blocker %s)", result.install_blocker)
            if app_updater.classify_check_result(result) == app_updater.CHECK_OUTCOME_BLOCKED:
                self._show_update_blocked(result)

        @objc.python_method
        def _toggle_login(self) -> None:
            if login_item.is_enabled():
                login_item.unregister()
            else:
                login_item.register()
            self._update_status_menu()
            self._update_login_menu_state()
            self._push_event("daemonState", self._state_payload(refresh_login=True))

        @objc.python_method
        def _restart_app(self) -> bool:
            if self._restart_scheduled:
                return True
            if self._update_helper_launched:
                return False
            if app_relaunch.relaunch_app():
                # A normal restart must not apply a prepared update during cleanup.
                self._restart_scheduled = True
                NSApplication.sharedApplication().terminate_(self)
                return True
            strings = self._strings()
            self._run_alert(
                strings["webui_error_title"],
                strings["restart_failed_message"] + "\n\n" + strings["restart_failed_guidance"],
                [strings["update_ok_button"]],
            )
            return False

        @objc.python_method
        def _schedule_audio_wedged_restart(self) -> None:
            # Called from the daemon thread; restart must run on the main thread.
            try:
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "restartAfterAudioWedge:", None, False
                )
            except Exception:
                LOGGER.exception("Could not schedule restart after audio input wedged")

        def restartAfterAudioWedge_(self, _payload):  # noqa: N802
            LOGGER.warning("Audio input wedged in CoreAudio; restarting app")
            self._restart_app()

        def pollPermissions_(self, _timer):  # noqa: N802
            self._start_permission_check()

        def pollDaemonStatus_(self, _timer):  # noqa: N802
            if self._memory_terminated:
                return
            self._start_memory_sample()
            if self._reconcile_daemon_status():
                self._push_daemon_state()
                return
            self._update_status_menu()

        def menuNeedsUpdate_(self, _menu):  # noqa: N802
            # Language/hotkey steps advance inside the web bridge; refresh lazily here.
            self._update_status_menu()
            self._update_login_menu_state()

        def showSetup_(self, _sender):  # noqa: N802
            self._set_route("onboarding")

        def showSettings_(self, _sender):  # noqa: N802
            self._set_route("settings")
            self._push_event("daemonState", self._state_payload())

        def showDictionaryEditor_(self, _sender):  # noqa: N802
            self._set_route("dictionary")

        def toggleLoginAtStartup_(self, _sender):  # noqa: N802
            self._toggle_login()

        def restartApp_(self, _sender):  # noqa: N802
            self._restart_app()

        def quit_(self, _sender):  # noqa: N802
            NSApplication.sharedApplication().terminate_(self)

    app = NSApplication.sharedApplication()
    _set_application_icon(app, NSImage, NSData)
    _install_edit_menu(app, NSMenu, NSMenuItem)
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    delegate = OnboardingController.alloc().init()
    app.setDelegate_(delegate)
    app.run()
    return 0


def main() -> int:
    """Run the native onboarding app."""
    # Must run before anything else: in the PyInstaller bundle the STT backend
    # spawns multiprocessing workers by re-executing this frozen binary. Without
    # freeze_support() those children would fall through to _run_appkit_app() and
    # launch a second GUI instead of running their worker, breaking app startup.
    multiprocessing.freeze_support()

    cli_result = _dispatch_cli_args(sys.argv[1:])
    if cli_result is not None:
        return cli_result

    if sys.platform != "darwin":
        print(f"{APP_NAME} onboarding requires macOS.", file=sys.stderr)
        return 2
    try:
        return _run_appkit_app()
    except ImportError as exc:
        print(f"{APP_NAME} onboarding requires PyObjC: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
