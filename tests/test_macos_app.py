from __future__ import annotations

import logging
import sys
import threading
import types
from pathlib import Path

import pytest

import ptarmigan_flow.cli as cli_module
from ptarmigan_flow import macos_app
from ptarmigan_flow.app_icon import APP_ICON_FILE

ROOT = Path(__file__).resolve().parents[1]


def _source(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _macos_app_source() -> str:
    return _source("src/ptarmigan_flow/macos_app.py")


def test_haas_missing_runtime_surfaces_installation_guidance(monkeypatch) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    controller.bridge = types.SimpleNamespace(
        _load_config=lambda: types.SimpleNamespace(
            stt=types.SimpleNamespace(model="haas:sakasegawa/Haas-ja-v1.0-GGUF")
        )
    )
    errors = []
    controller._push_daemon_error = errors.append
    monkeypatch.setattr(macos_app.availability, "is_backend_available", lambda _: True)
    monkeypatch.setattr(
        macos_app.availability,
        "backend_runtime_guidance",
        lambda _: "Install speech.cpp >=0.9.4; set PTARMIGAN_FLOW_SPEECH_CPP_PATH",
    )
    assert not controller._configured_backend_is_available()
    assert "PTARMIGAN_FLOW_SPEECH_CPP_PATH" in errors[0]
    monkeypatch.setattr(macos_app.availability, "backend_runtime_guidance", lambda _: None)
    controller._speech_cpp_status = {"status": "available", "operation_id": 1}
    controller._speech_cpp_checked_at = macos_app.time.monotonic()
    assert controller._configured_backend_is_available()


def _web_ui_source() -> str:
    return _source("src/ptarmigan_flow/web_ui.py")


def _web_bridge_source() -> str:
    return _source("src/ptarmigan_flow/web_bridge.py")


def _webui_app_source() -> str:
    return _source("src/ptarmigan_flow/webui/app.js")


class _FakeNSMenuItem:
    def __init__(self, title, action, key):
        self.title = title
        self.action = action
        self.key = key
        self.submenu = None

    def setSubmenu_(self, submenu):  # noqa: N802
        self.submenu = submenu

    def setTarget_(self, target):  # noqa: N802
        self.target = target

    def setToolTip_(self, tooltip):  # noqa: N802
        self.tooltip = tooltip

    def setEnabled_(self, enabled):  # noqa: N802
        self.enabled = enabled

    def setHidden_(self, hidden):  # noqa: N802
        self.hidden = hidden

    @classmethod
    def separatorItem(cls):  # noqa: N802
        return cls("", None, "")

    @classmethod
    def alloc(cls):
        return cls._Alloc()

    class _Alloc:
        def initWithTitle_action_keyEquivalent_(self, title, action, key):  # noqa: N802
            return _FakeNSMenuItem(title, action, key)


class _FakeNSMenu:
    def __init__(self, title=""):
        self.title = title
        self.items = []

    def addItem_(self, item):  # noqa: N802
        self.items.append(item)

    def setDelegate_(self, delegate):  # noqa: N802
        self.delegate = delegate

    @classmethod
    def alloc(cls):
        return cls._Alloc()

    class _Alloc:
        def init(self):
            return _FakeNSMenu()

        def initWithTitle_(self, title):  # noqa: N802
            return _FakeNSMenu(title)


def _capture_app_delegate(monkeypatch, daemon_controller_cls):
    captured: dict[str, object] = {
        "global_handlers": [],
        "local_handlers": [],
        "global_monitors": [],
        "local_monitors": [],
        "removed_monitors": [],
        "timers": [],
        "main_thread_calls": [],
    }

    # Native UI tests must never sample the actual app/process tree.
    monkeypatch.setattr(macos_app, "sample_process_memory", lambda: None)

    class FakeNSObject:
        def performSelectorOnMainThread_withObject_waitUntilDone_(self, selector, payload, wait):
            captured["main_thread_calls"].append((selector, payload, wait))

        @classmethod
        def alloc(cls):
            return cls.__new__(cls)

        def init(self):
            return self

    class FakeApp:
        def setApplicationIconImage_(self, _image) -> None:
            pass

        def setMainMenu_(self, menu) -> None:  # noqa: N802
            captured["main_menu"] = menu

        def setActivationPolicy_(self, _policy) -> None:
            pass

        def setDelegate_(self, delegate) -> None:
            captured["delegate"] = delegate

        def run(self) -> None:
            pass

        def terminate_(self, sender) -> None:
            captured.setdefault("terminated", []).append(sender)

        def activateIgnoringOtherApps_(self, _flag) -> None:  # noqa: N802
            pass

    fake_app = FakeApp()

    class FakeNSStatusBar:
        @classmethod
        def systemStatusBar(cls):  # noqa: N802
            return cls()

        def statusItemWithLength_(self, _length):  # noqa: N802
            return types.SimpleNamespace(
                button=lambda: None,
                setMenu_=lambda menu: captured.update(status_menu=menu),
            )

    class FakeNSApplication:
        @staticmethod
        def sharedApplication():
            return fake_app

    class FakeNSImage:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithData_(self, _data):
            return self

        def setSize_(self, _size):  # noqa: N802
            pass

        def setTemplate_(self, _template):  # noqa: N802
            pass

    class FakeNSData:
        @staticmethod
        def dataWithBytes_length_(data, _length):
            return data

    class FakeNSEvent:
        @staticmethod
        def addGlobalMonitorForEventsMatchingMask_handler_(_mask, handler):
            captured["global_handlers"].append(handler)
            monitor = object()
            captured["global_monitors"].append(monitor)
            return monitor

        @staticmethod
        def addLocalMonitorForEventsMatchingMask_handler_(_mask, handler):
            captured["local_handlers"].append(handler)
            monitor = object()
            captured["local_monitors"].append(monitor)
            return monitor

        @staticmethod
        def removeMonitor_(monitor) -> None:
            captured["removed_monitors"].append(monitor)

    class FakeTimer:
        def __init__(self, interval, target, selector, user_info, repeats) -> None:
            self.interval = interval
            self.target = target
            self.selector = selector
            self.user_info = user_info
            self.repeats = repeats
            self.invalidated = False

        def invalidate(self) -> None:
            self.invalidated = True

    class FakeNSTimer:
        @staticmethod
        def scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            interval,
            target,
            selector,
            user_info,
            repeats,
        ):
            timer = FakeTimer(interval, target, selector, user_info, repeats)
            captured["timers"].append(timer)
            return timer

    fake_objc = types.SimpleNamespace(
        python_method=lambda method: method,
        super=lambda cls, instance: super(cls, instance),
    )
    fake_appkit = types.SimpleNamespace(
        NSAlert=object,
        NSApplication=FakeNSApplication,
        NSApplicationActivationPolicyAccessory=0,
        NSControlStateValueOff=0,
        NSControlStateValueOn=1,
        NSEvent=FakeNSEvent,
        NSEventMaskFlagsChanged=1,
        NSImage=FakeNSImage,
        NSImageLeft=2,
        NSMenu=_FakeNSMenu,
        NSMenuItem=_FakeNSMenuItem,
        NSStatusBar=FakeNSStatusBar,
        NSVariableStatusItemLength=0,
        NSWorkspace=object,
    )
    fake_foundation = types.SimpleNamespace(
        NSURL=object,
        NSData=FakeNSData,
        NSObject=FakeNSObject,
        NSTimer=FakeNSTimer,
    )
    fake_web_ui = types.SimpleNamespace(WebUIController=object)

    monkeypatch.setitem(sys.modules, "objc", fake_objc)
    monkeypatch.setitem(sys.modules, "AppKit", fake_appkit)
    monkeypatch.setitem(sys.modules, "Foundation", fake_foundation)
    monkeypatch.setitem(sys.modules, "ptarmigan_flow.web_ui", fake_web_ui)
    monkeypatch.setattr(
        "ptarmigan_flow.logging_setup.configure_app_file_logging",
        lambda _level: "/tmp/ptarmigan-flow-app.log",
    )
    monkeypatch.setattr(macos_app, "InProcessDaemonController", daemon_controller_cls)
    # Native wiring tests must never discover/execute a real speech binary.
    monkeypatch.setattr(
        macos_app,
        "_speech_cpp_runtime_status",
        lambda _cancel: {
            "status": "missing",
            "install_supported": True,
            "install_allowed": True,
        },
    )

    assert macos_app._run_appkit_app() == 0
    return captured


def test_dispatch_cli_args_handles_launchd_python_module_form(monkeypatch) -> None:
    executable = "/Applications/PtarmiganFlow.app/Contents/MacOS/PtarmiganFlow"
    app_argv = [
        executable,
        "-m",
        "ptarmigan_flow.cli",
        "run",
        "--config",
        "/tmp/config.toml",
    ]
    observed: dict[str, list[str]] = {}

    def fake_cli_main() -> int:
        observed["argv"] = sys.argv[:]
        return 7

    monkeypatch.setattr(cli_module, "main", fake_cli_main)
    monkeypatch.setattr(sys, "argv", app_argv[:])

    result = macos_app._dispatch_cli_args(sys.argv[1:])

    assert result == 7
    assert observed["argv"] == [executable, "run", "--config", "/tmp/config.toml"]
    assert sys.argv == app_argv


def test_dispatch_cli_args_routes_activity_overlay_subprocess(monkeypatch) -> None:
    import ptarmigan_flow.activity_overlay as overlay_module

    observed: dict[str, list[str] | None] = {}

    def fake_overlay_main(argv: list[str] | None = None) -> int:
        observed["argv"] = argv
        return 0

    monkeypatch.setattr(overlay_module, "main", fake_overlay_main)

    overlay_args = ["--size", "42", "--margin-right", "24", "--parent-pid", "123"]
    result = macos_app._dispatch_cli_args(["-m", "ptarmigan_flow.activity_overlay", *overlay_args])

    assert result == 0
    assert observed["argv"] == overlay_args


def test_dispatch_cli_args_ignores_normal_app_launch() -> None:
    assert macos_app._dispatch_cli_args([]) is None


def test_dispatch_cli_args_ignores_unknown_module() -> None:
    assert macos_app._dispatch_cli_args(["-m", "ptarmigan_flow.unknown"]) is None


def test_combine_permission_reports_prefers_in_process_accessibility_and_input_monitoring() -> None:
    subprocess_report = macos_app.PermissionReport(
        microphone=False,
        accessibility=False,
        input_monitoring=False,
    )

    accessibility_combined = macos_app._combine_permission_reports(
        subprocess_report,
        accessibility_in_process=True,
        input_monitoring_in_process=False,
    )
    input_monitoring_combined = macos_app._combine_permission_reports(
        subprocess_report,
        accessibility_in_process=False,
        input_monitoring_in_process=True,
    )

    assert accessibility_combined == macos_app.PermissionReport(
        microphone=False,
        accessibility=True,
        input_monitoring=False,
    )
    assert input_monitoring_combined == macos_app.PermissionReport(
        microphone=False,
        accessibility=False,
        input_monitoring=True,
    )


def test_main_calls_freeze_support_before_dispatch(monkeypatch) -> None:
    calls: list[str] = []

    monkeypatch.setattr(
        macos_app.multiprocessing,
        "freeze_support",
        lambda: calls.append("freeze_support"),
    )

    def fake_dispatch(_argv):
        calls.append("dispatch")
        return 0

    monkeypatch.setattr(macos_app, "_dispatch_cli_args", fake_dispatch)

    assert macos_app.main() == 0
    assert calls == ["freeze_support", "dispatch"]


def test_install_edit_menu_wires_standard_paste_actions() -> None:
    class _FakeApp:
        def __init__(self):
            self.main_menu = None

        def setMainMenu_(self, menu):  # noqa: N802
            self.main_menu = menu

    app = _FakeApp()
    macos_app._install_edit_menu(app, _FakeNSMenu, _FakeNSMenuItem)

    assert app.main_menu is not None
    edit_root = app.main_menu.items[0]
    actions = {(item.action, item.key) for item in edit_root.submenu.items}
    assert ("paste:", "v") in actions
    assert ("copy:", "c") in actions
    assert ("cut:", "x") in actions
    assert ("selectAll:", "a") in actions


def test_macos_app_installs_edit_menu_before_run() -> None:
    source = _macos_app_source()
    assert "_install_edit_menu(app, NSMenu, NSMenuItem)" in source


def test_macos_app_sets_runtime_application_icon() -> None:
    source = _macos_app_source()

    assert "importlib.resources" in source
    assert "NSImage" in source
    assert "setApplicationIconImage_" in source
    assert "APP_ICON_FILE" in source
    assert APP_ICON_FILE == "PtarmiganFlow.icns"


def test_macos_app_uses_wkwebview_host_instead_of_fixed_coordinate_appkit_ui() -> None:
    source = _macos_app_source()

    assert "from ptarmigan_flow.web_ui import WebUIController" in source
    assert "self.web_ui = WebUIController" in source
    assert 'self.web_ui.show(route="onboarding")' in source
    assert 'self.web_ui.show(route="settings")' in source
    assert 'self.web_ui.show(route="dictionary")' in source
    for removed in (
        "NSButton",
        "NSTextField",
        "NSPopUpButton",
        "NSProgressIndicator",
        "NSMakeRect(0, 0, 640, 430)",
        "dictionary_row_controls",
        "settings_model_popup",
        "download_progress_indicator",
        "def _label(",
        "def _button(",
    ):
        assert removed not in source


def test_web_ui_hosts_wkwebview_and_message_bridge() -> None:
    source = _web_ui_source()

    assert "WKWebView" in source
    assert "WKWebViewConfiguration" in source
    assert "WKUserContentController" in source
    assert 'addScriptMessageHandler_name_(self, "bridge")' in source
    assert "userContentController_didReceiveScriptMessage_" in source
    assert "window.app.dispatch(" in source
    assert "evaluateJavaScript_completionHandler_" in source
    assert "loadFileURL_allowingReadAccessToURL_" in source
    assert "importlib.resources.files" in source


def test_macos_app_creates_native_status_bar_menu_without_manual_voice_input_controls() -> None:
    source = _macos_app_source()
    build_status_item = source.split("def _build_status_item", maxsplit=1)[1].split(
        "@objc.python_method",
        maxsplit=1,
    )[0]
    update_status_menu = source.split("def _update_status_menu", maxsplit=1)[1].split(
        "@objc.python_method",
        maxsplit=1,
    )[0]

    assert "NSStatusBar" in source
    assert "NSVariableStatusItemLength" in source
    assert "statusItemWithLength_" in source
    assert "self.status_item" in source
    assert "self.status_menu" in source
    assert 'strings["dictation_stopped_menu"]' in source
    assert "self.start_menu_item" not in build_status_item
    assert "stop_menu_item" not in build_status_item
    assert "startDictation:" not in build_status_item
    assert "stopDictation:" not in build_status_item
    assert 'strings["start_dictation_button"]' not in build_status_item
    assert 'strings["stop_dictation_button"]' not in build_status_item
    assert "self.start_menu_item" not in update_status_menu
    assert "stop_menu_item" not in update_status_menu
    assert 'strings["settings_menu"]' in source
    assert 'strings["edit_dictionary_menu"]' in source
    assert 'strings["login_at_startup_menu"]' in source
    assert 'strings["quit_menu"]' in source


def test_macos_app_wires_web_bridge_to_existing_logic() -> None:
    source = _macos_app_source()

    assert "from ptarmigan_flow.web_bridge import BridgeDependencies, WebBridgeDispatcher" in source
    assert "self.bridge = WebBridgeDispatcher" in source
    assert "BridgeDependencies(" in source
    assert "config_path=default_config_path" in source
    assert "check_permissions=check_all_permissions" in source
    assert "available_model_entries=availability.available_model_entries" in source
    assert "is_model_downloaded=model_download.is_model_downloaded" in source
    assert "resolve_dictionary_path=self._dictionary_path" in source
    assert "request_permission=self._request_permission" in source
    assert "open_system_settings=self._open_system_settings" in source
    assert "start_dictation=self._request_dictation_start" in source
    assert "stop_dictation=self._request_dictation_stop" in source
    assert "login_is_enabled=login_item.is_enabled" in source
    assert "login_register=login_item.register" in source
    assert "login_unregister=login_item.unregister" in source
    assert "restart_app=self._restart_app" in source
    assert "mark_hotkey_confirmed=onboarding_flow_module.mark_hotkey_confirmed" in source


def test_macos_app_uses_in_process_daemon_controller() -> None:
    source = _macos_app_source()

    assert (
        "from ptarmigan_flow.app_daemon_controller import (\n    InProcessDaemonController,\n)"
    ) in source
    assert "daemon_run_command" not in source
    assert "    DaemonController,\n" not in source
    assert (
        "self.daemon_controller = InProcessDaemonController(\n"
        "                default_config_path(),\n"
        "                on_audio_input_unavailable=self._schedule_audio_wedged_restart,\n"
        "            )"
    ) in source


def test_macos_app_restarts_on_main_thread_when_audio_input_wedges(monkeypatch, caplog) -> None:
    class RecordingDaemonController(_StoppedDaemonController):
        instances: list[RecordingDaemonController] = []

        def __init__(self, _config_path, **kwargs) -> None:
            super().__init__(_config_path)
            self.kwargs = kwargs
            RecordingDaemonController.instances.append(self)

    captured = _capture_app_delegate(monkeypatch, RecordingDaemonController)
    controller = captured["delegate"]
    dispatched = []
    restarts = []
    controller.performSelectorOnMainThread_withObject_waitUntilDone_ = (
        lambda selector, payload, wait: dispatched.append((selector, payload, wait))
    )
    controller._restart_app = lambda: restarts.append("restart") or True

    callback = RecordingDaemonController.instances[-1].kwargs["on_audio_input_unavailable"]
    callback()

    assert dispatched == [("restartAfterAudioWedge:", None, False)]
    assert restarts == []

    caplog.set_level(logging.WARNING, logger="ptarmigan_flow.macos_app")
    controller.restartAfterAudioWedge_(None)

    assert restarts == ["restart"]
    assert "Audio input wedged in CoreAudio; restarting app" in caplog.text


def test_macos_app_installs_main_thread_nsevent_hotkey_monitor() -> None:
    source = _macos_app_source()
    init_body = source.split("def init(self):", maxsplit=1)[1].split(
        "def applicationDidFinishLaunching_",
        maxsplit=1,
    )[0]
    install_body = source.split("def _install_hotkey_event_monitor(self) -> None:", maxsplit=1)[
        1
    ].split("def _remove_hotkey_event_monitor(self) -> None:", maxsplit=1)[0]
    remove_body = source.split("def _remove_hotkey_event_monitor(self) -> None:", maxsplit=1)[
        1
    ].split("@objc.python_method", maxsplit=1)[0]
    start_method = source.split("def _start_daemon_if_ready", maxsplit=1)[1].split(
        "@objc.python_method",
        maxsplit=1,
    )[0]
    stop_method = source.split("def _stop_daemon(self) -> None:", maxsplit=1)[1].split(
        "@objc.python_method",
        maxsplit=1,
    )[0]

    assert "from ptarmigan_flow.hotkey_monitor import macos_keycode_for_hotkey" in source
    assert "NSEvent" in source
    assert "NSEventMaskFlagsChanged" in source
    assert "_HOTKEY_KEYCODE_TO_MODIFIER_FLAG = {" in source
    assert "60: 1 << 17" in source
    assert "self._hotkey_global_monitor = None" in init_body
    assert "self._hotkey_local_monitor = None" in init_body
    assert "key_name = str(self.bridge._load_config().hotkey.key)" in install_body
    assert "macos_keycode_for_hotkey(key_name)" in install_body
    assert "flag_bit = _HOTKEY_KEYCODE_TO_MODIFIER_FLAG.get(keycode)" in install_body
    assert "event.keyCode()" in install_body
    assert "event.modifierFlags()" in install_body
    assert "self.daemon_controller.notify_hotkey_press()" in install_body
    assert "self.daemon_controller.notify_hotkey_release()" in install_body
    assert "NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(" in install_body
    assert "NSEvent.addLocalMonitorForEventsMatchingMask_handler_(" in install_body
    assert "NSEvent.removeMonitor_(monitor)" in remove_body
    assert "if not self.daemon_controller.is_running:" in start_method
    assert start_method.index("self._install_hotkey_event_monitor()") < start_method.rindex(
        "self._push_daemon_state()"
    )
    assert stop_method.index("self.daemon_controller.stop()") < stop_method.index(
        "self._remove_hotkey_event_monitor()"
    )
    assert stop_method.index("self._remove_hotkey_event_monitor()") < stop_method.index(
        "self._push_daemon_state()"
    )


def test_macos_app_right_shift_nsevent_handler_notifies_daemon_controller(monkeypatch) -> None:
    class FakeDaemonController:
        def __init__(self, _config_path, **_kwargs) -> None:
            self.is_running = True
            self.events: list[str] = []

        def start(self, **_kwargs) -> None:
            self.is_running = True

        def stop(self) -> None:
            self.is_running = False

        def notify_hotkey_press(self) -> None:
            self.events.append("press")

        def notify_hotkey_release(self) -> None:
            self.events.append("release")

    class FakeEvent:
        def __init__(self, keycode: int, flags: int) -> None:
            self._keycode = keycode
            self._flags = flags

        def keyCode(self) -> int:  # noqa: N802 - mirrors NSEvent
            return self._keycode

        def modifierFlags(self) -> int:  # noqa: N802 - mirrors NSEvent
            return self._flags

    captured = _capture_app_delegate(monkeypatch, FakeDaemonController)
    controller = captured["delegate"]
    controller.bridge = types.SimpleNamespace(
        _load_config=lambda: types.SimpleNamespace(hotkey=types.SimpleNamespace(key="right_shift"))
    )

    controller._install_hotkey_event_monitor()

    global_handler = captured["global_handlers"][0]
    local_handler = captured["local_handlers"][0]
    wrong_key_event = FakeEvent(59, 1 << 17)
    press_event = FakeEvent(60, 1 << 17)
    release_event = FakeEvent(60, 0)

    global_handler(wrong_key_event)
    global_handler(press_event)
    global_handler(release_event)
    local_handler(press_event)
    local_handler(release_event)

    assert controller.daemon_controller.events == [
        "press",
        "release",
        "press",
        "release",
    ]
    assert local_handler(wrong_key_event) is wrong_key_event


def test_macos_app_reconciles_async_daemon_failure_after_monitor_install(
    monkeypatch,
) -> None:
    class FakeDaemonController:
        def __init__(self, _config_path, **_kwargs) -> None:
            self._is_running = False
            self.last_error: Exception | None = None
            self.start_calls = 0

        @property
        def is_running(self) -> bool:
            return self._is_running

        def start(self, **_kwargs) -> None:
            self.start_calls += 1
            self._is_running = True

        def fail_later(self) -> None:
            self._is_running = False
            self.last_error = RuntimeError("daemon boot failed after thread start")

        def stop(self) -> None:
            self._is_running = False

        def notify_hotkey_press(self) -> None:
            pass

        def notify_hotkey_release(self) -> None:
            pass

    captured = _capture_app_delegate(monkeypatch, FakeDaemonController)
    controller = captured["delegate"]
    pushed: list[tuple[str, dict[str, object]]] = []
    controller.web_ui = types.SimpleNamespace(
        push_event=lambda event, payload: pushed.append((event, payload))
    )
    controller.bridge = types.SimpleNamespace(
        _load_config=lambda: types.SimpleNamespace(hotkey=types.SimpleNamespace(key="right_shift")),
        handle_action=lambda _action, _payload: {
            "language": "en",
            "daemon_running": controller.daemon_controller.is_running,
        },
    )
    controller._configured_backend_is_available = lambda: True
    controller._configured_model_token = lambda: "moonshine/base"
    monkeypatch.setattr(macos_app.model_download, "is_model_downloaded", lambda _token: True)

    result = controller._start_daemon_if_ready(
        macos_app.PermissionReport(
            microphone=True,
            accessibility=True,
            input_monitoring=True,
        )
    )
    controller.daemon_controller.fail_later()

    assert result is None
    assert controller.daemon_controller.start_calls == 1
    assert len(captured["timers"]) == 1
    assert captured["timers"][0].selector == "pollDaemonStatus:"

    controller.pollDaemonStatus_(captured["timers"][0])

    assert controller._hotkey_global_monitor is None
    assert controller._hotkey_local_monitor is None
    # The app status timer also serves memory sampling while dictation is stopped.
    assert captured["timers"][0].invalidated is False
    assert captured["removed_monitors"] == [
        captured["global_monitors"][0],
        captured["local_monitors"][0],
    ]
    assert pushed[-1][0] == "daemonState"
    assert pushed[-1][1]["daemon_running"] is False
    assert (
        pushed[-1][1]["daemon_error_message"]
        == "Could not start voice input: daemon boot failed after thread start"
    )


def test_macos_app_surfaces_daemon_error_when_start_returns_not_running(
    monkeypatch,
) -> None:
    class FakeDaemonController:
        def __init__(self, _config_path, **_kwargs) -> None:
            self.is_running = False
            self.last_error: Exception | None = None
            self.start_calls = 0

        def start(self, **_kwargs) -> None:
            self.start_calls += 1
            self.last_error = RuntimeError("daemon boot failed")

        def stop(self) -> None:
            self.is_running = False

        def notify_hotkey_press(self) -> None:
            pass

        def notify_hotkey_release(self) -> None:
            pass

    captured = _capture_app_delegate(monkeypatch, FakeDaemonController)
    controller = captured["delegate"]
    pushed: list[tuple[str, dict[str, object]]] = []
    controller.web_ui = types.SimpleNamespace(
        push_event=lambda event, payload: pushed.append((event, payload))
    )
    controller.bridge = types.SimpleNamespace(
        handle_action=lambda _action, _payload: {
            "language": "en",
            "daemon_running": False,
        }
    )
    controller._configured_backend_is_available = lambda: True
    controller._configured_model_token = lambda: "moonshine/base"
    monkeypatch.setattr(macos_app.model_download, "is_model_downloaded", lambda _token: True)

    result = controller._start_daemon_if_ready(
        macos_app.PermissionReport(
            microphone=True,
            accessibility=True,
            input_monitoring=True,
        )
    )

    assert controller.daemon_controller.start_calls == 1
    assert isinstance(result, str)
    assert pushed[-1][0] == "daemonState"
    assert pushed[-1][1]["daemon_error_message"] == result
    assert "Could not start voice input" in result
    assert "daemon boot failed" in result


def test_web_bridge_is_pyobjc_independent() -> None:
    source = _web_bridge_source()

    for forbidden in ("AppKit", "Foundation", "WebKit", "objc"):
        assert forbidden not in source
    assert "def handle_action(action: str, payload: dict)" in source
    assert "class WebBridgeDispatcher" in source
    assert "class BridgeDependencies" in source


def test_macos_app_starts_onboarding_from_persisted_language_state() -> None:
    source = _macos_app_source()

    assert "language_was_selected()" in source
    assert "hotkey_was_confirmed()" in source
    assert "self.onboarding_flow.start(" in source
    assert "report=check_all_permissions()" in source
    assert "language_already_selected=onboarding_flow_module.language_was_selected()" in source
    assert "hotkey_already_confirmed=onboarding_flow_module.hotkey_was_confirmed()" in source
    assert "self.bridge.set_onboarding_flow(self.onboarding_flow)" in source


def test_macos_app_polls_permissions_through_subprocess_and_pushes_changes() -> None:
    source = _macos_app_source()

    assert "NSTimer" in source
    assert 'schedule_timer(1.75, self, "pollPermissions:", None, True)' in source
    assert "check_all_permissions_subprocess" in source
    assert "report = check_all_permissions_subprocess()" in source
    assert "check_accessibility_permission()" in source
    assert "check_input_monitoring_permission()" in source
    assert "_combine_permission_reports(" in source
    assert "if report is None:" in source
    assert "report = check_all_permissions()" in source
    assert "threading.Thread(" in source
    assert "daemon=True" in source
    assert "performSelectorOnMainThread_withObject_waitUntilDone_" in source
    assert "def applyPermissionCheckResult_(self, payload):" in source
    assert 'self._push_event("permissionsChanged", self._state_payload())' in source


def test_macos_app_permission_refresh_auto_advances_and_starts_daemon_when_ready() -> None:
    source = _macos_app_source()
    refresh_method = source.split("def _refresh_onboarding_permissions", maxsplit=1)[1].split(
        "@objc.python_method",
        maxsplit=1,
    )[0]

    assert "before_step = self.onboarding_flow.current_step" in refresh_method
    assert "self.onboarding_flow.refresh(report)" in refresh_method
    assert "after_step = self.onboarding_flow.current_step" in refresh_method
    assert "if after_step != before_step:" in refresh_method
    assert "if report.all_granted:" in refresh_method
    assert "self._start_daemon_if_ready(" in refresh_method
    assert 'success_message_key="all_permissions_granted_started_message"' in refresh_method


def test_macos_app_downloads_model_with_jsonl_child_process_and_pushes_progress() -> None:
    source = _macos_app_source()

    assert "import json" in source
    assert "subprocess.Popen(" in source
    assert "sys.executable" in source
    assert '"-m"' in source
    assert '"ptarmigan_flow.cli"' in source
    assert '"download-model"' in source
    assert "stdout=subprocess.PIPE" in source
    assert "stderr=subprocess.STDOUT" in source
    assert "text=True" in source
    assert "target=self._read_model_download_progress" in source
    assert "json.loads(line)" in source
    assert 'self._push_event("downloadProgress", payload)' in source
    assert 'self._push_event("daemonState", self._state_payload())' in source
    assert "NSProgressIndicator" not in source


def test_macos_app_guards_daemon_start_by_permissions_backend_and_model_download() -> None:
    source = _macos_app_source()
    start_method = source.split("def _start_daemon_if_ready", maxsplit=1)[1].split(
        "@objc.python_method",
        maxsplit=1,
    )[0]

    assert "self._last_permission_report or self._combined_permission_report()" in start_method
    assert "if not report.all_granted:" in start_method
    assert "if not self._configured_backend_is_available():" in start_method
    assert "model_token = self._configured_model_token()" in start_method
    assert "model_download.is_model_downloaded(model_token)" in start_method
    assert "self._start_model_download(model_token, success_message_key)" in start_method
    assert "self.daemon_controller.start(llm_enabled_override=llm_enabled_override)" in start_method
    assert "self._push_daemon_state()" in start_method


def test_macos_app_download_done_event_starts_daemon_only_for_configured_model(
    monkeypatch,
) -> None:
    class FakeDaemonController:
        def __init__(self, _config_path, **_kwargs) -> None:
            self.is_running = False

        def start(self, **_kwargs) -> None:
            self.is_running = True

        def stop(self) -> None:
            self.is_running = False

        def notify_hotkey_press(self) -> None:
            pass

        def notify_hotkey_release(self) -> None:
            pass

    captured = _capture_app_delegate(monkeypatch, FakeDaemonController)
    controller = captured["delegate"]
    controller.web_ui = types.SimpleNamespace(push_event=lambda _event, _payload: None)
    controller._configured_model_token = lambda: "moonshine/base"

    start_daemon_calls: list[dict[str, object]] = []
    push_daemon_state_calls: list[None] = []
    controller._start_daemon_if_ready = lambda **kwargs: start_daemon_calls.append(kwargs)
    controller._push_daemon_state = lambda: push_daemon_state_calls.append(None)

    controller.applyModelDownloadProgress_(
        {
            "type": "done",
            "model": "moonshine/base",
            "success_message_key": "voice_input_started_message",
        }
    )

    assert start_daemon_calls == [{"success_message_key": "voice_input_started_message"}]
    assert push_daemon_state_calls == []

    controller.applyModelDownloadProgress_(
        {
            "type": "done",
            "model": "granite:ibm/other",
            "success_message_key": "voice_input_started_message",
        }
    )

    assert start_daemon_calls == [{"success_message_key": "voice_input_started_message"}]
    assert push_daemon_state_calls == [None]


def test_macos_app_surfaces_missing_permission_message_when_daemon_start_is_blocked() -> None:
    source = _macos_app_source()
    start_method = source.split("def _start_daemon_if_ready", maxsplit=1)[1].split(
        "@objc.python_method",
        maxsplit=1,
    )[0]

    assert "self._missing_permissions_message(report)" in start_method
    assert "self._daemon_error_message" in source
    assert '"daemon_error_message"' in source
    assert 'strings["grant_permissions_message"]' in source
    assert 'strings["accessibility_title"]' in source
    assert 'strings["input_monitoring_title"]' in source


def test_macos_app_daemon_start_reuses_latest_combined_permission_report(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeNSObject:
        @classmethod
        def alloc(cls):
            return cls.__new__(cls)

        def init(self):
            return self

    class FakeApp:
        def setApplicationIconImage_(self, _image) -> None:
            pass

        def setMainMenu_(self, menu) -> None:  # noqa: N802
            captured["main_menu"] = menu

        def setActivationPolicy_(self, _policy) -> None:
            pass

        def setDelegate_(self, delegate) -> None:
            captured["delegate"] = delegate

        def run(self) -> None:
            pass

        def terminate_(self, sender) -> None:
            captured.setdefault("terminated", []).append(sender)

        def activateIgnoringOtherApps_(self, _flag) -> None:  # noqa: N802
            pass

    fake_app = FakeApp()

    class FakeNSApplication:
        @staticmethod
        def sharedApplication():
            return fake_app

    class FakeNSImage:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithData_(self, _data):
            return self

        def setSize_(self, _size):  # noqa: N802
            pass

        def setTemplate_(self, _template):  # noqa: N802
            pass

    class FakeNSData:
        @staticmethod
        def dataWithBytes_length_(data, _length):
            return data

    class FakeNSEvent:
        @staticmethod
        def addGlobalMonitorForEventsMatchingMask_handler_(_mask, _handler):
            return object()

        @staticmethod
        def addLocalMonitorForEventsMatchingMask_handler_(_mask, _handler):
            return object()

        @staticmethod
        def removeMonitor_(_monitor) -> None:
            return None

    class FakeTimer:
        def invalidate(self) -> None:
            pass

    class FakeNSTimer:
        @staticmethod
        def scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            _interval,
            _target,
            _selector,
            _user_info,
            _repeats,
        ):
            return FakeTimer()

    class FakeInProcessDaemonController:
        def __init__(self, _config_path, **_kwargs) -> None:
            self.is_running = False
            self.start_calls = 0

        def start(self, **_kwargs) -> None:
            self.start_calls += 1
            self.is_running = True

        def stop(self) -> None:
            self.is_running = False

    fake_objc = types.SimpleNamespace(
        python_method=lambda method: method,
        super=lambda cls, instance: super(cls, instance),
    )
    fake_appkit = types.SimpleNamespace(
        NSAlert=object,
        NSApplication=FakeNSApplication,
        NSApplicationActivationPolicyAccessory=0,
        NSControlStateValueOff=0,
        NSControlStateValueOn=1,
        NSEvent=FakeNSEvent,
        NSEventMaskFlagsChanged=1,
        NSImage=FakeNSImage,
        NSImageLeft=2,
        NSMenu=_FakeNSMenu,
        NSMenuItem=_FakeNSMenuItem,
        NSStatusBar=object,
        NSVariableStatusItemLength=0,
        NSWorkspace=object,
    )
    fake_foundation = types.SimpleNamespace(
        NSURL=object,
        NSData=FakeNSData,
        NSObject=FakeNSObject,
        NSTimer=FakeNSTimer,
    )
    fake_web_ui = types.SimpleNamespace(WebUIController=object)

    monkeypatch.setitem(sys.modules, "objc", fake_objc)
    monkeypatch.setitem(sys.modules, "AppKit", fake_appkit)
    monkeypatch.setitem(sys.modules, "Foundation", fake_foundation)
    monkeypatch.setitem(sys.modules, "ptarmigan_flow.web_ui", fake_web_ui)
    monkeypatch.setattr(
        "ptarmigan_flow.logging_setup.configure_app_file_logging",
        lambda _level: "/tmp/ptarmigan-flow-app.log",
    )
    monkeypatch.setattr(macos_app, "InProcessDaemonController", FakeInProcessDaemonController)
    monkeypatch.setattr(
        macos_app,
        "check_all_permissions",
        lambda: macos_app.PermissionReport(
            microphone=True,
            accessibility=False,
            input_monitoring=True,
        ),
    )
    monkeypatch.setattr(macos_app.model_download, "is_model_downloaded", lambda _token: True)

    assert macos_app._run_appkit_app() == 0
    controller = captured["delegate"]
    controller._last_permission_report = macos_app.PermissionReport(
        microphone=True,
        accessibility=True,
        input_monitoring=True,
    )
    pushed_errors: list[str] = []
    pushed_states: list[str] = []
    controller._missing_permissions_message = lambda _report: "grant all permissions"
    controller._push_daemon_error = lambda message: pushed_errors.append(message)
    controller._push_daemon_state = lambda: pushed_states.append("daemonState")
    controller._configured_backend_is_available = lambda: True
    controller._configured_model_token = lambda: "moonshine/base"
    # Keep the test independent of the user's real LLM correction mode.
    controller._llm_enabled_override_for_start = lambda: None

    result = controller._start_daemon_if_ready()

    assert result is None
    assert pushed_errors == []
    assert controller.daemon_controller.start_calls == 1
    assert pushed_states == ["daemonState"]


def test_webui_done_screen_omits_manual_voice_input_start_and_stop_buttons() -> None:
    source = _webui_app_source()
    done_template = source.split('if (current === "done")', maxsplit=1)[1].split(
        "return renderPermissionStep(current, dots);",
        maxsplit=1,
    )[0]

    assert 'data-action="start"' not in done_template
    assert 'data-action="stop"' not in done_template
    assert 't("start_dictation_button")' not in done_template
    assert 't("stop_dictation_button")' not in done_template
    assert 'data-route="settings"' in done_template
    assert 'data-action="toggle-login"' in done_template


def test_webui_onboarding_includes_hotkey_confirmation_step() -> None:
    source = _webui_app_source()

    assert (
        '["language", "hotkey", "microphone", "accessibility", "input_monitoring", "done"]'
        in source
    )
    assert 'if (current === "hotkey")' in source
    assert 't("hotkey_confirm_title")' in source
    assert 't("hotkey_confirm_body")' in source
    assert 't("hotkey_select_label")' in source
    assert 'renderHotkeyCapture("onboarding-hotkey", hotkey)' in source
    assert 'getElementById("onboarding-hotkey")' in source
    assert 'data-action="confirm-hotkey"' in source
    assert 'bridge("confirmHotkey", { hotkey: selectedHotkey })' in source
    for hotkey in (
        "right_cmd",
        "left_cmd",
        "right_shift",
        "left_shift",
        "right_alt",
        "left_alt",
        "right_ctrl",
        "left_ctrl",
    ):
        assert f'"{hotkey}"' in source


def test_webui_hotkey_capture_widget_replaces_dropdowns() -> None:
    source = _webui_app_source()

    # The old <select>-based hotkey pickers are gone from both onboarding
    # and settings; a shared press-to-set capture widget is used instead.
    assert "function hotkeyOptions()" not in source
    assert "data-hotkey-capture" in source
    assert "data-hotkey-change" in source
    assert "data-hotkey-badge" in source
    assert "data-hotkey-message" in source
    assert 't("hotkey_capture_change_button")' in source
    assert 't("hotkey_capture_prompt")' in source
    assert 't("hotkey_capture_unsupported")' in source

    # KeyboardEvent.code -> supported hotkey token mapping.
    for code, token in (
        ("MetaRight", "right_cmd"),
        ("MetaLeft", "left_cmd"),
        ("ShiftRight", "right_shift"),
        ("ShiftLeft", "left_shift"),
        ("AltRight", "right_alt"),
        ("AltLeft", "left_alt"),
        ("ControlRight", "right_ctrl"),
        ("ControlLeft", "left_ctrl"),
    ):
        assert f'{code}: "{token}"' in source

    assert 'bridge("beginHotkeyCapture")' in source
    assert 'bridge("endHotkeyCapture")' in source
    assert "endActiveHotkeyCapture()" in source


def test_webui_nav_hides_onboarding_tab_when_setup_not_required() -> None:
    source = _webui_app_source()

    assert 'state.setup_required ? navButton("onboarding", "route_onboarding") : ""' in source
    assert 'if (route === "onboarding" && !state.setup_required && !haasNeedsRuntime)' in source


def test_macos_app_exposes_menu_actions_to_web_routes_and_bridge_side_effects() -> None:
    source = _macos_app_source()

    assert "def startDictation_(self, _sender):" not in source
    assert "def stopDictation_(self, _sender):" not in source
    assert "def showSettings_(self, _sender):" in source
    assert "def showDictionaryEditor_(self, _sender):" in source
    assert "def toggleLoginAtStartup_(self, _sender):" in source
    assert "def restartApp_(self, _sender):" in source
    assert "def _restart_app(self) -> bool:" in source
    assert 'self._set_route("settings")' in source
    assert 'self._set_route("dictionary")' in source
    assert "self._toggle_login()" in source
    assert "NSApplication.sharedApplication().terminate_(self)" in source


def test_restart_action_dispatches_to_normal_restart(monkeypatch) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    calls = []
    controller._restart_app = lambda: calls.append("restart")

    controller.restartApp_(None)

    assert calls == ["restart"]
    assert "terminated" not in captured


def test_macos_app_shutdown_runs_plain_cleanup_steps() -> None:
    source = _macos_app_source()
    terminate_parts = source.split(
        "def applicationWillTerminate_(self, _notification):",
        maxsplit=1,
    )
    terminate_body = terminate_parts[1].split("def applicationDidBecomeActive_", maxsplit=1)[0]
    terminate_lines = [
        line.strip()
        for line in terminate_body.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    assert terminate_lines == [
        "watchdog = termination_watchdog.arm_termination_watchdog()",
        "self._memory_terminated = True",
        "self._update_terminated = True",
        "self._cancel_startup_update_check()",
        "self._cancel_update_recheck()",
        "self._stop_daemon_status_timer()",
        "self._stop_permission_timer()",
        "self._terminate_model_download_process()",
        "self._cancel_speech_cpp_work()",
        "self._remove_hotkey_event_monitor()",
        "self.daemon_controller.stop()",
        "self._install_prepared_update_on_quit()",
        "watchdog.disarm()",
    ]


def test_macos_app_wires_login_item_toggle_with_checkmark() -> None:
    source = _macos_app_source()

    assert "login_item.is_enabled()" in source
    assert "login_item.register()" in source
    assert "login_item.unregister()" in source
    assert "self.login_menu_item.setState_(" in source
    assert "NSControlStateValueOn" in source
    assert "NSControlStateValueOff" in source


def test_macos_app_routes_user_messages_through_localized_strings() -> None:
    source = _macos_app_source()

    for literal in (
        "Grant all permissions before starting dictation.",
        "Dictation daemon is not running yet.",
        "Could not start dictation:",
        "Dictation started.",
        "All permissions granted. Dictation started.",
        "Dictation stopped.",
        "Could not restart app.",
        "Saved language to",
        "Could not save language:",
        "Opened config:",
        "Login at startup enabled.",
        "Login at startup disabled.",
        "Could not enable login at startup.",
        "Could not disable login at startup.",
        "Dictionary Editor",
        "Exact Rules",
        "Regex Rules",
        "Canonical",
        "Candidates / Patterns (comma-separated)",
        "No rules yet.",
        "Add Exact",
        "Add Regex",
        "Delete",
        "Dictionary saved. Restart dictation to apply changes.",
        "Invalid dictionary rule:",
    ):
        assert literal not in source


def test_macos_app_removes_launchd_buttons_from_app_ui() -> None:
    source = _macos_app_source()

    assert 'self._button("Install Login Startup", "installLaunchAgent:"' not in source
    assert 'self._button("Restart Daemon", "restartLaunchAgent:"' not in source
    assert "def installLaunchAgent_(self, _sender):" not in source
    assert "def restartLaunchAgent_(self, _sender):" not in source
    assert "install_launch_agent" not in source
    assert "restart_launch_agent" not in source


class _FakeStatusMenuItem:
    def __init__(self) -> None:
        self.title = ""
        self.hidden = False
        self.state = None
        self.action = "unset"

    def setToolTip_(self, tooltip) -> None:  # noqa: N802
        self.tooltip = tooltip

    def setTitle_(self, title) -> None:  # noqa: N802
        self.title = title

    def setHidden_(self, hidden) -> None:  # noqa: N802
        self.hidden = bool(hidden)

    def setState_(self, state) -> None:  # noqa: N802
        self.state = state

    def setAction_(self, action) -> None:  # noqa: N802
        self.action = action


def _install_fake_status_menu(controller, language: str = "ja") -> types.SimpleNamespace:
    button = _FakeStatusMenuItem()
    controller.status_menu = object()
    controller.status_item = types.SimpleNamespace(button=lambda: button)
    controller.status_bar_icon = object()
    for name in (
        "dictation_status_menu_item",
        "memory_menu_item",
        "open_setup_menu_item",
        "settings_menu_item",
        "dictionary_menu_item",
        "login_menu_item",
        "update_available_menu_item",
        "check_updates_menu_item",
        "restart_menu_item",
        "quit_menu_item",
    ):
        setattr(controller, name, _FakeStatusMenuItem())
    controller.bridge = types.SimpleNamespace(
        handle_action=lambda _action, _payload: {"language": language},
        current_language=lambda: language,
    )
    return button


class _StoppedDaemonController:
    def __init__(self, _config_path, **_kwargs) -> None:
        self.is_running = False

    def start(self, **_kwargs) -> None:
        self.is_running = True

    def stop(self) -> None:
        self.is_running = False


def test_status_menu_shows_missing_setup_items_while_onboarding_incomplete(
    monkeypatch,
) -> None:
    monkeypatch.setattr(macos_app.login_item, "is_enabled", lambda: False)
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    button = _install_fake_status_menu(controller, "ja")
    controller.onboarding_flow.start(
        language_already_selected=True,
        hotkey_already_confirmed=True,
        report=macos_app.PermissionReport(
            microphone=True, accessibility=True, input_monitoring=False
        ),
    )
    controller._setup_permission_report = macos_app.PermissionReport(
        microphone=True, accessibility=True, input_monitoring=False
    )

    controller._update_status_menu()

    assert controller.onboarding_flow.current_step == "input_monitoring"
    assert controller.dictation_status_menu_item.title == "セットアップが必要です（入力監視）"
    assert controller.open_setup_menu_item.title == "セットアップを開く…"
    assert controller.open_setup_menu_item.hidden is False
    assert button.title == "⚠︎"


def test_status_menu_returns_to_running_after_permissions_granted(monkeypatch) -> None:
    monkeypatch.setattr(macos_app.login_item, "is_enabled", lambda: False)
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    button = _install_fake_status_menu(controller, "en")
    controller.web_ui = None
    controller.onboarding_flow.start(
        language_already_selected=True,
        hotkey_already_confirmed=True,
    )
    shown_routes: list[str] = []
    controller._show_onboarding_window_if_needed = lambda: shown_routes.append("onboarding")
    controller._restart_permission_timer = lambda: None
    controller._state_payload = lambda: {}

    def fake_start(report=None, *, success_message_key="voice_input_started_message"):
        controller.daemon_controller.start()
        controller._update_status_menu()

    controller._start_daemon_if_ready = fake_start

    controller._refresh_onboarding_permissions(
        macos_app.PermissionReport(microphone=False, accessibility=False, input_monitoring=False)
    )

    assert controller.dictation_status_menu_item.title == (
        "Setup required (Microphone, Accessibility, Input Monitoring)"
    )
    assert button.title == "⚠︎"

    controller._refresh_onboarding_permissions(
        macos_app.PermissionReport(microphone=True, accessibility=True, input_monitoring=True)
    )

    assert controller.onboarding_flow.is_complete
    assert shown_routes == ["onboarding"]
    assert controller.dictation_status_menu_item.title == "Voice input running"
    assert controller.open_setup_menu_item.hidden is True
    assert button.title == ""


def test_status_menu_plain_stopped_after_setup_complete(monkeypatch) -> None:
    monkeypatch.setattr(macos_app.login_item, "is_enabled", lambda: False)
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    button = _install_fake_status_menu(controller, "ja")
    controller.onboarding_flow.start(
        language_already_selected=True,
        hotkey_already_confirmed=True,
        report=macos_app.PermissionReport(
            microphone=True, accessibility=True, input_monitoring=True
        ),
    )
    controller._setup_permission_report = macos_app.PermissionReport(
        microphone=True, accessibility=True, input_monitoring=True
    )

    controller._update_status_menu()

    assert controller.dictation_status_menu_item.title == "音声入力 停止中"
    assert controller.open_setup_menu_item.hidden is True
    assert button.title == ""


def test_status_button_falls_back_to_text_without_logo(monkeypatch) -> None:
    monkeypatch.setattr(macos_app.login_item, "is_enabled", lambda: False)
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    button = _install_fake_status_menu(controller, "ja")
    controller.status_bar_icon = None
    controller.onboarding_flow.start(
        language_already_selected=True,
        hotkey_already_confirmed=True,
        report=macos_app.PermissionReport(
            microphone=True, accessibility=True, input_monitoring=False
        ),
    )
    controller._setup_permission_report = macos_app.PermissionReport(
        microphone=True, accessibility=True, input_monitoring=False
    )

    controller._update_status_menu()

    assert button.title == "Pt ⚠︎"


def test_status_bar_icon_is_packaged() -> None:
    from importlib import resources

    from ptarmigan_flow.app_icon import APP_ICON_RESOURCE_PACKAGE, STATUS_BAR_ICON_FILE

    icon = resources.files(APP_ICON_RESOURCE_PACKAGE).joinpath(STATUS_BAR_ICON_FILE)
    assert icon.read_bytes().startswith(b"\x89PNG")
    spec = (Path(__file__).resolve().parents[1] / "packaging/macos/PtarmiganFlow.spec").read_text(
        encoding="utf-8"
    )
    assert '(str(RESOURCES_SOURCE / "status-bar-icon.png"), "ptarmigan_flow/resources")' in spec


def test_status_bar_icon_is_a_template_image() -> None:
    class FakeImage:
        template = None
        size = None

        @classmethod
        def alloc(cls):
            return cls()

        def initWithData_(self, _data):  # noqa: N802
            return self

        def setSize_(self, size):  # noqa: N802
            self.size = size

        def setTemplate_(self, template):  # noqa: N802
            self.template = template

    class FakeData:
        @staticmethod
        def dataWithBytes_length_(data, _length):  # noqa: N802
            return data

    icon = macos_app._load_status_bar_icon(FakeImage, FakeData)

    assert icon.template is True
    assert icon.size == (18.0, 18.0)


def test_poll_daemon_status_does_not_query_login_item(monkeypatch) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    _install_fake_status_menu(controller, "en")
    controller.onboarding_flow.start(
        language_already_selected=True,
        hotkey_already_confirmed=True,
    )

    def fail_if_called() -> bool:
        raise AssertionError("login_item.is_enabled must not be polled")

    monkeypatch.setattr(macos_app.login_item, "is_enabled", fail_if_called)
    controller._reconcile_daemon_status = lambda: False

    for _ in range(3):
        controller.pollDaemonStatus_(None)

    assert controller.dictation_status_menu_item.title
    assert controller.login_menu_item.state is None


def test_menu_needs_update_refreshes_login_item_state(monkeypatch) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    _install_fake_status_menu(controller, "en")
    controller.onboarding_flow.start(
        language_already_selected=True,
        hotkey_already_confirmed=True,
    )
    enabled = {"value": True}
    queries: list[None] = []

    def is_enabled() -> bool:
        queries.append(None)
        return enabled["value"]

    monkeypatch.setattr(macos_app.login_item, "is_enabled", is_enabled)

    controller.menuNeedsUpdate_(None)

    assert len(queries) == 1
    assert controller.login_menu_item.state == 1

    enabled["value"] = False
    controller.menuNeedsUpdate_(None)

    assert len(queries) == 2
    assert controller.login_menu_item.state == 0


def test_open_setup_menu_item_routes_to_onboarding() -> None:
    source = _macos_app_source()
    build_status_item = source.split("def _build_status_item", maxsplit=1)[1].split(
        "@objc.python_method",
        maxsplit=1,
    )[0]

    assert 'strings["open_setup_menu"], "showSetup:"' in build_status_item
    assert "self.status_menu.setDelegate_(self)" in build_status_item
    assert "def showSetup_(self, _sender):" in source
    assert 'self._set_route("onboarding")' in source
    assert "def menuNeedsUpdate_(self, _menu):" in source


def test_web_ui_show_places_window_on_active_screen_and_activates() -> None:
    source = _web_ui_source()
    show_body = source.split("def show(self", maxsplit=1)[1]

    assert "self._move_to_active_screen()" in show_body
    assert "activateIgnoringOtherApps_(True)" in show_body
    assert "NSEvent.mouseLocation()" in source
    assert "NSScreen.screens()" in source
    assert "NSScreen.mainScreen()" in source
    assert "self.window.setFrameOrigin_(origin)" in source


def _fail(message: str) -> None:
    raise AssertionError(message)


def _update_result(
    current: str = "0.3.21",
    *,
    blocker: str | None = None,
    available: bool = True,
    error: str | None = None,
    asset_url: str = "https://x/a.zip",
) -> macos_app.app_updater.UpdateCheckResult:
    updater = macos_app.app_updater
    assets = ()
    if blocker != updater.INSTALL_BLOCK_NO_ASSET:
        assets = (updater.ReleaseAsset("PtarmiganFlow-macos-arm64.zip", asset_url, 1),)
    release = updater.ReleaseInfo(
        tag="v0.3.22",
        version="0.3.22",
        html_url="https://github.com/NAKAK10/ptarmigan-flow/releases/tag/v0.3.22",
        assets=assets,
    )
    if error is not None:
        return updater.UpdateCheckResult(current_version=current, error=error)
    return updater.UpdateCheckResult(
        current_version=current,
        release=release,
        asset=assets[0] if assets else None,
        update_available=available,
        install_blocker=blocker,
    )


def _updater_controller(monkeypatch, language: str = "ja"):
    monkeypatch.setattr(macos_app.login_item, "is_enabled", lambda: False)
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    _install_fake_status_menu(controller, language)
    controller.onboarding_flow.start(
        language_already_selected=True,
        hotkey_already_confirmed=True,
    )
    alerts: list[tuple[str, str, list[str]]] = []
    choices: list[int] = []

    def fake_alert(title, body, buttons):
        alerts.append((title, body, list(buttons)))
        return choices.pop(0) if choices else len(buttons) - 1

    controller._run_alert = fake_alert
    opened: list[str] = []
    controller._open_release_page = lambda result: opened.append(result.release_page_url)
    return captured, controller, alerts, choices, opened


class _RecordingThread:
    created: list[_RecordingThread] = []

    def __init__(self, target, args, daemon):
        self.target = target
        self.args = args
        self.daemon = daemon
        _RecordingThread.created.append(self)

    def start(self) -> None:
        pass


def _record_threads(monkeypatch) -> list[_RecordingThread]:
    _RecordingThread.created = []
    monkeypatch.setattr(macos_app.threading, "Thread", _RecordingThread)
    return _RecordingThread.created


@pytest.mark.parametrize("language", ["en", "ja", "zh"])
def test_memory_menu_renders_current_rss_units_failures_and_language(monkeypatch, language) -> None:
    controller = _capture_app_delegate(monkeypatch, _StoppedDaemonController)["delegate"]
    _install_fake_status_menu(controller, language)
    strings = macos_app.onboarding_strings.strings_for(language)

    controller._update_memory_menu()
    assert controller.memory_menu_item.title == strings["memory_measuring_menu"]
    assert controller.memory_menu_item.tooltip == strings["memory_tooltip"]
    assert "RSS" in strings["memory_tooltip"]
    assert "GPU" in strings["memory_tooltip"]
    assert "1,048,576" in strings["memory_tooltip"]

    for memory_bytes, value, unit in [
        (0, "0.0", "MiB"),
        (int(512.5 * 1024**2), "512.5", "MiB"),
        (2 * 1024**3, "2.0", "GiB"),
        (128 * 1024**2, "128.0", "MiB"),  # Current RSS can fall; never show peak RSS.
    ]:
        controller.applyMemorySample_({"bytes": memory_bytes})
        assert controller.memory_menu_item.title == strings["memory_value_menu"].format(
            value=value, unit=unit
        )

    controller.applyMemorySample_({"bytes": None})
    assert controller.memory_menu_item.title == strings["memory_unavailable_menu"]


def test_memory_sampler_runs_off_main_thread_and_only_dispatch_updates_ui(monkeypatch) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    _install_fake_status_menu(controller, "en")
    controller._update_memory_menu()
    initial = controller.memory_menu_item.title
    posted = threading.Event()
    observed = []

    def sample():
        observed.append(threading.current_thread() is threading.main_thread())
        return 256 * 1024**2

    def dispatch(selector, payload, wait):
        captured["main_thread_calls"].append((selector, payload, wait))
        posted.set()

    monkeypatch.setattr(macos_app, "sample_process_memory", sample)
    controller.performSelectorOnMainThread_withObject_waitUntilDone_ = dispatch

    controller._start_memory_sample()

    assert posted.wait(2)
    assert observed == [False]
    assert controller.memory_menu_item.title == initial
    assert controller._memory_sample_in_progress is True
    assert captured["main_thread_calls"] == [
        ("applyMemorySample:", {"bytes": 256 * 1024**2}, False)
    ]
    controller.applyMemorySample_(captured["main_thread_calls"][0][1])
    assert controller.memory_menu_item.title == "Memory usage: 256.0 MiB"
    assert controller._memory_sample_in_progress is False


def test_memory_sampling_reuses_status_timer_with_cadence_and_single_flight(monkeypatch) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    _install_fake_status_menu(controller, "en")
    workers = _record_threads(monkeypatch)
    now = [100.0]
    monkeypatch.setattr(macos_app.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(macos_app, "sample_process_memory", lambda: 1024**2)
    controller._start_daemon_status_timer()
    controller._start_daemon_status_timer()
    assert len(captured["timers"]) == 1
    timer = captured["timers"][0]
    assert timer.selector == "pollDaemonStatus:"
    assert timer.repeats is True

    controller.pollDaemonStatus_(timer)
    for _ in range(10):
        controller.pollDaemonStatus_(timer)
    now[0] = 110.0
    controller.pollDaemonStatus_(timer)
    assert len(workers) == 1
    assert workers[0].daemon is True
    workers[0].target(*workers[0].args)
    controller.pollDaemonStatus_(timer)
    assert len(workers) == 1  # Keep the guard until the main thread consumes the result.

    controller.applyMemorySample_(captured["main_thread_calls"].pop()[1])
    controller.pollDaemonStatus_(timer)
    assert len(workers) == 2
    workers[1].target(*workers[1].args)
    controller.applyMemorySample_(captured["main_thread_calls"].pop()[1])
    now[0] = 114.99
    controller.pollDaemonStatus_(timer)
    assert len(workers) == 2
    now[0] = 115.0
    controller.pollDaemonStatus_(timer)
    assert len(workers) == 3

    # Removing dictation monitors must leave the memory/status refresh running.
    controller._remove_hotkey_event_monitor()
    assert timer.invalidated is False


def test_opening_status_menu_only_renders_cached_memory(monkeypatch) -> None:
    controller = _capture_app_delegate(monkeypatch, _StoppedDaemonController)["delegate"]
    _install_fake_status_menu(controller, "en")
    monkeypatch.setattr(macos_app.login_item, "is_enabled", lambda: False)
    workers = _record_threads(monkeypatch)
    monkeypatch.setattr(macos_app, "sample_process_memory", lambda: _fail("main-thread sampling"))
    controller.applyMemorySample_({"bytes": 32 * 1024**2})

    controller.menuNeedsUpdate_(None)
    controller.bridge.current_language = lambda: "ja"
    controller.menuNeedsUpdate_(None)

    assert workers == []
    assert controller.memory_menu_item.title == "メモリ使用量: 32.0 MiB"
    assert controller.memory_menu_item.tooltip == controller._strings()["memory_tooltip"]


def test_memory_sampler_exception_shows_unavailable_and_retries_on_cadence(monkeypatch) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    _install_fake_status_menu(controller, "en")
    controller.applyMemorySample_({"bytes": 1024**3})
    workers = _record_threads(monkeypatch)
    now = [100.0]
    monkeypatch.setattr(macos_app.time, "monotonic", lambda: now[0])

    def fail():
        raise OSError("sample unavailable")

    monkeypatch.setattr(macos_app, "sample_process_memory", fail)
    controller._start_memory_sample()
    workers[0].target(*workers[0].args)
    controller.applyMemorySample_(captured["main_thread_calls"].pop()[1])
    assert controller.memory_menu_item.title == "Memory usage: Unavailable"
    controller._start_memory_sample()
    assert len(workers) == 1
    now[0] += 5
    controller._start_memory_sample()
    assert len(workers) == 2


def test_memory_worker_start_failure_is_unavailable_and_bounded(monkeypatch) -> None:
    controller = _capture_app_delegate(monkeypatch, _StoppedDaemonController)["delegate"]
    _install_fake_status_menu(controller, "en")
    controller.applyMemorySample_({"bytes": 1024**3})
    workers = _record_threads(monkeypatch)

    def fail_start(self):
        raise RuntimeError("cannot start worker")

    monkeypatch.setattr(_RecordingThread, "start", fail_start)
    for _ in range(10):
        controller._start_memory_sample()

    assert len(workers) == 1
    assert controller._memory_sample_in_progress is False
    assert controller.memory_menu_item.title == "Memory usage: Unavailable"


@pytest.mark.parametrize("result_already_queued", [False, True])
def test_memory_shutdown_stops_timer_and_ignores_late_results(monkeypatch, result_already_queued):
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    _install_fake_status_menu(controller, "en")
    controller.applyMemorySample_({"bytes": 64 * 1024**2})
    workers = _record_threads(monkeypatch)
    sampled = []
    monkeypatch.setattr(macos_app, "sample_process_memory", lambda: sampled.append(1) or None)
    controller._start_daemon_status_timer()
    timer = controller.daemon_status_timer
    controller._start_memory_sample()
    if result_already_queued:
        workers[0].target(*workers[0].args)
    initial = controller.memory_menu_item.title

    controller.applicationWillTerminate_(None)
    workers[0].target(*workers[0].args)
    controller.applyMemorySample_({"bytes": None})
    controller.pollDaemonStatus_(timer)
    controller._start_daemon_status_timer()

    assert controller.memory_menu_item.title == initial
    assert controller._memory_bytes == 64 * 1024**2
    assert timer.invalidated is True
    assert controller.daemon_status_timer is None
    assert len(workers) == 1
    assert len(captured["timers"]) == 1
    assert sampled == ([1] if result_already_queued else [])
    assert len(captured["main_thread_calls"]) == int(result_already_queued)


@pytest.mark.parametrize(
    "language, label", [("en", "Restart"), ("ja", "再起動"), ("zh", "重新启动")]
)
def test_status_menu_places_restart_directly_above_quit(monkeypatch, language, label) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    controller.bridge = types.SimpleNamespace(current_language=lambda: language)
    controller._update_status_menu = lambda: None
    controller._update_login_menu_state = lambda: None

    controller._build_status_item()

    items = captured["status_menu"].items
    assert [item.action for item in items] == [
        None,
        None,
        "showSetup:",
        None,
        "showSettings:",
        "showDictionaryEditor:",
        "toggleLoginAtStartup:",
        None,
        "installUpdate:",
        "checkForUpdates:",
        "restartApp:",
        "quit:",
    ]
    assert items[1] is controller.memory_menu_item
    assert items[1].enabled is False
    strings = macos_app.onboarding_strings.strings_for(language)
    assert items[1].title == strings["memory_measuring_menu"]
    assert items[1].tooltip == strings["memory_tooltip"]
    assert items[-2].title == label
    assert items[-2].target is controller
    assert items[-2].key == ""
    assert controller.update_available_menu_item.hidden is True


def test_restart_menu_label_refreshes_when_language_changes(monkeypatch) -> None:
    captured = _capture_app_delegate(monkeypatch, _StoppedDaemonController)
    controller = captured["delegate"]
    for language, label in [("en", "Restart"), ("ja", "再起動"), ("zh", "重新启动")]:
        _install_fake_status_menu(controller, language)
        controller._update_status_menu()
        assert controller.restart_menu_item.title == label


def test_update_menu_item_hidden_until_update_found(monkeypatch) -> None:
    _captured, controller, _alerts, _choices, _opened = _updater_controller(monkeypatch)

    controller._update_status_menu()

    assert controller.update_available_menu_item.hidden is True
    assert controller.check_updates_menu_item.title == "アップデートを確認…"

    # An installable update that is not prepared yet is shown greyed out.
    controller._update_result = _update_result()
    controller._update_status_menu()

    assert controller.update_available_menu_item.hidden is False
    assert controller.update_available_menu_item.title == "v0.3.22 を準備中…"
    assert controller.update_available_menu_item.action is None


def test_update_menu_item_hidden_for_dev_builds(monkeypatch) -> None:
    _captured, controller, _alerts, _choices, _opened = _updater_controller(monkeypatch)
    controller._update_result = _update_result("0.0.0-dev", blocker="dev_build")

    controller._update_status_menu()

    assert controller.update_available_menu_item.hidden is True


def test_update_progress_replaces_update_item_and_disables_it(monkeypatch) -> None:
    _captured, controller, _alerts, _choices, _opened = _updater_controller(monkeypatch, "en")
    controller._update_result = _update_result()
    controller._update_prepare_in_progress = True

    controller.applyUpdateEvent_({"kind": "progress", "percent": "42%"})

    assert controller.update_available_menu_item.title == "Preparing v0.3.22… 42%"
    assert controller.update_available_menu_item.action is None
    assert controller.update_available_menu_item.hidden is False


def test_startup_update_check_is_one_shot_for_frozen_release_builds(monkeypatch) -> None:
    captured, controller, _alerts, _choices, _opened = _updater_controller(monkeypatch)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    controller._current_app_version = lambda: "0.3.21"
    captured["timers"].clear()

    controller._schedule_startup_update_check()

    assert len(captured["timers"]) == 1
    timer = captured["timers"][0]
    assert timer.selector == "startupUpdateCheck:"
    assert timer.repeats is False
    assert timer.interval == macos_app._STARTUP_UPDATE_CHECK_DELAY_SECONDS


def test_startup_update_check_skipped_for_dev_and_unfrozen_builds(monkeypatch) -> None:
    captured, controller, _alerts, _choices, _opened = _updater_controller(monkeypatch)
    captured["timers"].clear()
    monkeypatch.delattr(sys, "frozen", raising=False)

    controller._schedule_startup_update_check()

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    controller._current_app_version = lambda: "0.0.0-dev"
    controller._schedule_startup_update_check()

    assert captured["timers"] == []


def test_app_launch_schedules_startup_update_check() -> None:
    source = _macos_app_source()
    launch_body = source.split("def applicationDidFinishLaunching_", maxsplit=1)[1].split(
        "def applicationWillTerminate_",
        maxsplit=1,
    )[0]

    assert "self._schedule_startup_update_check()" in launch_body


def test_update_check_runs_in_background_and_posts_to_main_thread(monkeypatch) -> None:
    _captured, controller, _alerts, _choices, _opened = _updater_controller(monkeypatch)
    posted: list[tuple[str, object]] = []
    controller.performSelectorOnMainThread_withObject_waitUntilDone_ = (
        lambda selector, payload, wait: posted.append((selector, payload))
    )
    result = _update_result()
    monkeypatch.setattr(
        macos_app.app_updater,
        "check_for_update",
        lambda version, **kwargs: result,
    )
    threads = _record_threads(monkeypatch)

    controller.checkForUpdates_(None)

    assert controller._update_check_in_progress is True
    assert controller.check_updates_menu_item.title == "アップデートを確認中…"
    # A second click while the check runs does not start another worker.
    controller.checkForUpdates_(None)
    assert len(threads) == 1
    assert threads[0].daemon is True
    assert posted == []

    threads[0].target(*threads[0].args)

    assert posted == [("applyUpdateCheckResult:", {"manual": True, "result": result})]


def test_manual_check_shows_up_to_date_and_error_dialogs(monkeypatch) -> None:
    _captured, controller, alerts, _choices, _opened = _updater_controller(monkeypatch, "en")

    controller.applyUpdateCheckResult_(
        {"manual": True, "result": _update_result("0.3.22", available=False)}
    )
    controller.applyUpdateCheckResult_({"manual": True, "result": _update_result(error="offline")})

    assert alerts[0][0] == "You're up to date"
    assert alerts[0][1] == "PtarmiganFlow 0.3.22 is the latest version."
    assert alerts[1][0] == "Couldn't check for updates"
    assert alerts[1][1] == "offline"
    assert controller.update_available_menu_item.hidden is True


_BUNDLE = Path("/Applications/PtarmiganFlow.app")


def _auto_update_controller(monkeypatch, language: str = "ja"):
    """Controller behaving like a frozen, writable release build."""
    captured, controller, alerts, choices, opened = _updater_controller(monkeypatch, language)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    controller._current_app_version = lambda: "0.3.21"
    controller._current_app_bundle = lambda: _BUNDLE
    monkeypatch.setattr(macos_app.app_updater, "bundle_location_is_writable", lambda _bundle: True)
    captured["timers"].clear()
    launched: list[tuple] = []

    def fake_launch(prepared_update, current_app, *, log_path, relaunch):
        launched.append((prepared_update, current_app, log_path, relaunch))

    monkeypatch.setattr(macos_app.app_updater, "launch_install_helper", fake_launch)
    return captured, controller, alerts, choices, opened, launched


def _prepared(tmp_path: Path, version: str = "0.3.22"):
    work_dir = tmp_path / "work"
    work_dir.mkdir(exist_ok=True)
    return macos_app.app_updater.PreparedUpdate(
        new_app=work_dir / "PtarmiganFlow.app", work_dir=work_dir, version=version
    )


def _set_prepared(controller, prepared) -> None:
    controller._update_result = _update_result()
    controller._update_bundle = _BUNDLE
    controller._update_prepared = prepared


def _recheck_timers(captured) -> list:
    return [timer for timer in captured["timers"] if timer.selector == "updateRecheck:"]


def test_installable_update_is_prepared_in_background_without_dialog(monkeypatch, tmp_path) -> None:
    captured, controller, alerts, _choices, opened, launched = _auto_update_controller(monkeypatch)
    threads = _record_threads(monkeypatch)
    posted: list[dict] = []
    controller.performSelectorOnMainThread_withObject_waitUntilDone_ = (
        lambda selector, payload, wait: posted.append(payload)
    )
    prepared = _prepared(tmp_path)

    def fake_prepare(result, bundle_path, *, progress, on_verify):
        assert bundle_path == _BUNDLE
        progress(50, 100)
        progress(50, 100)
        on_verify()
        return prepared

    monkeypatch.setattr(macos_app.app_updater, "prepare_update", fake_prepare)

    controller.applyUpdateCheckResult_({"manual": False, "result": _update_result()})

    assert alerts == []
    assert opened == []
    assert len(threads) == 1
    assert controller._update_prepare_in_progress is True
    assert controller.update_available_menu_item.title == "v0.3.22 を準備中…"
    assert controller.update_available_menu_item.action is None

    threads[0].target(*threads[0].args)

    assert [payload["kind"] for payload in posted] == ["progress", "progress", "prepared"]
    controller.applyUpdateEvent_(posted[0])
    assert controller.update_available_menu_item.title == "v0.3.22 を準備中… 50%"
    controller.applyUpdateEvent_(posted[1])
    assert controller.update_available_menu_item.title == "v0.3.22 を準備中…"
    controller.applyUpdateEvent_(posted[2])

    assert controller._update_prepared == prepared
    assert controller._update_prepare_in_progress is False
    assert controller.update_available_menu_item.title == "再起動して v0.3.22 に更新"
    assert controller.update_available_menu_item.action == "installUpdate:"
    # A startup/recheck preparation never interrupts with a dialog.
    assert alerts == []
    assert launched == []
    assert "terminated" not in captured
    assert _recheck_timers(captured) == []


def test_restart_to_update_launches_helper_with_relaunch_and_terminates_once(
    monkeypatch, tmp_path
) -> None:
    captured, controller, alerts, _choices, _opened, launched = _auto_update_controller(monkeypatch)
    prepared = _prepared(tmp_path)
    _set_prepared(controller, prepared)

    controller.installUpdate_(None)

    assert alerts == []
    assert launched == [(prepared, _BUNDLE, macos_app._UPDATE_LOG_PATH, True)]
    assert captured["terminated"] == [controller]

    # terminate_ triggers applicationWillTerminate_; the helper must not start twice.
    controller.applicationWillTerminate_(None)

    assert len(launched) == 1


def test_quit_with_prepared_update_installs_without_relaunch_exactly_once(
    monkeypatch, tmp_path
) -> None:
    captured, controller, _alerts, _choices, _opened, launched = _auto_update_controller(
        monkeypatch
    )
    prepared = _prepared(tmp_path)
    _set_prepared(controller, prepared)

    controller.quit_(None)
    controller.applicationWillTerminate_(None)
    controller.applicationWillTerminate_(None)

    assert captured["terminated"] == [controller]
    assert launched == [(prepared, _BUNDLE, macos_app._UPDATE_LOG_PATH, False)]


def test_quit_without_prepared_update_launches_nothing(monkeypatch) -> None:
    _captured, controller, _alerts, _choices, _opened, launched = _auto_update_controller(
        monkeypatch
    )
    controller._update_result = _update_result()

    controller.applicationWillTerminate_(None)

    assert launched == []


def test_normal_restart_skips_prepared_update_and_cleans_up_once(monkeypatch, tmp_path) -> None:
    captured, controller, alerts, _choices, _opened, launched = _auto_update_controller(monkeypatch)
    prepared = _prepared(tmp_path)
    _set_prepared(controller, prepared)
    calls = []
    monkeypatch.setattr(
        macos_app.app_relaunch, "relaunch_app", lambda: calls.append("relaunch") or True
    )
    cleanup = []
    controller._stop_permission_timer = lambda: cleanup.append("timer")
    controller._terminate_model_download_process = lambda: cleanup.append("download")
    controller._remove_hotkey_event_monitor = lambda: cleanup.append("hotkey")
    controller.daemon_controller.stop = lambda: cleanup.append("daemon")

    controller.restartApp_(None)
    controller.restartApp_(None)
    controller.applicationWillTerminate_(None)

    assert calls == ["relaunch"]
    assert captured["terminated"] == [controller]
    assert launched == []
    assert controller._update_prepared is prepared
    assert prepared.work_dir.exists()
    assert cleanup == ["timer", "download", "hotkey", "daemon"]
    assert controller._speech_cpp_cancel_event.is_set()
    assert controller._speech_cpp_terminated is True
    assert alerts == []


def test_restart_preparation_failure_keeps_app_running_and_can_retry(monkeypatch, tmp_path) -> None:
    captured, controller, alerts, _choices, _opened, launched = _auto_update_controller(
        monkeypatch, "en"
    )
    prepared = _prepared(tmp_path)
    _set_prepared(controller, prepared)
    controller.daemon_controller.start()
    monkeypatch.setattr(macos_app.app_relaunch, "relaunch_app", lambda: False)

    assert controller._restart_app() is False

    assert "terminated" not in captured
    assert controller.daemon_controller.is_running is True
    assert not controller._speech_cpp_cancel_event.is_set()
    assert controller._restart_scheduled is False
    assert controller._update_prepared is prepared
    assert prepared.work_dir.exists()
    assert launched == []
    assert alerts == [
        (
            "Error",
            "Could not restart app.\n\nPlease try Restart again. "
            "If it still fails, quit and reopen the app manually.",
            ["OK"],
        )
    ]

    monkeypatch.setattr(macos_app.app_relaunch, "relaunch_app", lambda: True)
    assert controller._restart_app() is True
    assert captured["terminated"] == [controller]


def test_normal_restart_does_not_spawn_during_update_exit(monkeypatch) -> None:
    captured, controller, alerts, _choices, _opened, _launched = _auto_update_controller(
        monkeypatch
    )
    controller._update_helper_launched = True
    monkeypatch.setattr(macos_app.app_relaunch, "relaunch_app", lambda: _fail("duplicate relaunch"))

    assert controller._restart_app() is False
    assert "terminated" not in captured
    assert alerts == []


def test_restart_helper_launch_failure_discards_download_and_keeps_running(
    monkeypatch, tmp_path
) -> None:
    captured, controller, alerts, _choices, _opened, _launched = _auto_update_controller(
        monkeypatch, "en"
    )
    prepared = _prepared(tmp_path)
    _set_prepared(controller, prepared)

    def failing_launch(*_args, **_kwargs):
        raise macos_app.app_updater.UpdateError("could not start the update helper: boom")

    monkeypatch.setattr(macos_app.app_updater, "launch_install_helper", failing_launch)

    controller.installUpdate_(None)

    assert not prepared.work_dir.exists()
    assert controller._update_prepared is None
    assert alerts[0][0] == "Update failed"
    assert "boom" in alerts[0][1]
    assert "terminated" not in captured
    assert len(_recheck_timers(captured)) == 1


def test_no_asset_schedules_one_recheck_and_never_opens_release_page(monkeypatch) -> None:
    captured, controller, alerts, _choices, opened, _launched = _auto_update_controller(monkeypatch)
    threads = _record_threads(monkeypatch)
    no_asset = _update_result(blocker="no_asset")

    controller.applyUpdateCheckResult_({"manual": False, "result": no_asset})
    controller.applyUpdateCheckResult_({"manual": False, "result": no_asset})

    timers = _recheck_timers(captured)
    assert len(timers) == 1
    assert timers[0].repeats is False
    assert timers[0].interval == macos_app.app_updater.UPDATE_RECHECK_DELAY_SECONDS
    assert threads == []
    assert controller.update_available_menu_item.title == "v0.3.22 を準備中…"
    assert controller.update_available_menu_item.action is None

    controller.installUpdate_(None)

    assert opened == []
    assert alerts == []

    # The recheck is a plain update check (GitHub API only).
    controller.updateRecheck_(timers[0])

    assert controller._update_recheck_timer is None
    assert len(threads) == 1
    assert threads[0].target == controller._check_updates_in_background
    assert threads[0].args == (False,)


def test_check_error_keeps_known_version_preparing_and_success_cancels_recheck(
    monkeypatch,
) -> None:
    captured, controller, alerts, _choices, opened, _launched = _auto_update_controller(monkeypatch)
    threads = _record_threads(monkeypatch)
    controller.applyUpdateCheckResult_(
        {"manual": False, "result": _update_result(blocker="no_asset")}
    )

    controller.applyUpdateCheckResult_({"manual": False, "result": _update_result(error="x")})

    assert controller.update_available_menu_item.title == "v0.3.22 を準備中…"
    timers = _recheck_timers(captured)
    assert len(timers) == 1

    controller.applyUpdateCheckResult_({"manual": False, "result": _update_result()})

    assert timers[0].invalidated is True
    assert controller._update_recheck_timer is None
    assert len(threads) == 1
    assert alerts == []
    assert opened == []


def test_missing_asset_and_api_failure_repeat_until_staging_can_start(monkeypatch) -> None:
    captured, controller, alerts, _choices, opened, launched = _auto_update_controller(
        monkeypatch, "en"
    )
    updater = macos_app.app_updater
    threads = _record_threads(monkeypatch)
    no_asset = _update_result(blocker=updater.INSTALL_BLOCK_NO_ASSET)
    installable = _update_result()
    results = iter((no_asset, _update_result(error="offline"), no_asset, installable))
    monkeypatch.setattr(updater, "check_for_update", lambda *_args, **_kwargs: next(results))
    controller.performSelectorOnMainThread_withObject_waitUntilDone_ = (
        lambda _selector, payload, _wait: controller.applyUpdateCheckResult_(payload)
    )

    controller._schedule_startup_update_check()
    controller.startupUpdateCheck_(captured["timers"][-1])

    for attempt in range(3):
        assert len(threads) == attempt + 1
        assert threads[attempt].target == controller._check_updates_in_background
        threads[attempt].target(*threads[attempt].args)
        assert controller.update_available_menu_item.title == "Preparing v0.3.22…"
        assert controller.update_available_menu_item.action is None
        assert len(_recheck_timers(captured)) == attempt + 1
        timer = _recheck_timers(captured)[-1]
        assert timer.interval == updater.UPDATE_RECHECK_DELAY_SECONDS == 300
        assert timer.repeats is False
        controller.updateRecheck_(timer)
        controller.updateRecheck_(timer)

    assert len(threads) == 4
    threads[-1].target(*threads[-1].args)
    assert len(threads) == 5
    assert threads[-1].target == controller._prepare_update_in_background
    assert threads[-1].args == (installable, _BUNDLE)
    assert threads[-1].daemon is True
    assert controller._update_recheck_timer is None
    assert len(_recheck_timers(captured)) == 3
    assert alerts == []
    assert opened == []
    assert launched == []


def test_staging_rechecks_release_after_download_and_verification_failures(
    monkeypatch, tmp_path
) -> None:
    captured, controller, alerts, _choices, opened, launched = _auto_update_controller(
        monkeypatch, "en"
    )
    updater = macos_app.app_updater
    threads = _record_threads(monkeypatch)
    initial = _update_result()
    refreshed = tuple(
        _update_result(asset_url=f"https://x/replacement-{attempt}.zip")
        for attempt in range(1, 5)
    )
    latest = _update_result(asset_url="https://x/verified.zip")
    rechecks = (_update_result(error="offline"), *refreshed, latest)
    results = iter(rechecks)
    prepared = _prepared(tmp_path)

    def fake_prepare(check_result, bundle, **_kwargs):
        assert bundle == _BUNDLE
        if check_result is initial:
            raise updater.UpdateError("download failed: asset no longer available")
        if check_result in refreshed:
            raise updater.VerificationError("verification failed: invalid signature")
        assert check_result is latest
        return prepared

    monkeypatch.setattr(updater, "prepare_update", fake_prepare)
    monkeypatch.setattr(updater, "check_for_update", lambda *_args, **_kwargs: next(results))
    callbacks = {
        "applyUpdateCheckResult:": controller.applyUpdateCheckResult_,
        "applyUpdateEvent:": controller.applyUpdateEvent_,
    }
    controller.performSelectorOnMainThread_withObject_waitUntilDone_ = (
        lambda selector, payload, _wait: callbacks[selector](payload)
    )
    controller.applyUpdateCheckResult_({"manual": False, "result": initial})
    assert len(threads) == 1
    assert threads[0].target == controller._prepare_update_in_background
    threads[0].target(*threads[0].args)

    for attempt, checked_result in enumerate(rechecks, start=1):
        assert controller._update_prepare_in_progress is False
        assert controller._update_prepared is None
        assert controller.update_available_menu_item.title == "Preparing v0.3.22…"
        assert controller.update_available_menu_item.action is None
        controller.installUpdate_(None)
        assert len(_recheck_timers(captured)) == attempt
        timer = _recheck_timers(captured)[-1]
        assert timer.interval == 300
        assert timer.repeats is False
        thread_count = len(threads)
        controller.updateRecheck_(timer)
        controller.updateRecheck_(timer)

        assert len(threads) == thread_count + 1
        check = threads[-1]
        assert check.target == controller._check_updates_in_background
        assert check.args == (False,)
        check.target(*check.args)
        if checked_result.error is not None:
            assert len(threads) == thread_count + 1
            continue

        assert len(threads) == thread_count + 2
        stage = threads[-1]
        assert stage.target == controller._prepare_update_in_background
        assert stage.args == (checked_result, _BUNDLE)
        assert stage.daemon is True
        assert controller._update_prepare_in_progress is True
        controller.checkForUpdates_(None)
        assert len(threads) == thread_count + 2
        stage.target(*stage.args)

    assert controller._update_prepared is prepared
    assert controller._update_recheck_timer is None
    assert len(_recheck_timers(captured)) == len(rechecks)
    assert controller.update_available_menu_item.title == "Restart to Update to v0.3.22"
    assert controller.update_available_menu_item.action == "installUpdate:"
    assert alerts == []
    assert opened == []
    assert launched == []


@pytest.mark.parametrize(
    ("bundle", "writable", "blocker"),
    [
        (_BUNDLE, False, "not_writable"),
        (Path("/private/var/AppTranslocation/PtarmiganFlow.app"), True, "translocated"),
        (None, True, "no_bundle"),
        (_BUNDLE, True, None),
    ],
)
def test_recheck_after_failed_staging_stops_when_current_or_blocked(
    monkeypatch, bundle, writable, blocker
) -> None:
    captured, controller, alerts, choices, opened, launched = _auto_update_controller(
        monkeypatch, "en"
    )
    updater = macos_app.app_updater
    threads = _record_threads(monkeypatch)
    result = _update_result()
    controller.applyUpdateCheckResult_({"manual": False, "result": result})
    assert len(threads) == 1
    controller.applyUpdateEvent_({"kind": "failed", "error": "offline"})
    timer = _recheck_timers(captured)[0]
    controller._current_app_bundle = lambda: bundle
    monkeypatch.setattr(updater, "bundle_location_is_writable", lambda _bundle: writable)
    monkeypatch.setattr(updater, "running_app_version", lambda _bundle: result.current_version)
    latest_release = result.release
    if blocker is None:
        latest_release = updater.ReleaseInfo("v0.3.21", "0.3.21", updater.RELEASES_PAGE_URL)
    check_for_update = updater.check_for_update
    monkeypatch.setattr(
        updater,
        "check_for_update",
        lambda *args, **kwargs: check_for_update(
            *args, arch="arm64", fetch=lambda: latest_release, **kwargs
        ),
    )
    controller.performSelectorOnMainThread_withObject_waitUntilDone_ = (
        lambda _selector, payload, _wait: controller.applyUpdateCheckResult_(payload)
    )

    controller.updateRecheck_(timer)
    assert len(threads) == 2
    check = threads[-1]
    assert check.target == controller._check_updates_in_background
    check.target(*check.args)

    assert len(threads) == 2
    assert len(_recheck_timers(captured)) == 1
    assert controller._update_recheck_timer is None
    assert alerts == []
    assert opened == []
    assert launched == []
    if blocker is None:
        assert controller._update_result is None
        assert controller.update_available_menu_item.hidden is True
        return

    assert controller._update_result.install_blocker == blocker
    assert controller.update_available_menu_item.action == "installUpdate:"

    choices.append(0)
    controller.installUpdate_(None)

    assert alerts[0][2] == ["Release Notes", "Later"]
    assert opened == [result.release_page_url]


@pytest.mark.parametrize("timer_kind", ["startup", "recheck"])
def test_update_timers_and_late_results_are_ignored_after_shutdown(
    monkeypatch, tmp_path, timer_kind
) -> None:
    captured, controller, alerts, _choices, opened, launched = _auto_update_controller(
        monkeypatch, "en"
    )
    threads = _record_threads(monkeypatch)
    controller._schedule_startup_update_check()
    startup_timer = captured["timers"][-1]
    if timer_kind == "startup":
        timer = startup_timer
        callback = controller.startupUpdateCheck_
    else:
        controller.startupUpdateCheck_(startup_timer)
        controller.applyUpdateCheckResult_({"manual": False, "result": _update_result(error="x")})
        timer = _recheck_timers(captured)[0]
        callback = controller.updateRecheck_
    thread_count = len(threads)

    controller.applicationWillTerminate_(None)

    assert timer.invalidated is True
    assert controller._update_startup_timer is None
    assert controller._update_recheck_timer is None
    callback(timer)
    controller.applyUpdateCheckResult_({"manual": True, "result": _update_result()})
    controller.applyUpdateEvent_({"kind": "failed", "error": "offline"})
    prepared = _prepared(tmp_path)
    controller.applyUpdateEvent_({"kind": "prepared", "prepared": prepared})

    assert len(threads) == thread_count
    assert controller._update_recheck_timer is None
    assert controller._update_prepared is None
    assert not prepared.work_dir.exists()
    assert alerts == []
    assert opened == []
    assert launched == []


def test_permanent_blocker_menu_item_offers_release_page(monkeypatch) -> None:
    captured, controller, alerts, choices, opened, _launched = _auto_update_controller(
        monkeypatch, "en"
    )
    threads = _record_threads(monkeypatch)
    result = _update_result(blocker="not_writable")

    controller.applyUpdateCheckResult_({"manual": False, "result": result})

    assert threads == []
    assert _recheck_timers(captured) == []
    assert controller.update_available_menu_item.title == "Update to v0.3.22…"
    assert controller.update_available_menu_item.action == "installUpdate:"

    choices.append(0)
    controller.installUpdate_(None)

    assert alerts[0][0] == "PtarmiganFlow 0.3.22 is available"
    assert alerts[0][2] == ["Release Notes", "Later"]
    assert opened == [result.release_page_url]


def test_dev_build_and_blocked_dialogs_only_offer_release_page(monkeypatch) -> None:
    _captured, controller, alerts, choices, opened = _updater_controller(monkeypatch, "en")
    controller._start_update_prepare = lambda *_args, **_kwargs: _fail("must not prepare")

    choices.append(0)
    controller._show_update_blocked(_update_result("0.0.0-dev", blocker="dev_build"))
    choices.append(1)
    controller._show_update_blocked(_update_result(blocker="no_asset"))

    assert alerts[0][0] == "Development build"
    assert alerts[0][2] == ["Release Notes", "OK"]
    assert "isn't ready yet" in alerts[1][1]
    assert alerts[1][2] == ["Release Notes", "Later"]
    assert len(opened) == 1


def test_manual_no_asset_check_explains_and_rechecks(monkeypatch) -> None:
    captured, controller, alerts, choices, opened, _launched = _auto_update_controller(
        monkeypatch, "en"
    )
    result = _update_result(blocker="no_asset")
    choices.append(0)

    controller.applyUpdateCheckResult_({"manual": True, "result": result})

    assert "isn't ready yet" in alerts[0][1]
    assert opened == [result.release_page_url]
    assert controller.update_available_menu_item.action is None
    assert len(_recheck_timers(captured)) == 1


def test_prepare_falls_back_to_release_page_when_location_not_writable(monkeypatch) -> None:
    _captured, controller, alerts, _choices, opened, _launched = _auto_update_controller(
        monkeypatch
    )
    monkeypatch.setattr(macos_app.app_updater, "bundle_location_is_writable", lambda _bundle: False)
    threads = _record_threads(monkeypatch)

    controller.applyUpdateCheckResult_({"manual": False, "result": _update_result()})

    assert threads == []
    assert controller._update_prepare_in_progress is False
    assert controller._update_result.install_blocker == "not_writable"
    assert controller.update_available_menu_item.title == "v0.3.22 に更新…"
    assert controller.update_available_menu_item.action == "installUpdate:"
    assert alerts == []
    assert opened == []


def test_manual_check_prepares_then_offers_restart(monkeypatch, tmp_path) -> None:
    captured, controller, alerts, choices, _opened, launched = _auto_update_controller(
        monkeypatch, "en"
    )
    threads = _record_threads(monkeypatch)
    prepared = _prepared(tmp_path)

    controller.applyUpdateCheckResult_({"manual": True, "result": _update_result()})

    assert alerts == []
    assert len(threads) == 1

    choices.append(1)
    controller.applyUpdateEvent_({"kind": "prepared", "prepared": prepared})

    assert alerts[0][0] == "PtarmiganFlow 0.3.22 is ready to install"
    assert alerts[0][2] == ["Restart to Update", "Later"]
    assert launched == []
    assert "terminated" not in captured


def test_manual_check_with_prepared_update_offers_restart_without_network(
    monkeypatch, tmp_path
) -> None:
    captured, controller, alerts, choices, _opened, launched = _auto_update_controller(monkeypatch)
    threads = _record_threads(monkeypatch)
    prepared = _prepared(tmp_path)
    _set_prepared(controller, prepared)

    choices.append(1)
    controller.checkForUpdates_(None)

    assert alerts[0][2] == ["再起動して更新", "あとで"]
    assert threads == []
    assert launched == []

    choices.append(0)
    controller.checkForUpdates_(None)

    assert launched == [(prepared, _BUNDLE, macos_app._UPDATE_LOG_PATH, True)]
    assert captured["terminated"] == [controller]


def test_newer_release_replaces_stale_prepared_update(monkeypatch, tmp_path) -> None:
    _captured, controller, _alerts, _choices, _opened, _launched = _auto_update_controller(
        monkeypatch
    )
    threads = _record_threads(monkeypatch)
    stale = _prepared(tmp_path, version="0.3.20")
    _set_prepared(controller, stale)

    controller.applyUpdateCheckResult_({"manual": False, "result": _update_result()})

    assert controller._update_prepared is None
    assert not stale.work_dir.exists()
    assert len(threads) == 1


def test_manual_prepare_failure_shows_reason_and_keeps_app_running(monkeypatch) -> None:
    captured, controller, alerts, _choices, _opened, _launched = _auto_update_controller(
        monkeypatch, "en"
    )
    _record_threads(monkeypatch)
    controller.applyUpdateCheckResult_({"manual": True, "result": _update_result()})

    controller.applyUpdateEvent_(
        {"kind": "failed", "error": "verification failed: x"}
    )

    assert controller._update_prepare_in_progress is False
    assert controller._update_progress is None
    assert alerts[0][0] == "Update failed"
    assert alerts[0][1].startswith("verification failed: x")
    assert "terminated" not in captured


def test_update_flow_never_queries_login_item(monkeypatch) -> None:
    _captured, controller, _alerts, _choices, _opened = _updater_controller(monkeypatch)

    def fail_if_called() -> bool:
        raise AssertionError("login_item.is_enabled must not be queried by the updater")

    monkeypatch.setattr(macos_app.login_item, "is_enabled", fail_if_called)

    controller.applyUpdateCheckResult_({"manual": False, "result": _update_result()})
    controller.applyUpdateEvent_({"kind": "progress", "percent": "1%"})


class _LLMRecordingDaemonController:
    def __init__(self, _config_path, **_kwargs) -> None:
        self.is_running = False
        self.overrides: list[bool | None] = []

    def start(self, *, llm_enabled_override: bool | None = None) -> None:
        self.overrides.append(llm_enabled_override)
        self.is_running = True

    def stop(self) -> None:
        self.is_running = False

    def notify_hotkey_press(self) -> None:
        pass

    def notify_hotkey_release(self) -> None:
        pass


def _llm_ask_controller(monkeypatch, mode: str, language: str = "ja"):
    captured = _capture_app_delegate(monkeypatch, _LLMRecordingDaemonController)
    controller = captured["delegate"]
    controller.web_ui = types.SimpleNamespace(push_event=lambda _event, _payload: None)
    llm_cfg = types.SimpleNamespace(mode=mode, model="qwen3")
    controller.bridge = types.SimpleNamespace(
        _load_config=lambda: types.SimpleNamespace(
            hotkey=types.SimpleNamespace(key="right_shift"),
            text=types.SimpleNamespace(llm_correction=llm_cfg),
        ),
        current_language=lambda: language,
        handle_action=lambda _action, _payload: {"language": language},
    )
    controller._configured_backend_is_available = lambda: True
    controller._configured_model_token = lambda: "moonshine/base"
    monkeypatch.setattr(macos_app.model_download, "is_model_downloaded", lambda _token: True)
    alerts: list[tuple[str, str, list[str]]] = []
    choices: list[int] = []

    def fake_alert(title, body, buttons):
        alerts.append((title, body, list(buttons)))
        return choices.pop(0)

    controller._run_alert = fake_alert
    return controller, llm_cfg, alerts, choices


def _granted_report():
    return macos_app.PermissionReport(
        microphone=True,
        accessibility=True,
        input_monitoring=True,
    )


def _restart_daemon(controller) -> None:
    controller._stop_daemon()
    controller._start_daemon_if_ready(_granted_report())


@pytest.mark.parametrize(
    "model_token", [macos_app.COHERE_NANO_MODEL_TOKEN, macos_app.KANARIA_MODEL_TOKEN]
)
def test_app_start_waits_for_explicit_download(monkeypatch, model_token) -> None:
    controller, _llm_cfg, alerts, _choices = _llm_ask_controller(monkeypatch, "never")
    controller._configured_model_token = lambda: model_token
    monkeypatch.setattr(macos_app.model_download, "is_model_downloaded", lambda _token: False)
    downloads = []
    controller._start_model_download = lambda *args: downloads.append(args)
    controller._push_daemon_state = lambda: None

    message = controller._start_daemon_if_ready(_granted_report())

    assert message == controller._strings()["selected_model_download_required_message"]
    assert downloads == []
    assert alerts == []
    assert not controller.daemon_controller.is_running


def test_llm_ask_mode_shows_alert_and_use_enables_llm(monkeypatch) -> None:
    controller, _llm_cfg, alerts, choices = _llm_ask_controller(monkeypatch, "ask")
    choices.append(0)

    assert controller._start_daemon_if_ready(_granted_report()) is None

    assert controller.daemon_controller.overrides == [True]
    assert alerts == [
        (
            "LLM補正を使いますか？",
            "設定が「毎回確認」になっています。この起動中に音声入力の結果を "
            "LLM（qwen3）で補正するか選んでください。",
            ["使う", "使わない"],
        )
    ]


def test_llm_ask_mode_dont_use_disables_llm_and_is_not_reprompted(monkeypatch) -> None:
    controller, _llm_cfg, alerts, choices = _llm_ask_controller(monkeypatch, "ask", "en")
    choices.append(1)

    controller._start_daemon_if_ready(_granted_report())
    _restart_daemon(controller)

    assert controller.daemon_controller.overrides == [False, False]
    assert len(alerts) == 1
    assert alerts[0][2] == ["Use", "Don't Use"]


def test_changing_to_agent_cli_asks_again_with_cloud_notice(monkeypatch) -> None:
    controller, llm_cfg, alerts, choices = _llm_ask_controller(monkeypatch, "ask", "en")
    llm_cfg.provider = "ollama"
    choices.extend([0, 1])
    controller._start_daemon_if_ready(_granted_report())

    llm_cfg.provider = "claude-code"
    _restart_daemon(controller)
    _restart_daemon(controller)

    assert controller.daemon_controller.overrides == [True, False, False]
    assert len(alerts) == 2
    assert "Claude Code CLI" in alerts[1][1]
    assert "may send transcripts and glossary terms to a cloud service" in alerts[1][1]
    assert "qwen3" not in alerts[1][1]


def test_llm_ask_answer_is_reused_across_daemon_restarts(monkeypatch) -> None:
    controller, _llm_cfg, alerts, choices = _llm_ask_controller(monkeypatch, "ask")
    choices.append(0)

    controller._start_daemon_if_ready(_granted_report())
    _restart_daemon(controller)
    _restart_daemon(controller)

    assert controller.daemon_controller.overrides == [True, True, True]
    assert len(alerts) == 1


def test_llm_always_and_never_modes_do_not_show_alert(monkeypatch) -> None:
    for mode in ("always", "never"):
        controller, _llm_cfg, alerts, _choices = _llm_ask_controller(monkeypatch, mode)

        controller._start_daemon_if_ready(_granted_report())

        assert controller.daemon_controller.overrides == [None]
        assert alerts == []


def test_llm_mode_change_away_from_ask_resets_remembered_answer(monkeypatch) -> None:
    controller, llm_cfg, alerts, choices = _llm_ask_controller(monkeypatch, "ask")
    choices.extend([0, 1])

    controller._start_daemon_if_ready(_granted_report())
    llm_cfg.mode = "always"
    _restart_daemon(controller)
    llm_cfg.mode = "ask"
    _restart_daemon(controller)

    assert controller.daemon_controller.overrides == [True, None, False]
    assert len(alerts) == 2


def test_llm_settings_save_with_other_mode_resets_remembered_answer(monkeypatch) -> None:
    controller, _llm_cfg, alerts, choices = _llm_ask_controller(monkeypatch, "ask")
    choices.extend([0, 1])

    controller._start_daemon_if_ready(_granted_report())
    # Settings saved away from ask and back while the daemon keeps running.
    controller._llm_ask_memory.observe_mode("never")
    controller._llm_ask_memory.observe_mode("ask")
    _restart_daemon(controller)

    assert controller.daemon_controller.overrides == [True, False]
    assert len(alerts) == 2


def test_llm_ask_reentrant_start_during_alert_does_not_prompt_twice(monkeypatch) -> None:
    controller, _llm_cfg, alerts, _choices = _llm_ask_controller(monkeypatch, "ask")
    nested_results: list[object] = []

    def reentrant_alert(title, body, buttons):
        alerts.append((title, body, list(buttons)))
        nested_results.append(controller._start_daemon_if_ready(_granted_report()))
        return 0

    controller._run_alert = reentrant_alert

    controller._start_daemon_if_ready(_granted_report())

    assert nested_results == [None]
    assert len(alerts) == 1
    assert controller.daemon_controller.overrides == [True]


def test_macos_app_wires_llm_mode_saved_to_ask_memory() -> None:
    source = _macos_app_source()

    assert "llm_mode_saved=self._llm_ask_memory.observe_mode," in source


def _speech_cpp_controller(monkeypatch):
    controller = _capture_app_delegate(monkeypatch, _StoppedDaemonController)["delegate"]
    events, workers, posted = [], [], []

    class Worker:
        def __init__(self, *, target, args, daemon):
            assert daemon
            self.target, self.args = target, args

        def start(self):
            workers.append(self)

    monkeypatch.setattr(macos_app.threading, "Thread", Worker)
    monkeypatch.delenv("PTARMIGAN_FLOW_SPEECH_CPP_PATH", raising=False)
    controller._push_event = lambda event, payload: events.append((event, payload))
    controller.performSelectorOnMainThread_withObject_waitUntilDone_ = (
        lambda selector, payload, wait: posted.append((selector, payload, wait))
    )
    controller._speech_cpp_status = {
        "status": "missing",
        "install_allowed": True,
        "operation_id": 0,
    }
    controller._speech_cpp_checked_at = macos_app.time.monotonic()
    return controller, workers, events, posted


def test_speech_cpp_install_is_background_bounded_and_progress_is_separate(monkeypatch):
    controller, workers, events, posted = _speech_cpp_controller(monkeypatch)
    installs = []

    def install(progress, cancel):
        installs.append(cancel)
        progress({"status": "downloading", "downloaded_bytes": 3, "total_bytes": 10})
        progress({"status": "verifying"})
        progress({"status": "installing"})
        progress({"status": "complete"})
        return Path("/managed/speech")

    monkeypatch.setattr(macos_app, "_install_managed_speech_cpp", install)
    response = controller._start_speech_cpp_install()
    assert response["started"] and not installs and len(workers) == 1
    assert controller._start_speech_cpp_install()["errors"] == ["busy"]
    assert controller._cached_speech_cpp_status()["status"] == "installing"
    assert len(workers) == 1
    workers[0].target(*workers[0].args)
    assert installs == [controller._speech_cpp_cancel_event]
    assert len(posted) == 4  # three stages plus the post-install probe, never callback complete
    for selector, payload, wait in posted:
        assert selector == "applySpeechCppStatus:" and wait is False
        controller.applySpeechCppStatus_(payload)
    assert [payload["phase"] for _, payload in events[:-1]] == [
        "downloading",
        "verifying",
        "installing",
    ]
    assert events[0][1]["downloaded_bytes"] == 3
    assert all(event == "speechCppStatus" for event, _ in events)
    # Installation alone cannot claim success when selected runtime discovery still fails.
    assert controller._speech_cpp_status["status"] == "failed"
    assert "not found" in controller._speech_cpp_status["message"]
    assert not controller._speech_cpp_busy


def test_speech_cpp_failure_retry_and_stale_results(monkeypatch):
    controller, workers, events, posted = _speech_cpp_controller(monkeypatch)

    def failure(*_args):
        raise RuntimeError("Disk full")

    monkeypatch.setattr(macos_app, "_install_managed_speech_cpp", failure)
    controller._start_speech_cpp_install()
    workers[0].target(*workers[0].args)
    controller.applySpeechCppStatus_(posted[-1][1])
    failed = dict(controller._speech_cpp_status)
    assert failed["status"] == "failed" and failed["message"] == "Disk full"
    assert failed["install_allowed"]
    controller._start_speech_cpp_install()
    assert len(workers) == 2
    controller.applySpeechCppStatus_(posted[-1][1])
    assert controller._speech_cpp_status["status"] == "installing"
    assert len(events) == 1
    operation_id = controller._speech_cpp_operation_id
    controller.applySpeechCppStatus_(
        {
            "operation_id": operation_id,
            "finished": True,
            "status": {"status": "available", "install_allowed": False},
        }
    )
    controller.applySpeechCppStatus_(
        {
            "operation_id": operation_id,
            "status": {"status": "installing"},
        }
    )
    assert controller._speech_cpp_status["status"] == "available"


def test_speech_cpp_status_checks_are_cached_background_and_invalidate_old_snapshots(monkeypatch):
    controller, workers, events, posted = _speech_cpp_controller(monkeypatch)
    assert controller._cached_speech_cpp_status()["status"] == "missing"
    assert not workers
    controller._speech_cpp_checked_at = 0
    assert controller._cached_speech_cpp_status()["status"] == "checking"
    controller._cached_speech_cpp_status()
    assert len(workers) == 1
    workers[0].target(*workers[0].args)
    controller.applySpeechCppStatus_(posted[-1][1])
    assert not controller._speech_cpp_busy
    assert controller._cached_speech_cpp_status()["status"] == "missing"
    assert len(workers) == 1
    assert len(events) == 1


def test_speech_cpp_termination_cancels_worker_and_ignores_late_events(monkeypatch):
    controller, workers, events, posted = _speech_cpp_controller(monkeypatch)
    controller._start_speech_cpp_install()
    operation_id = controller._speech_cpp_operation_id
    controller._cancel_speech_cpp_work()
    assert controller._speech_cpp_cancel_event.is_set()
    controller.applySpeechCppStatus_(
        {
            "operation_id": operation_id,
            "finished": True,
            "recover": True,
            "status": {"status": "available"},
        }
    )
    assert not events
    controller._cached_speech_cpp_status()
    assert len(workers) == 1


def test_speech_cpp_install_disallowed_for_unsupported_or_explicit_override(monkeypatch):
    controller, workers, _, _ = _speech_cpp_controller(monkeypatch)
    for status in ("unsupported", "override_invalid", "available"):
        controller._speech_cpp_status = {"status": status, "install_allowed": False}
        assert not controller._start_speech_cpp_install()["started"]
    assert not workers
    # Environment changes after a UI snapshot are checked again before starting.
    controller._speech_cpp_status = {"status": "missing", "install_allowed": True}
    monkeypatch.setenv("PTARMIGAN_FLOW_SPEECH_CPP_PATH", "/invalid")
    response = controller._start_speech_cpp_install()
    assert response["errors"] == ["override"]
    assert workers[0].args[1] is False  # background status refresh, no installation


def test_speech_cpp_completion_only_recovers_current_saved_haas_config(monkeypatch):
    controller, _, _, _ = _speech_cpp_controller(monkeypatch)
    starts = []
    saved_model = "moonshine:tiny"
    controller._configured_model_token = lambda: saved_model
    controller._start_daemon_if_ready = lambda: starts.append(saved_model)
    for model, status, expected in (
        ("moonshine:tiny", "available", 0),
        ("haas:sakasegawa/Haas-ja-v1.0-GGUF", "override_invalid", 0),
        ("haas:sakasegawa/Haas-ja-v1.0-GGUF", "available", 1),
    ):
        saved_model = model
        controller._speech_cpp_busy = True
        controller._speech_cpp_operation_id += 1
        controller.applySpeechCppStatus_(
            {
                "operation_id": controller._speech_cpp_operation_id,
                "finished": True,
                "recover": True,
                "status": {"status": status},
            }
        )
        assert len(starts) == expected


def test_speech_cpp_recovery_uses_normal_permission_and_model_checks(monkeypatch):
    controller, _, _, _ = _speech_cpp_controller(monkeypatch)
    errors, downloads = [], []
    controller._push_daemon_error = errors.append
    controller._push_daemon_state = lambda: None
    controller._configured_model_token = lambda: "haas:sakasegawa/Haas-ja-v1.0-GGUF"
    controller._configured_backend_is_available = lambda: True
    controller._start_model_download = lambda *args: downloads.append(args)
    controller._last_permission_report = macos_app.PermissionReport(False, True, True)
    controller._start_daemon_if_ready()
    assert errors and not downloads
    controller._last_permission_report = macos_app.PermissionReport(True, True, True)
    monkeypatch.setattr(macos_app.model_download, "is_model_downloaded", lambda _: False)
    controller._start_daemon_if_ready()
    assert len(downloads) == 1
    assert not controller.daemon_controller.is_running


def test_speech_cpp_success_reprobes_selected_runtime_and_recovers_through_normal_start(
    monkeypatch,
):
    controller, workers, events, posted = _speech_cpp_controller(monkeypatch)
    effects = []
    monkeypatch.setattr(
        macos_app,
        "_install_managed_speech_cpp",
        lambda progress, cancel: effects.append("install"),
    )

    def probe(cancel):
        effects.append("probe")
        assert cancel is controller._speech_cpp_cancel_event
        return {
            "status": "available",
            "version": "0.10.1",
            "source": "managed",
            "install_allowed": False,
        }

    monkeypatch.setattr(macos_app, "_speech_cpp_runtime_status", probe)
    controller._configured_model_token = lambda: "haas:sakasegawa/Haas-ja-v1.0-GGUF"
    controller._start_daemon_if_ready = lambda: effects.append("normal start")
    controller._start_speech_cpp_install()
    workers[0].target(*workers[0].args)
    assert effects == ["install", "probe"]
    controller.applySpeechCppStatus_(posted[-1][1])
    assert effects == ["install", "probe", "normal start"]
    assert events[-1][1]["status"] == "available"


def test_speech_cpp_cancelled_install_does_not_probe_or_deliver_success(monkeypatch):
    controller, workers, events, posted = _speech_cpp_controller(monkeypatch)

    def install(progress, cancel):
        controller._cancel_speech_cpp_work()
        assert cancel.is_set()
        progress({"status": "complete"})

    def forbidden_probe(_cancel):
        raise AssertionError("Cancelled install must not run another probe")

    monkeypatch.setattr(macos_app, "_install_managed_speech_cpp", install)
    monkeypatch.setattr(macos_app, "_speech_cpp_runtime_status", forbidden_probe)
    controller._start_speech_cpp_install()
    workers[0].target(*workers[0].args)
    assert not events and not posted
