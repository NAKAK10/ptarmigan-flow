from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from ptarmigan_flow.config import (
    AppConfig,
    LLMCorrectionMode,
    OutputMode,
    load_config,
    write_config,
)
from ptarmigan_flow.corrections_editor_model import CorrectionsEditorModel
from ptarmigan_flow.onboarding_flow import OnboardingFlow
from ptarmigan_flow.permissions import PermissionReport
from ptarmigan_flow.stt.model_catalog import CatalogEntry, verified_model_entries
from ptarmigan_flow.web_bridge import BridgeDependencies, WebBridgeDispatcher, handle_action


def test_ns_to_py_converts_foundation_collections_recursively() -> None:
    Foundation = pytest.importorskip("Foundation")
    from ptarmigan_flow import web_ui

    assert hasattr(web_ui, "_ns_to_py")
    body = Foundation.NSDictionary.dictionaryWithDictionary_(
        {
            "id": "message-1",
            "payload": Foundation.NSDictionary.dictionaryWithDictionary_(
                {
                    "items": Foundation.NSArray.arrayWithArray_(
                        [
                            Foundation.NSDictionary.dictionaryWithDictionary_({"name": "tiny"}),
                            "plain",
                        ]
                    )
                }
            ),
        }
    )

    converted = web_ui._ns_to_py(body)

    assert converted == {
        "id": "message-1",
        "payload": {"items": [{"name": "tiny"}, "plain"]},
    }
    assert type(converted) is dict
    assert type(converted["payload"]) is dict
    assert type(converted["payload"]["items"]) is list
    assert type(converted["payload"]["items"][0]) is dict


@dataclass(frozen=True)
class _DaemonState:
    running: bool = False


def _entry(token: str = "moonshine:tiny") -> CatalogEntry:
    backend, _, _model_id = token.partition(":")
    return CatalogEntry(
        token=token,
        backend=backend,
        label=f"Label {token}",
        description=f"Description {token}",
        verified=True,
        source="preset",
    )


def _write_config(path: Path, *, language: str = "ja", model: str = "moonshine:tiny") -> None:
    config = AppConfig()
    config.language = language
    config.stt.model = model
    config.hotkey.key = "left_cmd"
    config.output.mode = OutputMode.CLIPBOARD_PASTE
    config.text.llm_correction.mode = LLMCorrectionMode.ALWAYS
    config.text.llm_correction.provider = "ollama"
    config.text.llm_correction.model = "qwen-test"
    config.text.llm_correction.base_url = "http://localhost:11434"
    write_config(path, config)


def _dispatcher(
    tmp_path: Path,
    *,
    permissions: PermissionReport | None = None,
    daemon: _DaemonState = _DaemonState(),
    models: list[CatalogEntry] | None = None,
    downloaded: set[str] | None = None,
) -> WebBridgeDispatcher:
    config_path = tmp_path / "config.toml"
    if not config_path.exists():
        _write_config(config_path)
    dictionary_path = tmp_path / "dictionary.toml"
    if not dictionary_path.exists():
        CorrectionsEditorModel(
            exact={"Ptarmigan": ["ptarmigan"]},
            regex={"email": [r"e-?mail"]},
        ).save(dictionary_path)
    model_entries = models if models is not None else [_entry("moonshine:tiny")]
    downloaded_tokens = downloaded if downloaded is not None else {"moonshine:tiny"}

    deps = BridgeDependencies(
        config_path=lambda: config_path,
        check_permissions=lambda: (
            permissions
            or PermissionReport(microphone=True, accessibility=False, input_monitoring=False)
        ),
        available_model_entries=lambda: model_entries,
        is_model_downloaded=lambda token: token in downloaded_tokens,
        resolve_dictionary_path=lambda: dictionary_path,
        login_is_enabled=lambda: True,
        daemon_is_running=lambda: daemon.running,
    )
    flow = OnboardingFlow()
    flow.choose_language("ja")
    return WebBridgeDispatcher(deps=deps, onboarding_flow=flow)


def test_get_state_returns_web_ui_snapshot_with_localized_strings_and_download_state(
    tmp_path: Path,
) -> None:
    dispatcher = _dispatcher(
        tmp_path,
        permissions=PermissionReport(
            microphone=True,
            accessibility=False,
            input_monitoring=True,
        ),
        daemon=_DaemonState(running=True),
        models=[_entry("moonshine:tiny"), _entry("granite:ibm/test")],
        downloaded={"moonshine:tiny"},
    )

    state = dispatcher.handle_action("getState", {})

    assert state["language"] == "ja"
    assert state["onboarding_step"] == "hotkey"
    assert state["permissions"] == {
        "microphone": True,
        "accessibility": False,
        "input_monitoring": True,
    }
    assert state["model"] == "moonshine:tiny"
    assert state["settings"]["language"] == "ja"
    assert state["settings"]["transcript_mode"] == "intended"
    assert state["settings"]["hotkey"] == "left_cmd"
    assert state["settings"]["output_mode"] == "clipboard_paste"
    assert state["settings"]["recording_start_sound"] is False
    assert state["settings"]["recording_start_sound_volume"] == 0.4
    assert state["settings"]["llm_correction"] == {
        "mode": "always",
        "provider": "ollama",
        "model": "qwen-test",
        "base_url": "http://localhost:11434",
        "cli_model": "",
        "cli_timeout_seconds": 30.0,
        "readable_format": "off",
        "glossary": [],
    }
    assert state["models"] == [
        {
            "token": "moonshine:tiny",
            "backend": "moonshine",
            "label": "Label moonshine:tiny",
            "description": "Description moonshine:tiny",
            "downloaded": True,
        },
        {
            "token": "granite:ibm/test",
            "backend": "granite",
            "label": "Label granite:ibm/test",
            "description": "Description granite:ibm/test",
            "downloaded": False,
        },
    ]
    assert state["dictionary"] == {
        "exact": {"Ptarmigan": ["ptarmigan"]},
        "regex": {"email": [r"e-?mail"]},
    }
    assert state["login_enabled"] is True
    assert state["daemon_running"] is True
    assert state["strings"]["settings_window_title"] == "設定"


def test_get_state_reuses_cached_login_status_for_native_pushes(tmp_path: Path) -> None:
    dispatcher = _dispatcher(tmp_path)
    queries: list[None] = []

    def login_is_enabled() -> bool:
        queries.append(None)
        return True

    dispatcher.deps.login_is_enabled = login_is_enabled

    assert dispatcher.handle_action("getState", {"cached_login": True})["login_enabled"] is True
    for _ in range(3):
        state = dispatcher.handle_action("getState", {"cached_login": True})
        assert state["login_enabled"] is True
    assert len(queries) == 1

    dispatcher.handle_action("getState", {})
    assert len(queries) == 2


def test_current_language_reads_config_without_building_full_state(tmp_path: Path) -> None:
    dispatcher = _dispatcher(tmp_path)

    def fail_if_called() -> bool:
        raise AssertionError("login status must not be queried")

    dispatcher.deps.login_is_enabled = fail_if_called

    assert dispatcher.current_language() == "ja"


def test_get_state_setup_required_true_when_onboarding_incomplete(tmp_path: Path) -> None:
    dispatcher = _dispatcher(tmp_path)
    dispatcher.deps.language_was_selected = lambda: True
    dispatcher.deps.hotkey_was_confirmed = lambda: False

    state = dispatcher.handle_action("getState", {})

    assert state["setup_required"] is True


def test_get_state_setup_required_false_when_onboarding_complete(tmp_path: Path) -> None:
    dispatcher = _dispatcher(
        tmp_path,
        permissions=PermissionReport(microphone=True, accessibility=True, input_monitoring=True),
    )
    dispatcher.deps.language_was_selected = lambda: True
    dispatcher.deps.hotkey_was_confirmed = lambda: True

    state = dispatcher.handle_action("getState", {})

    assert state["setup_required"] is False


def test_get_state_setup_required_true_when_permission_missing(tmp_path: Path) -> None:
    report = PermissionReport(microphone=True, accessibility=True, input_monitoring=False)
    dispatcher = _dispatcher(tmp_path, permissions=report)
    dispatcher.deps.language_was_selected = lambda: True
    dispatcher.deps.hotkey_was_confirmed = lambda: True
    flow = OnboardingFlow()
    flow.start(report, language_already_selected=True, hotkey_already_confirmed=True)
    dispatcher.set_onboarding_flow(flow)

    state = dispatcher.handle_action("getState", {})

    assert state["setup_required"] is True
    assert state["onboarding_step"] == "input_monitoring"


def test_get_state_rewinds_done_flow_to_revoked_permission(tmp_path: Path) -> None:
    # Onboarding finished earlier, then a permission was revoked: the flow must
    # not stay at "done", or the onboarding page would render the done card.
    granted = PermissionReport(microphone=True, accessibility=True, input_monitoring=True)
    flow = OnboardingFlow()
    flow.start(granted, language_already_selected=True, hotkey_already_confirmed=True)
    assert flow.current_step == "done"
    dispatcher = _dispatcher(
        tmp_path,
        permissions=PermissionReport(
            microphone=True,
            accessibility=False,
            input_monitoring=False,
        ),
    )
    dispatcher.deps.language_was_selected = lambda: True
    dispatcher.deps.hotkey_was_confirmed = lambda: True
    dispatcher.set_onboarding_flow(flow)

    state = dispatcher.handle_action("getState", {})

    assert state["setup_required"] is True
    assert state["onboarding_step"] == "accessibility"


def test_get_state_setup_required_true_when_state_file_missing(tmp_path: Path) -> None:
    # Neither flag was ever recorded (state file absent), which must also
    # count as "setup required" -- not just an explicit False on one flag.
    dispatcher = _dispatcher(tmp_path)
    dispatcher.deps.language_was_selected = lambda: False
    dispatcher.deps.hotkey_was_confirmed = lambda: False

    state = dispatcher.handle_action("getState", {})

    assert state["setup_required"] is True


def test_begin_hotkey_capture_calls_deps_callback(tmp_path: Path) -> None:
    calls: list[bool] = []
    dispatcher = _dispatcher(tmp_path)
    dispatcher.deps.set_hotkey_capture_active = lambda active: calls.append(active)

    result = dispatcher.handle_action("beginHotkeyCapture", {})

    assert result == {"capturing": True}
    assert calls == [True]


def test_end_hotkey_capture_calls_deps_callback(tmp_path: Path) -> None:
    calls: list[bool] = []
    dispatcher = _dispatcher(tmp_path)
    dispatcher.deps.set_hotkey_capture_active = lambda active: calls.append(active)

    result = dispatcher.handle_action("endHotkeyCapture", {})

    assert result == {"capturing": False}
    assert calls == [False]


def test_choose_language_writes_config_marks_persistence_and_advances_flow(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, language="en")
    marks: list[str] = []
    deps = BridgeDependencies(
        config_path=lambda: config_path,
        mark_language_selected=lambda: marks.append("selected"),
        available_model_entries=lambda: [_entry()],
    )
    dispatcher = WebBridgeDispatcher(deps=deps, onboarding_flow=OnboardingFlow())

    result = dispatcher.handle_action("chooseLanguage", {"code": "zh"})

    assert result["language"] == "zh"
    assert result["onboarding_step"] == "hotkey"
    assert marks == ["selected"]
    assert load_config(config_path).language == "zh"
    assert result["strings"]["settings_window_title"] == "设置"


def test_confirm_hotkey_writes_config_marks_persistence_and_advances_flow(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, language="ja")
    marks: list[str] = []
    flow = OnboardingFlow()
    flow.choose_language("ja")
    deps = BridgeDependencies(
        config_path=lambda: config_path,
        mark_hotkey_confirmed=lambda: marks.append("confirmed"),
        available_model_entries=lambda: [_entry()],
    )
    dispatcher = WebBridgeDispatcher(deps=deps, onboarding_flow=flow)

    result = dispatcher.handle_action("confirmHotkey", {"hotkey": "right_shift"})

    assert result == {"hotkey": "right_shift", "onboarding_step": "microphone"}
    assert marks == ["confirmed"]
    assert load_config(config_path).hotkey.key == "right_shift"
    assert flow.selected_hotkey == "right_shift"


def test_confirm_hotkey_rejects_invalid_key_without_writing(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, language="ja")
    marks: list[str] = []
    flow = OnboardingFlow()
    flow.choose_language("ja")
    deps = BridgeDependencies(
        config_path=lambda: config_path,
        mark_hotkey_confirmed=lambda: marks.append("confirmed"),
        available_model_entries=lambda: [_entry()],
    )
    dispatcher = WebBridgeDispatcher(deps=deps, onboarding_flow=flow)

    result = dispatcher.handle_action("confirmHotkey", {"hotkey": "shift_right"})

    assert result == {"saved": False, "errors": ["hotkey"]}
    assert marks == []
    assert load_config(config_path).hotkey.key == "left_cmd"
    assert flow.current_step == "hotkey"


def test_save_settings_updates_core_fields_and_llm_correction(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, model="moonshine:tiny")
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=lambda: [_entry("granite:ibm/test")],
        ),
    )

    result = dispatcher.handle_action(
        "saveSettings",
        {
            "model": "granite:ibm/test",
            "language": "en",
            "hotkey": "right_shift",
            "output_mode": "direct_typing",
            "recording_start_sound": True,
            "recording_start_sound_volume": 0.65,
            "llm_correction": {
                "mode": "ask",
                "provider": "lmstudio",
                "model": "qwen3",
                "base_url": "http://localhost:1234",
            },
        },
    )

    config = load_config(config_path)
    assert result["saved"] is True
    assert config.stt.model == "granite:ibm/test"
    assert config.language == "en"
    assert config.hotkey.key == "right_shift"
    assert config.output.mode == OutputMode.DIRECT_TYPING
    assert config.audio.recording_start_sound is True
    assert config.audio.recording_start_sound_volume == 0.65
    assert config.text.llm_correction.mode == LLMCorrectionMode.ASK
    assert config.text.llm_correction.provider == "lmstudio"
    assert config.text.llm_correction.model == "qwen3"
    assert config.text.llm_correction.base_url == "http://localhost:1234"

    payload = dispatcher.handle_action("getState", {})["settings"]
    assert payload.pop("recording_start_sound") is True
    assert payload.pop("recording_start_sound_volume") == 0.65
    result = dispatcher.handle_action("saveSettings", payload)
    assert result["settings"]["recording_start_sound"] is True
    assert result["settings"]["recording_start_sound_volume"] == 0.65

    payload["recording_start_sound"] = "false"
    assert dispatcher.handle_action("saveSettings", payload) == {
        "saved": False,
        "errors": ["recording_start_sound"],
    }
    payload["recording_start_sound"] = False
    assert dispatcher.handle_action("saveSettings", payload)["saved"] is True
    assert load_config(config_path).audio.recording_start_sound is False
    assert load_config(config_path).audio.recording_start_sound_volume == 0.65

    for volume in (0, 1):
        payload["recording_start_sound_volume"] = volume
        result = dispatcher.handle_action("saveSettings", payload)
        assert result["saved"] is True
        assert result["settings"]["recording_start_sound_volume"] == volume
        assert load_config(config_path).audio.recording_start_sound_volume == volume


def test_save_settings_validates_round_trips_and_preserves_haas_transcript_mode(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, model="moonshine:tiny")
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=lambda: [_entry("moonshine:tiny")],
        ),
    )
    payload = dispatcher.handle_action("getState", {})["settings"]
    assert payload["transcript_mode"] == "intended"

    payload["transcript_mode"] = " Verbatim "
    result = dispatcher.handle_action("saveSettings", payload)
    assert result["saved"] is True
    assert result["settings"]["transcript_mode"] == "verbatim"
    assert load_config(config_path).stt.haas.transcript_mode == "verbatim"

    payload.pop("transcript_mode")
    payload["hotkey"] = "right_shift"
    result = dispatcher.handle_action("saveSettings", payload)
    assert result["saved"] is True
    assert result["settings"]["transcript_mode"] == "verbatim"
    assert load_config(config_path).stt.haas.transcript_mode == "verbatim"

    original = config_path.read_bytes()
    for invalid in ["clean", "", None, True]:
        payload["transcript_mode"] = invalid
        assert dispatcher.handle_action("saveSettings", payload) == {
            "saved": False,
            "errors": ["transcript_mode"],
        }
        assert config_path.read_bytes() == original


@pytest.mark.parametrize(
    "volume", [-0.01, 1.01, "0.5", "loud", True, None, float("nan"), float("inf"), float("-inf")]
)
def test_save_settings_rejects_invalid_recording_start_sound_volume(
    tmp_path: Path, volume: object
) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, model="moonshine:tiny")
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=lambda: [_entry("moonshine:tiny")],
        ),
    )
    payload = dispatcher.handle_action("getState", {})["settings"]
    original = config_path.read_bytes()
    payload["recording_start_sound_volume"] = volume

    assert dispatcher.handle_action("saveSettings", payload) == {
        "saved": False,
        "errors": ["recording_start_sound_volume"],
    }
    assert config_path.read_bytes() == original


def test_agent_cli_settings_save_and_reload_preserves_http_fields(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config = AppConfig()
    before = config.text.llm_correction
    before.model = "my-http-model"
    before.base_url = "http://localhost:1234/v1"
    before.api_key = "http-key"
    before.timeout_seconds = 2.5
    before.enabled_tools = True
    before.think = "low"
    write_config(config_path, config)
    deps = BridgeDependencies(
        config_path=lambda: config_path,
        available_model_entries=lambda: [_entry("moonshine:tiny")],
    )
    dispatcher = WebBridgeDispatcher(deps=deps)
    payload = dispatcher.handle_action("getState", {})["settings"]
    payload["llm_correction"] = {
        "mode": "always",
        "provider": " OpenCode ",
        "cli_model": " provider/vendor/model ",
        "cli_timeout_seconds": "47.5",
        "model": "",
        "base_url": "",
    }
    assert dispatcher.handle_action("saveSettings", payload)["saved"] is True

    reopened = WebBridgeDispatcher(deps=deps).handle_action("getState", {})["settings"]
    assert reopened["llm_correction"] == {
        "mode": "always",
        "provider": "opencode",
        "cli_model": "provider/vendor/model",
        "cli_timeout_seconds": 47.5,
        "model": before.model,
        "base_url": before.base_url,
        "readable_format": "off",
        "glossary": before.glossary,
    }

    payload["llm_correction"]["cli_timeout_seconds"] = "nan"
    assert dispatcher.handle_action("saveSettings", payload) == {
        "saved": False,
        "errors": ["llm_correction.cli_timeout_seconds"],
    }
    reopened["llm_correction"].update(provider="lmstudio", cli_model="", cli_timeout_seconds="")
    assert dispatcher.handle_action("saveSettings", reopened)["saved"] is True
    after = load_config(config_path).text.llm_correction
    assert (after.provider, after.cli_model, after.cli_timeout_seconds) == (
        "lmstudio",
        "provider/vendor/model",
        47.5,
    )
    for field in ("model", "base_url", "api_key", "timeout_seconds", "enabled_tools", "think"):
        assert getattr(after, field) == getattr(before, field)


def test_opencode_model_required_by_native_settings_validation(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, model="moonshine:tiny")
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=lambda: [_entry("moonshine:tiny")],
        )
    )
    payload = dispatcher.handle_action("getState", {})["settings"]
    before = config_path.read_text(encoding="utf-8")
    for model in ({}, {"cli_model": ""}, {"cli_model": "model"}, {"cli_model": "provider/"}):
        payload["llm_correction"] = {"mode": "always", "provider": "opencode", **model}
        assert dispatcher.handle_action("saveSettings", payload) == {
            "saved": False,
            "errors": ["llm_correction.cli_model"],
        }
        assert config_path.read_text(encoding="utf-8") == before

    for provider in ("codex", "claude-code"):
        payload["llm_correction"] = {"mode": "always", "provider": provider, "cli_model": ""}
        saved = dispatcher.handle_action("saveSettings", payload)
        assert saved["saved"] is True
        assert saved["settings"]["llm_correction"]["cli_model"] == ""


def test_save_settings_reports_saved_llm_mode(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, model="moonshine:tiny")
    saved_modes: list[str] = []
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=lambda: [_entry("moonshine:tiny")],
            llm_mode_saved=saved_modes.append,
        ),
    )
    payload = {
        "model": "moonshine:tiny",
        "language": "en",
        "hotkey": "right_shift",
        "output_mode": "direct_typing",
        "llm_correction": {
            "mode": "always",
            "provider": "ollama",
            "model": "qwen3",
            "base_url": "http://localhost:11434",
        },
    }

    assert dispatcher.handle_action("saveSettings", payload)["saved"] is True
    invalid = {**payload, "llm_correction": {**payload["llm_correction"], "mode": "bogus"}}
    assert dispatcher.handle_action("saveSettings", invalid)["saved"] is False

    assert saved_modes == ["always"]


def test_save_settings_round_trips_readable_format(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, model="moonshine:tiny")
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=lambda: [_entry("moonshine:tiny")],
        ),
    )
    payload = dispatcher.handle_action("getState", {})["settings"]
    assert payload["llm_correction"]["readable_format"] == "off"

    for invalid in ("fancy", "yes", 1, None):
        payload["llm_correction"]["readable_format"] = invalid
        assert dispatcher.handle_action("saveSettings", payload) == {
            "saved": False,
            "errors": ["llm_correction.readable_format"],
        }

    payload["llm_correction"]["readable_format"] = "chat"
    result = dispatcher.handle_action("saveSettings", payload)
    assert result["saved"] is True
    assert result["settings"]["llm_correction"]["readable_format"] == "chat"
    assert load_config(config_path).text.llm_correction.readable_format == "chat"

    # Legacy bool payloads map true -> "email" and false -> "off".
    for legacy, expected in ((True, "email"), (False, "off")):
        payload["llm_correction"]["readable_format"] = legacy
        result = dispatcher.handle_action("saveSettings", payload)
        assert result["saved"] is True
        assert result["settings"]["llm_correction"]["readable_format"] == expected
        assert load_config(config_path).text.llm_correction.readable_format == expected


def test_save_settings_preserves_llm_glossary_and_think(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, model="moonshine:tiny")
    config = load_config(config_path)
    config.text.llm_correction.glossary = ["issue", "PR"]
    config.text.llm_correction.think = "low"
    write_config(config_path, config)
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=lambda: [_entry("moonshine:tiny")],
        ),
    )

    result = dispatcher.handle_action(
        "saveSettings",
        {
            "model": "moonshine:tiny",
            "language": "ja",
            "hotkey": "left_cmd",
            "output_mode": "clipboard_paste",
            "llm_correction": {
                "mode": "always",
                "provider": "ollama",
                "model": "gpt-oss:20b",
                "base_url": "http://localhost:11434",
            },
        },
    )

    loaded = load_config(config_path)
    assert result["saved"] is True
    assert loaded.text.llm_correction.model == "gpt-oss:20b"
    assert loaded.text.llm_correction.glossary == ["issue", "PR"]
    assert result["settings"]["llm_correction"]["glossary"] == ["issue", "PR"]
    assert loaded.text.llm_correction.think == "low"


def test_save_settings_glossary_only_preserves_latest_vllm_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path)
    config = load_config(config_path)
    config.stt.model = "vllm:mistralai/Voxtral-Mini-4B-Realtime-2602"
    config.text.llm_correction.glossary = ["old term"]
    write_config(config_path, config)

    def unexpected_validation_or_runtime_effect(*_args: object) -> None:
        pytest.fail("Glossary-only saves must not validate or apply unrelated settings")

    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=unexpected_validation_or_runtime_effect,
            llm_mode_saved=unexpected_validation_or_runtime_effect,
            start_dictation=unexpected_validation_or_runtime_effect,
            stop_dictation=unexpected_validation_or_runtime_effect,
            restart_app=unexpected_validation_or_runtime_effect,
        )
    )
    assert dispatcher.current_language() == "ja"

    # Another writer changes config after the bridge last read it. These modeled
    # values need not satisfy the unrelated settings form's validation rules.
    config.hotkey.key = "custom-binding"
    config.language = "en"
    config.text.llm_correction.provider = "latest-provider"
    config.text.llm_correction.model = ""
    config.text.llm_correction.base_url = ""
    config.text.llm_correction.think = "low"
    config.text.llm_correction.timeout_seconds = 17.0
    config.stt.idle_shutdown_seconds = 91.0
    config.runtime.log_level = "DEBUG"
    config.text.dictionary_path = str(tmp_path / "other-dictionary.toml")
    write_config(config_path, config)
    expected = load_config(config_path).model_dump()
    expected["text"]["llm_correction"]["glossary"] = ["GitHub", "プルリクエスト"]

    result = dispatcher.handle_action(
        "saveSettings", {"llm_correction": {"glossary": [" GitHub ", "プルリクエスト"]}}
    )

    assert result["saved"] is True
    assert result["settings"]["model"] == "vllm:mistralai/Voxtral-Mini-4B-Realtime-2602"
    assert result["settings"]["hotkey"] == "custom-binding"
    assert result["settings"]["llm_correction"]["provider"] == "latest-provider"
    assert result["settings"]["llm_correction"]["glossary"] == ["GitHub", "プルリクエスト"]
    assert load_config(config_path).model_dump() == expected


@pytest.mark.parametrize(
    "extra",
    [
        {"model": "moonshine:tiny"},
        {"language": "en"},
        {"hotkey": None},
        {"output_mode": False},
        {"unexpected": True},
    ],
)
def test_save_settings_glossary_only_rejects_mixed_top_level_fields(
    tmp_path: Path, extra: dict[str, object]
) -> None:
    dispatcher = _dispatcher(tmp_path)
    config_path = tmp_path / "config.toml"
    before = config_path.read_bytes()

    result = dispatcher.handle_action(
        "saveSettings", {"llm_correction": {"glossary": ["new term"]}, **extra}
    )

    assert result["saved"] is False
    assert "llm_correction.mode" in result["errors"]
    assert config_path.read_bytes() == before


@pytest.mark.parametrize(
    "extra",
    [{"mode": "always"}, {"provider": None}, {"model": 42}, {"base_url": ""}, {"think": "low"}],
)
def test_save_settings_glossary_only_rejects_mixed_llm_fields(
    tmp_path: Path, extra: dict[str, object]
) -> None:
    dispatcher = _dispatcher(tmp_path)
    config_path = tmp_path / "config.toml"
    before = config_path.read_bytes()

    result = dispatcher.handle_action(
        "saveSettings", {"llm_correction": {"glossary": ["new term"], **extra}}
    )

    assert result["saved"] is False
    assert result["errors"][:4] == ["model", "language", "hotkey", "output_mode"]
    assert config_path.read_bytes() == before


def test_save_settings_roundtrips_existing_glossary(tmp_path: Path) -> None:
    dispatcher = _dispatcher(tmp_path)
    config_path = tmp_path / "config.toml"
    config = load_config(config_path)
    terms = ["Ptarmigan Flow", "PR", "よく使う言葉"]
    config.text.llm_correction.glossary = terms
    write_config(config_path, config)

    settings = dispatcher.handle_action("getState", {})["settings"]
    assert settings["llm_correction"]["glossary"] == terms

    result = dispatcher.handle_action("saveSettings", settings)

    assert result == {"saved": True, "settings": settings}
    assert load_config(config_path).text.llm_correction.glossary == terms
    assert dispatcher.handle_action("getState", {})["settings"] == settings


@pytest.mark.parametrize("include_glossary", [False, True])
def test_save_settings_glossary_preserves_latest_unrelated_config(
    tmp_path: Path, include_glossary: bool
) -> None:
    dispatcher = _dispatcher(tmp_path)
    config_path = tmp_path / "config.toml"
    settings = dispatcher.handle_action("getState", {})["settings"]
    if include_glossary:
        settings["llm_correction"]["glossary"] = ["new term"]
    else:
        del settings["llm_correction"]["glossary"]

    # Another writer changes config after the UI obtained its settings snapshot.
    config = load_config(config_path)
    config.text.llm_correction.glossary = ["latest", "PR"]
    config.text.llm_correction.think = "low"
    config.text.llm_correction.timeout_seconds = 17.0
    config.stt.idle_shutdown_seconds = 91.0
    config.runtime.log_level = "DEBUG"
    config.text.dictionary_path = str(tmp_path / "other-dictionary.toml")
    write_config(config_path, config)
    expected = load_config(config_path).model_dump()
    terms = ["new term"] if include_glossary else ["latest", "PR"]
    expected["text"]["llm_correction"]["glossary"] = terms

    result = dispatcher.handle_action("saveSettings", settings)

    assert result["saved"] is True
    assert result["settings"]["llm_correction"]["glossary"] == terms
    assert load_config(config_path).model_dump() == expected


@pytest.mark.parametrize(
    ("terms", "expected"),
    [
        ([], []),
        (["  new term  ", "\tPR\n", "よく使う言葉　"], ["new term", "PR", "よく使う言葉"]),
        ([" PR ", "issue", "PR", "pr", "issue ", "Pr"], ["PR", "issue", "pr", "Pr"]),
    ],
)
@pytest.mark.parametrize("glossary_only", [False, True])
def test_save_settings_replaces_and_normalizes_glossary(
    tmp_path: Path, terms: list[str], expected: list[str], glossary_only: bool
) -> None:
    dispatcher = _dispatcher(tmp_path)
    config_path = tmp_path / "config.toml"
    config = load_config(config_path)
    config.text.llm_correction.glossary = ["old term"]
    write_config(config_path, config)
    settings = dispatcher.handle_action("getState", {})["settings"]
    settings["llm_correction"]["glossary"] = terms
    if glossary_only:
        settings = {"llm_correction": {"glossary": terms}}

    result = dispatcher.handle_action("saveSettings", settings)

    assert result["saved"] is True
    assert result["settings"]["llm_correction"]["glossary"] == expected
    assert load_config(config_path).text.llm_correction.glossary == expected
    assert dispatcher.handle_action("getState", {})["settings"] == result["settings"]


@pytest.mark.parametrize(
    "glossary",
    [
        "PR",
        "",
        None,
        42,
        True,
        {"term": "PR"},
        ("PR",),
        ["valid", 42],
        ["valid", None],
        ["valid", False],
        ["valid", ["PR"]],
        ["valid", {"term": "PR"}],
        ["valid", ""],
        ["valid", " \t\n"],
        ["valid", "　"],
    ],
)
@pytest.mark.parametrize("glossary_only", [False, True])
def test_save_settings_rejects_invalid_glossary_without_partial_changes(
    tmp_path: Path, glossary: object, glossary_only: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = _dispatcher(tmp_path)
    config_path = tmp_path / "config.toml"
    config = load_config(config_path)
    config.text.llm_correction.glossary = ["existing"]
    write_config(config_path, config)
    settings = dispatcher.handle_action("getState", {})["settings"]
    settings["language"] = "en"
    settings["hotkey"] = "right_shift"
    settings["llm_correction"]["model"] = "new-model"
    settings["llm_correction"]["glossary"] = glossary
    if glossary_only:
        settings = {"llm_correction": {"glossary": glossary}}
    before = config_path.read_bytes()
    saved_modes: list[str] = []
    dispatcher.deps.llm_mode_saved = saved_modes.append

    def unexpected_write(*_args: object) -> None:
        pytest.fail("Invalid settings must not write config")

    monkeypatch.setattr("ptarmigan_flow.web_bridge.write_config", unexpected_write)

    result = dispatcher.handle_action("saveSettings", settings)

    assert result == {"saved": False, "errors": ["llm_correction.glossary"]}
    assert config_path.read_bytes() == before
    assert saved_modes == []


def test_save_settings_returns_validation_errors_without_writing(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    _write_config(config_path, language="ja", model="moonshine:tiny")
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: config_path,
            available_model_entries=lambda: [_entry("moonshine:tiny")],
        ),
    )

    result = dispatcher.handle_action(
        "saveSettings",
        {
            "model": "missing:model",
            "language": "de",
            "hotkey": "bad_hotkey",
            "output_mode": "bad_output",
            "llm_correction": {
                "mode": "sometimes",
                "provider": "",
                "model": "",
                "base_url": "",
            },
        },
    )

    assert result == {
        "saved": False,
        "errors": [
            "model",
            "language",
            "hotkey",
            "output_mode",
            "llm_correction.mode",
            "llm_correction.provider",
            "llm_correction.model",
            "llm_correction.base_url",
        ],
    }
    config = load_config(config_path)
    assert config.language == "ja"
    assert config.stt.model == "moonshine:tiny"


def test_dictionary_actions_load_save_and_return_regex_validation_errors(tmp_path: Path) -> None:
    dictionary_path = tmp_path / "dictionary.toml"
    CorrectionsEditorModel(exact={"AI": ["a i"]}, regex={}).save(dictionary_path)
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: tmp_path / "config.toml",
            resolve_dictionary_path=lambda: dictionary_path,
            available_model_entries=lambda: [_entry()],
        ),
    )

    loaded = dispatcher.handle_action("loadDictionary", {})
    invalid = dispatcher.handle_action(
        "saveDictionary",
        {
            "exact": {"AI": ["A.I."]},
            "regex": {"broken": ["("]},
        },
    )
    saved = dispatcher.handle_action(
        "saveDictionary",
        {
            "exact": {"AI": ["A.I."]},
            "regex": {"email": [r"e-?mail"]},
        },
    )

    assert loaded == {"exact": {"AI": ["a i"]}, "regex": {}}
    assert invalid["saved"] is False
    assert set(invalid["errors"][0]) == {"section", "key", "index", "pattern", "message"}
    assert invalid["errors"][0]["section"] == "regex"
    assert invalid["errors"][0]["key"] == "broken"
    assert invalid["errors"][0]["index"] == 0
    assert invalid["errors"][0]["pattern"] == "("
    assert isinstance(invalid["errors"][0]["message"], str)
    assert invalid["errors"][0]["message"]
    assert saved == {"saved": True}
    assert CorrectionsEditorModel.load(dictionary_path).regex == {"email": [r"e-?mail"]}


def test_side_effect_actions_delegate_to_injected_functions(tmp_path: Path) -> None:
    calls: list[tuple[str, str | None]] = []
    login_enabled = {"value": False}
    daemon_running = {"value": False}

    def register_login() -> bool:
        login_enabled["value"] = True
        calls.append(("login", "register"))
        return True

    def unregister_login() -> bool:
        login_enabled["value"] = False
        calls.append(("login", "unregister"))
        return True

    def start_dictation() -> None:
        daemon_running["value"] = True
        calls.append(("daemon", "start"))

    def stop_dictation() -> None:
        daemon_running["value"] = False
        calls.append(("daemon", "stop"))

    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: tmp_path / "config.toml",
            available_model_entries=lambda: [_entry()],
            login_is_enabled=lambda: login_enabled["value"],
            login_register=register_login,
            login_unregister=unregister_login,
            request_permission=lambda kind: calls.append(("permission", kind)),
            open_system_settings=lambda kind: calls.append(("settings", kind)),
            start_dictation=start_dictation,
            stop_dictation=stop_dictation,
            daemon_is_running=lambda: daemon_running["value"],
            restart_app=lambda: calls.append(("restart", None)) or True,
        ),
    )

    assert dispatcher.handle_action("requestPermission", {"kind": "microphone"}) == {
        "requested": "microphone"
    }
    assert dispatcher.handle_action("openSystemSettings", {"kind": "accessibility"}) == {
        "opened": "accessibility"
    }
    assert dispatcher.handle_action("startDictation", {}) == {"daemon_running": True}
    assert dispatcher.handle_action("stopDictation", {}) == {"daemon_running": False}
    assert dispatcher.handle_action("toggleLogin", {"enabled": True}) == {"login_enabled": True}
    assert dispatcher.handle_action("toggleLogin", {"enabled": False}) == {"login_enabled": False}
    assert dispatcher.handle_action("restartApp", {}) == {"restarted": True}
    assert calls == [
        ("permission", "microphone"),
        ("settings", "accessibility"),
        ("daemon", "start"),
        ("daemon", "stop"),
        ("login", "register"),
        ("login", "unregister"),
        ("restart", None),
    ]


def test_open_config_file_action_delegates_to_injected_function(tmp_path: Path) -> None:
    calls: list[str] = []
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: tmp_path / "config.toml",
            available_model_entries=lambda: [_entry()],
            open_config_file=lambda: calls.append("open"),
        ),
    )

    assert dispatcher.handle_action("openConfigFile", {}) == {"opened": True}
    assert calls == ["open"]


def test_top_level_handle_action_uses_default_dispatcher() -> None:
    result = handle_action("listModels", {})

    assert isinstance(result["models"], list)


def test_download_model_starts_download_for_valid_not_downloaded_token(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: tmp_path / "config.toml",
            available_model_entries=lambda: [_entry("granite:ibm/test")],
            is_model_downloaded=lambda _token: False,
            start_model_download=lambda token: calls.append(token) or True,
        ),
    )

    result = dispatcher.handle_action("downloadModel", {"model": "granite:ibm/test"})

    assert result == {"started": True, "model": "granite:ibm/test"}
    assert calls == ["granite:ibm/test"]


def test_download_model_reports_busy_when_dependency_reports_not_started(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: tmp_path / "config.toml",
            available_model_entries=lambda: [_entry("granite:ibm/test")],
            is_model_downloaded=lambda _token: False,
            start_model_download=lambda token: calls.append(token) or False,
        ),
    )

    result = dispatcher.handle_action("downloadModel", {"model": "granite:ibm/test"})

    assert result == {"started": False, "errors": ["busy"]}
    assert calls == ["granite:ibm/test"]


def test_download_model_rejects_unknown_token_without_calling_dependency(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: tmp_path / "config.toml",
            available_model_entries=lambda: [_entry("granite:ibm/test")],
            is_model_downloaded=lambda _token: False,
            start_model_download=lambda token: calls.append(token),
        ),
    )

    result = dispatcher.handle_action("downloadModel", {"model": "unknown:model"})

    assert result == {"started": False, "errors": ["model"]}
    assert calls == []


def test_download_model_reports_already_downloaded_without_calling_dependency(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    dispatcher = WebBridgeDispatcher(
        deps=BridgeDependencies(
            config_path=lambda: tmp_path / "config.toml",
            available_model_entries=lambda: [_entry("granite:ibm/test")],
            is_model_downloaded=lambda _token: True,
            start_model_download=lambda token: calls.append(token),
        ),
    )

    result = dispatcher.handle_action("downloadModel", {"model": "granite:ibm/test"})

    assert result == {"started": False, "already_downloaded": True}
    assert calls == []


def _tinyasr_dispatcher(tmp_path: Path, model: str, language: str) -> WebBridgeDispatcher:
    _write_config(tmp_path / "config.toml", model=model, language=language)
    entries = [_entry(), *(e for e in verified_model_entries() if e.backend == "tinyasr")]
    return _dispatcher(tmp_path, models=entries)


@pytest.mark.parametrize(
    ("model", "language", "code", "expected"),
    [
        ("tinyasr:ja", "ja", "en", "tinyasr:en"),
        ("tinyasr:en", "en", "zh", "tinyasr:zh"),
        # Already recognizes the chosen language.
        ("tinyasr:ja", "en", "ja", "tinyasr:ja"),
        # Confirming the saved language is not a change.
        ("tinyasr:ko", "en", "en", "tinyasr:ko"),
        ("moonshine:tiny", "ja", "en", "moonshine:tiny"),
    ],
)
def test_onboarding_language_moves_tinyasr_model(tmp_path, model, language, code, expected) -> None:
    dispatcher = _tinyasr_dispatcher(tmp_path, model, language)

    dispatcher.handle_action("chooseLanguage", {"code": code})

    config = load_config(tmp_path / "config.toml")
    assert (config.stt.model, config.language) == (expected, code)


@pytest.mark.parametrize(
    ("model", "language"),
    [("tinyasr:ja", "en"), ("tinyasr:ko", "ja"), ("tinyasr:ko", "ko"), ("moonshine:tiny", "ko")],
)
def test_saving_other_settings_keeps_model_and_language_from_config(
    tmp_path, model, language
) -> None:
    dispatcher = _tinyasr_dispatcher(tmp_path, model, language)
    state = dispatcher.handle_action("getState", {})
    if model.startswith("tinyasr:"):
        assert model in [entry["token"] for entry in state["models"]]

    result = dispatcher.handle_action("saveSettings", {**state["settings"], "hotkey": "left_alt"})

    assert result["saved"] is True
    config = load_config(tmp_path / "config.toml")
    assert (config.stt.model, config.language) == (model, language)
    assert config.hotkey.key == "left_alt"


@pytest.mark.parametrize(
    ("model", "language"), [("tinyasr:ja", "zh"), ("tinyasr:en", "ja"), ("tinyasr:ja", "auto")]
)
def test_save_rejects_new_tinyasr_language_mismatch(tmp_path, model, language) -> None:
    dispatcher = _tinyasr_dispatcher(tmp_path, "moonshine:tiny", "ja")
    before = (tmp_path / "config.toml").read_bytes()
    settings = dispatcher.handle_action("getState", {})["settings"]

    result = dispatcher.handle_action(
        "saveSettings", {**settings, "model": model, "language": language}
    )

    assert result["saved"] is False
    assert result["errors"] == ["language"]
    assert model in result["message"]
    assert (tmp_path / "config.toml").read_bytes() == before


def test_tinyasr_models_carry_their_language_and_download(tmp_path) -> None:
    dispatcher = _tinyasr_dispatcher(tmp_path, "tinyasr:ja", "ja")
    started: list[str] = []
    dispatcher.deps.start_model_download = lambda token: started.append(token) or True

    models = dispatcher.handle_action("listModels", {})["models"]
    assert [m["language"] for m in models if m["backend"] == "tinyasr"] == ["en", "ja", "zh"]
    assert dispatcher.handle_action("downloadModel", {"model": "tinyasr:en"})["started"] is True
    assert started == ["tinyasr:en"]
