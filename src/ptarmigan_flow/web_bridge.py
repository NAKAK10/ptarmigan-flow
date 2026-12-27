"""PyObjC-free Web UI action dispatcher."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ptarmigan_flow import app_relaunch, login_item, onboarding_strings, setup_status
from ptarmigan_flow import onboarding_flow as onboarding_flow_module
from ptarmigan_flow.app_settings_model import (
    SUPPORTED_HOTKEYS,
    SUPPORTED_LANGUAGES,
    AppSettingsModel,
    settings_language_error,
)
from ptarmigan_flow.config import (
    CLI_LLM_PROVIDERS,
    CLI_LLM_TIMEOUT_MAX,
    CLI_LLM_TIMEOUT_MIN,
    READABLE_FORMAT_STYLES,
    HaasTranscriptMode,
    LLMCorrectionMode,
    LLMProvider,
    OutputMode,
    default_config_path,
    ensure_config_exists,
    is_opencode_model,
    load_config,
    normalize_readable_format,
    validate_recording_start_sound_volume,
    write_config,
)
from ptarmigan_flow.corrections_editor_model import (
    CorrectionsEditorModel,
    CorrectionValidationError,
)
from ptarmigan_flow.onboarding_flow import OnboardingFlow
from ptarmigan_flow.permissions import (
    PermissionReport,
    check_all_permissions,
    request_accessibility_permission,
    request_input_monitoring_permission,
    request_microphone_permission,
)
from ptarmigan_flow.stt import availability, model_download
from ptarmigan_flow.stt.model_catalog import CatalogEntry, tinyasr_model_entry
from ptarmigan_flow.stt.model_families import validate_stt_language
from ptarmigan_flow.stt.tinyasr_artifact import (
    tinyasr_token_after_language_change,
    tinyasr_token_for_language,
    tinyasr_token_language,
)
from ptarmigan_flow.transcription_corrections import resolve_dictionary_path

PermissionKind = str

_SYSTEM_SETTINGS_URLS = {
    "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
    "accessibility": (
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
    ),
    "input_monitoring": (
        "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
    ),
}


def _default_dictionary_path() -> Path:
    path, _explicit = resolve_dictionary_path(None)
    return path


def _default_request_permission(kind: PermissionKind) -> None:
    if kind == "microphone":
        request_microphone_permission()
        return
    if kind == "accessibility":
        request_accessibility_permission()
        return
    if kind == "input_monitoring":
        request_input_monitoring_permission()
        return
    raise ValueError(f"Unsupported permission kind: {kind}")


def _default_open_system_settings(kind: PermissionKind) -> None:
    url = _SYSTEM_SETTINGS_URLS.get(kind)
    if url is None:
        raise ValueError(f"Unsupported permission kind: {kind}")
    if sys.platform == "darwin":
        subprocess.run(["open", url], check=False)


def _default_open_config_file() -> None:
    path = default_config_path()
    if sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)


def _noop() -> None:
    return


def _noop_model_download(_token: str) -> bool:
    return True


def _speech_cpp_unavailable() -> dict[str, Any]:
    # Native supplies a cached snapshot; the bridge never probes executables.
    return {"status": "checking", "install_allowed": False, "operation_id": 0}


def _speech_cpp_install_unavailable() -> dict[str, Any]:
    return {"started": False, "errors": ["unavailable"]}


def _noop_set_hotkey_capture_active(_active: bool) -> None:
    return


def _noop_llm_mode_saved(_mode: str) -> None:
    return


@dataclass(slots=True)
class BridgeDependencies:
    """External effects used by the Web UI bridge."""

    config_path: Callable[[], Path] = default_config_path
    check_permissions: Callable[[], PermissionReport] = check_all_permissions
    available_model_entries: Callable[[], list[CatalogEntry]] = availability.available_model_entries
    backend_runtime_guidance: Callable[[str], str | None] = availability.backend_runtime_guidance
    is_model_downloaded: Callable[[str], bool] = model_download.is_model_downloaded
    resolve_dictionary_path: Callable[[], Path] = _default_dictionary_path
    login_is_enabled: Callable[[], bool] = login_item.is_enabled
    login_register: Callable[[], bool] = login_item.register
    login_unregister: Callable[[], bool] = login_item.unregister
    request_permission: Callable[[PermissionKind], None] = _default_request_permission
    open_system_settings: Callable[[PermissionKind], None] = _default_open_system_settings
    open_config_file: Callable[[], None] = _default_open_config_file
    start_dictation: Callable[[], object | None] = _noop
    stop_dictation: Callable[[], None] = _noop
    start_model_download: Callable[[str], bool] = _noop_model_download
    speech_cpp_status: Callable[[], dict[str, Any]] = _speech_cpp_unavailable
    start_speech_cpp_install: Callable[[], dict[str, Any]] = _speech_cpp_install_unavailable
    daemon_is_running: Callable[[], bool] = lambda: False
    restart_app: Callable[[], bool] = app_relaunch.relaunch_app
    mark_language_selected: Callable[[], None] = onboarding_flow_module.mark_language_selected
    mark_hotkey_confirmed: Callable[[], None] = onboarding_flow_module.mark_hotkey_confirmed
    language_was_selected: Callable[[], bool] = onboarding_flow_module.language_was_selected
    hotkey_was_confirmed: Callable[[], bool] = onboarding_flow_module.hotkey_was_confirmed
    set_hotkey_capture_active: Callable[[bool], None] = _noop_set_hotkey_capture_active
    llm_mode_saved: Callable[[str], None] = _noop_llm_mode_saved
    refresh_permissions: Callable[[], None] = _noop


@dataclass(slots=True)
class WebBridgeDispatcher:
    """Dispatch JS bridge actions to existing app logic."""

    deps: BridgeDependencies = field(default_factory=BridgeDependencies)
    onboarding_flow: OnboardingFlow = field(default_factory=OnboardingFlow)
    _login_enabled_cache: bool | None = field(default=None, init=False, repr=False)

    def set_onboarding_flow(self, onboarding_flow: OnboardingFlow) -> None:
        self.onboarding_flow = onboarding_flow

    def handle_action(self, action: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        body = payload or {}
        handlers = {
            "getState": self._get_state,
            "chooseLanguage": self._choose_language,
            "confirmHotkey": self._confirm_hotkey,
            "requestPermission": self._request_permission,
            "openSystemSettings": self._open_system_settings,
            "openConfigFile": self._open_config_file,
            "startDictation": self._start_dictation,
            "stopDictation": self._stop_dictation,
            "saveSettings": self._save_settings,
            "listModels": self._list_models,
            "downloadModel": self._download_model,
            "installSpeechCpp": self._install_speech_cpp,
            "loadDictionary": self._load_dictionary,
            "saveDictionary": self._save_dictionary,
            "toggleLogin": self._toggle_login,
            "restartApp": self._restart_app,
            "beginHotkeyCapture": self._begin_hotkey_capture,
            "endHotkeyCapture": self._end_hotkey_capture,
        }
        handler = handlers.get(action)
        if handler is None:
            raise ValueError(f"Unsupported bridge action: {action}")
        return handler(body)

    def _config_path(self) -> Path:
        return self.deps.config_path()

    def _load_config(self):
        config_path = self._config_path()
        ensure_config_exists(config_path)
        return load_config(config_path)

    def _write_config(self, config) -> None:
        write_config(self._config_path(), config)

    def _language(self) -> str:
        try:
            return str(self._load_config().language)
        except Exception:
            return "en"

    def current_language(self) -> str:
        return self._language()

    def _login_enabled(self, *, use_cache: bool = False) -> bool:
        # Native pushes (e.g. the onboarding permission poll) reuse the cached
        # value; querying SMAppService repeatedly is expensive (#29).
        if not use_cache or self._login_enabled_cache is None:
            self._login_enabled_cache = bool(self.deps.login_is_enabled())
        return self._login_enabled_cache

    def _get_state(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.deps.refresh_permissions()
        return self.get_state(use_cached_login=bool(payload.get("cached_login")))

    def get_state(self, *, use_cached_login: bool = False) -> dict[str, Any]:
        """Build the state payload for requests and native pushes."""
        config = self._load_config()
        language = str(config.language)
        report = self.deps.check_permissions()
        self.onboarding_flow.rewind_to_missing_permission(report)
        return {
            "language": language,
            "onboarding_step": self.onboarding_flow.current_step,
            "permissions": _permission_payload(report),
            "model": str(config.stt.model),
            "settings": _settings_payload(config),
            "models": self._model_entries_payload(config),
            "speech_cpp": self.deps.speech_cpp_status(),
            "dictionary": self._load_dictionary({}),
            "login_enabled": self._login_enabled(use_cache=use_cached_login),
            "daemon_running": bool(self.deps.daemon_is_running()),
            "strings": onboarding_strings.strings_for(language),
            "setup_required": self._setup_required(report),
        }

    def _setup_required(self, report: PermissionReport) -> bool:
        language_selected = bool(self.deps.language_was_selected())
        hotkey_confirmed = bool(self.deps.hotkey_was_confirmed())
        if not (language_selected and hotkey_confirmed):
            return True
        return bool(setup_status.missing_permission_items(report))

    def _choose_language(self, payload: dict[str, Any]) -> dict[str, Any]:
        code = str(payload.get("code", "")).strip().lower()
        config = self._load_config()
        error = settings_language_error(config.stt.model, code)
        if error or code not in onboarding_flow_module.SUPPORTED_LANGUAGES:
            return {
                "saved": False,
                "errors": ["language"],
                "message": error or "Choose English, Japanese or Chinese for onboarding.",
            }
        if code != config.language.lower():
            # A TinyASR model recognizes one language, so it moves with the choice.
            config.stt.model = (
                tinyasr_token_after_language_change(config.stt.model, code) or config.stt.model
            )
        config.language = code
        self._write_config(config)
        self.onboarding_flow.choose_language(code)
        self.deps.mark_language_selected()
        return {
            "language": code,
            "onboarding_step": self.onboarding_flow.current_step,
            "strings": onboarding_strings.strings_for(code),
        }

    def _confirm_hotkey(self, payload: dict[str, Any]) -> dict[str, Any]:
        hotkey = str(payload.get("hotkey", "")).strip()
        if hotkey not in SUPPORTED_HOTKEYS:
            return {"saved": False, "errors": ["hotkey"]}

        config = self._load_config()
        config.hotkey.key = hotkey
        self._write_config(config)
        previous_step = self.onboarding_flow.current_step
        self.onboarding_flow.confirm_hotkey(hotkey)
        self.deps.mark_hotkey_confirmed()
        if self.onboarding_flow.current_step != previous_step:
            self.deps.refresh_permissions()
        return {"hotkey": hotkey, "onboarding_step": self.onboarding_flow.current_step}

    def _request_permission(self, payload: dict[str, Any]) -> dict[str, str]:
        kind = _permission_kind(payload)
        self.deps.request_permission(kind)
        return {"requested": kind}

    def _open_system_settings(self, payload: dict[str, Any]) -> dict[str, str]:
        kind = _permission_kind(payload)
        self.deps.open_system_settings(kind)
        return {"opened": kind}

    def _open_config_file(self, _payload: dict[str, Any]) -> dict[str, bool]:
        self.deps.open_config_file()
        return {"opened": True}

    def _start_dictation(self, _payload: dict[str, Any]) -> dict[str, Any]:
        start_result = self.deps.start_dictation()
        result: dict[str, Any] = {"daemon_running": bool(self.deps.daemon_is_running())}
        if isinstance(start_result, dict):
            result.update(start_result)
        elif start_result is not None:
            result["error_message"] = str(start_result)
        return result

    def _stop_dictation(self, _payload: dict[str, Any]) -> dict[str, bool]:
        self.deps.stop_dictation()
        return {"daemon_running": bool(self.deps.daemon_is_running())}

    def _save_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        llm_payload = _payload_dict(payload.get("llm_correction"))
        # Only this exact shape is a glossary-only update. Mixed/partial
        # requests must still pass the existing full-settings validation.
        if set(payload) == {"llm_correction"} and set(llm_payload) == {"glossary"}:
            errors = _validate_glossary(llm_payload["glossary"])
            if errors:
                return {"saved": False, "errors": errors}
            config = self._load_config()
            config.text.llm_correction.glossary = list(
                dict.fromkeys(term.strip() for term in llm_payload["glossary"])
            )
            self._write_config(config)
            return {"saved": True, "settings": _settings_payload(config)}

        model = str(payload.get("model", "")).strip()
        language = str(payload.get("language", "")).strip().lower()
        hotkey = str(payload.get("hotkey", "")).strip()
        output_mode = str(payload.get("output_mode", "")).strip()

        settings = AppSettingsModel(
            model=model,
            language=language,
            hotkey=hotkey,
            output_mode=output_mode,
            recording_start_sound=payload.get("recording_start_sound"),
            transcript_mode=(
                str(payload["transcript_mode"]).strip().lower()
                if "transcript_mode" in payload
                else None
            ),
        )
        config = self._load_config()
        errors = self._validate_settings(settings)
        mismatch = _tinyasr_mismatch(settings, config)
        if mismatch and "language" not in errors:
            errors.append("language")
        if "recording_start_sound" in payload and not isinstance(
            settings.recording_start_sound, bool
        ):
            errors.append("recording_start_sound")
        if "recording_start_sound_volume" in payload:
            try:
                settings.recording_start_sound_volume = validate_recording_start_sound_volume(
                    payload["recording_start_sound_volume"]
                )
            except ValueError:
                errors.append("recording_start_sound_volume")
        errors.extend(_validate_llm_payload(llm_payload))
        if errors:
            result = {"saved": False, "errors": errors}
            if model.startswith(("haas:", "kanaria:", "tinyasr:")) and "language" in errors:
                result["message"] = mismatch or settings_language_error(model, language)
            return result

        config.stt.model = settings.model
        if settings.transcript_mode is not None:
            config.stt.haas.transcript_mode = HaasTranscriptMode(settings.transcript_mode)
        if settings.language != config.language.lower():
            config.language = settings.language
        config.hotkey.key = settings.hotkey
        config.output.mode = OutputMode(settings.output_mode)
        if settings.recording_start_sound is not None:
            config.audio.recording_start_sound = settings.recording_start_sound
        if settings.recording_start_sound_volume is not None:
            config.audio.recording_start_sound_volume = settings.recording_start_sound_volume
        llm = config.text.llm_correction
        llm.mode = LLMCorrectionMode(str(llm_payload["mode"]).strip())
        provider = str(llm_payload["provider"]).strip()
        cli_provider = provider.lower()
        if cli_provider in CLI_LLM_PROVIDERS:
            llm.provider = cli_provider
            if "cli_model" in llm_payload:
                llm.cli_model = llm_payload["cli_model"].strip()
            if "cli_timeout_seconds" in llm_payload:
                llm.cli_timeout_seconds = float(llm_payload["cli_timeout_seconds"])
        else:
            llm.provider = provider
            llm.model = str(llm_payload["model"]).strip()
            llm.base_url = str(llm_payload["base_url"]).strip()
        if "readable_format" in llm_payload:
            llm.readable_format = normalize_readable_format(llm_payload["readable_format"])
        if "glossary" in llm_payload:
            llm.glossary = list(
                dict.fromkeys(term.strip() for term in llm_payload["glossary"])
            )
        self._write_config(config)
        self.deps.llm_mode_saved(llm.mode.value)
        return {"saved": True, "settings": _settings_payload(config)}

    def _validate_settings(self, settings: AppSettingsModel) -> list[str]:
        config = self._load_config()
        errors = settings.validate(
            available_models={entry.token for entry in self._model_entries(config)}
        )
        if (
            "language" in errors
            and settings.language == config.language.lower()
            and settings.language not in SUPPORTED_LANGUAGES
        ):
            # A language written in config.toml is not offered, but saving other
            # settings must keep it as long as the model accepts it.
            try:
                validate_stt_language(settings.model, settings.language)
            except ValueError:
                pass
            else:
                errors.remove("language")
        return errors

    def _model_entries(self, config) -> list[CatalogEntry]:
        """Catalog models plus the TinyASR models an edited config.toml already uses."""
        entries = self.deps.available_model_entries()
        if not any(entry.backend == "tinyasr" for entry in entries):
            return entries
        tokens = {entry.token for entry in entries}
        extra = [tinyasr_token_for_language(config.language)]
        if tinyasr_token_language(config.stt.model) is not None:
            extra.append(config.stt.model)
        return entries + [
            tinyasr_model_entry(token.partition(":")[2])
            for token in dict.fromkeys(extra)
            if token and token not in tokens
        ]

    def _list_models(self, _payload: dict[str, Any]) -> dict[str, Any]:
        return {"models": self._model_entries_payload(self._load_config())}

    def _model_entries_payload(self, config) -> list[dict[str, Any]]:
        return [
            {
                "token": entry.token,
                "backend": entry.backend,
                "label": entry.label,
                "description": " ".join(
                    filter(
                        None, [entry.description, self.deps.backend_runtime_guidance(entry.backend)]
                    )
                ),
                "downloaded": bool(self.deps.is_model_downloaded(entry.token)),
            }
            # TinyASR has one model per language; its card follows Language.
            | (
                {"language": tinyasr_token_language(entry.token)}
                if entry.backend == "tinyasr"
                else {}
            )
            for entry in self._model_entries(config)
        ]

    def _install_speech_cpp(self, payload: dict[str, Any]) -> dict[str, Any]:
        if payload:
            raise ValueError("installSpeechCpp accepts no arguments")
        return self.deps.start_speech_cpp_install()

    def _download_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        token = str(payload.get("model", "")).strip()
        available_tokens = {entry.token for entry in self._model_entries(self._load_config())}
        if token not in available_tokens:
            return {"started": False, "errors": ["model"]}
        # An explicit Haas download/retry must verify the digest, even when the
        # cheap status check finds a file of the expected size.
        if not token.startswith("haas:") and self.deps.is_model_downloaded(token):
            return {"started": False, "already_downloaded": True}
        started = bool(self.deps.start_model_download(token))
        if not started:
            return {"started": False, "errors": ["busy"]}
        return {"started": True, "model": token}

    def _load_dictionary(self, _payload: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
        model = CorrectionsEditorModel.load(self.deps.resolve_dictionary_path())
        return {"exact": model.exact, "regex": model.regex}

    def _save_dictionary(self, payload: dict[str, Any]) -> dict[str, Any]:
        model = CorrectionsEditorModel(
            exact=_string_list_table(payload.get("exact")),
            regex=_string_list_table(payload.get("regex")),
        )
        errors = model.validate()
        if errors:
            return {
                "saved": False,
                "errors": [_validation_error_payload(error) for error in errors],
            }
        model.save(self.deps.resolve_dictionary_path())
        return {"saved": True}

    def _toggle_login(self, payload: dict[str, Any]) -> dict[str, bool]:
        current = self._login_enabled()
        requested = payload.get("enabled")
        target = not current if requested is None else bool(requested)
        if target and not current:
            self.deps.login_register()
        elif not target and current:
            self.deps.login_unregister()
        return {"login_enabled": self._login_enabled()}

    def _restart_app(self, _payload: dict[str, Any]) -> dict[str, bool]:
        return {"restarted": bool(self.deps.restart_app())}

    def _begin_hotkey_capture(self, _payload: dict[str, Any]) -> dict[str, bool]:
        self.deps.set_hotkey_capture_active(True)
        return {"capturing": True}

    def _end_hotkey_capture(self, _payload: dict[str, Any]) -> dict[str, bool]:
        self.deps.set_hotkey_capture_active(False)
        return {"capturing": False}


_DEFAULT_DISPATCHER = WebBridgeDispatcher()


def handle_action(action: str, payload: dict) -> dict[str, Any]:
    """Dispatch one bridge action through the default dispatcher."""
    return _DEFAULT_DISPATCHER.handle_action(action, payload)


def _permission_payload(report: PermissionReport) -> dict[str, bool]:
    return {
        "microphone": bool(report.microphone),
        "accessibility": bool(report.accessibility),
        "input_monitoring": bool(report.input_monitoring),
    }


def _tinyasr_mismatch(settings: AppSettingsModel, config) -> str | None:
    """Reject a new TinyASR model/language mismatch; one already in config.toml is kept."""
    spoken = tinyasr_token_language(settings.model)
    if spoken is None or spoken == settings.language.split("-", 1)[0]:
        return None
    if (settings.model, settings.language) == (config.stt.model, config.language.lower()):
        return None
    return (
        f"{settings.model} recognizes only {spoken!r}, but Language is {settings.language!r}. "
        "Choose the TinyASR model for that language, or another model."
    )


def _settings_payload(config) -> dict[str, Any]:
    llm = config.text.llm_correction
    return {
        "model": str(config.stt.model),
        "language": str(config.language),
        "transcript_mode": str(config.stt.haas.transcript_mode),
        "hotkey": str(config.hotkey.key),
        "output_mode": str(getattr(config.output.mode, "value", config.output.mode)),
        "recording_start_sound": config.audio.recording_start_sound,
        "recording_start_sound_volume": config.audio.recording_start_sound_volume,
        "llm_correction": {
            "mode": str(getattr(llm.mode, "value", llm.mode)),
            "provider": str(llm.provider),
            "model": str(llm.model),
            "base_url": str(llm.base_url),
            "cli_model": llm.cli_model,
            "cli_timeout_seconds": llm.cli_timeout_seconds,
            "readable_format": normalize_readable_format(llm.readable_format),
            "glossary": list(llm.glossary),
        },
    }


def _permission_kind(payload: dict[str, Any]) -> str:
    kind = str(payload.get("kind", "")).strip()
    if kind not in _SYSTEM_SETTINGS_URLS:
        raise ValueError(f"Unsupported permission kind: {kind}")
    return kind


def _payload_dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _validate_llm_payload(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    mode = str(payload.get("mode", "")).strip()
    if mode not in {item.value for item in LLMCorrectionMode}:
        errors.append("llm_correction.mode")
    provider = str(payload.get("provider", "")).strip().lower()
    uses_cli = provider in CLI_LLM_PROVIDERS
    fields = ("provider",) if uses_cli else ("provider", "model", "base_url")
    for field_name in fields:
        if not str(payload.get(field_name, "")).strip():
            errors.append(f"llm_correction.{field_name}")
    if provider == LLMProvider.OPENCODE and not is_opencode_model(payload.get("cli_model")):
        errors.append("llm_correction.cli_model")
    elif uses_cli and "cli_model" in payload and not isinstance(payload["cli_model"], str):
        errors.append("llm_correction.cli_model")
    if uses_cli and "cli_timeout_seconds" in payload:
        value = payload["cli_timeout_seconds"]
        try:
            valid_timeout = (
                not isinstance(value, bool)
                and CLI_LLM_TIMEOUT_MIN <= float(value) <= CLI_LLM_TIMEOUT_MAX
            )
        except (TypeError, ValueError, OverflowError):
            valid_timeout = False
        if not valid_timeout:
            errors.append("llm_correction.cli_timeout_seconds")
    if "readable_format" in payload:
        # Bools are the pre-style payload shape (true -> "email").
        value = payload["readable_format"]
        if not isinstance(value, bool) and value not in READABLE_FORMAT_STYLES:
            errors.append("llm_correction.readable_format")
    if "glossary" in payload:
        errors.extend(_validate_glossary(payload["glossary"]))
    return errors


def _validate_glossary(value: object) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(term, str) or not term.strip() for term in value
    ):
        return ["llm_correction.glossary"]
    return []


def _string_list_table(value: object) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        return {}
    table: dict[str, list[str]] = {}
    for key, raw_values in value.items():
        if isinstance(raw_values, list):
            table[str(key)] = [str(item) for item in raw_values]
        else:
            table[str(key)] = [str(raw_values)]
    return table


def _validation_error_payload(error: CorrectionValidationError) -> dict[str, Any]:
    return {
        "section": error.section,
        "key": error.key,
        "index": error.index,
        "pattern": error.pattern,
        "message": error.message,
    }
