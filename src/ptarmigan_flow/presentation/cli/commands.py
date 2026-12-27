"""CLI entrypoint for ptarmigan-flow."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from ptarmigan_flow.app_bundle import (
    APP_BUNDLE_IDENTIFIER,
    ENV_BOOTSTRAP_SCRIPT,
    ENV_LIBEXEC,
    ENV_PYTHON,
    ENV_UV,
    ENV_VAR_DIR,
    app_bundle_executable_path,
    default_app_bundle_path,
    get_app_bundle_codesign_info,
    install_app_bundle_from_env,
)
from ptarmigan_flow.app_daemon_controller import build_daemon
from ptarmigan_flow.application.use_cases.llm_runtime import (
    build_llm_settings_from_config as build_llm_settings_from_config_use_case,
)
from ptarmigan_flow.application.use_cases.llm_runtime import (
    build_runtime_post_processor as build_runtime_post_processor_use_case,
)
from ptarmigan_flow.application.use_cases.llm_runtime import (
    launchd_llm_enabled_override_from_env as launchd_llm_enabled_override_from_env_use_case,
)
from ptarmigan_flow.application.use_cases.llm_runtime import (
    launchd_llm_enabled_override_from_payload as launchd_llm_enabled_override_from_payload_use_case,
)
from ptarmigan_flow.application.use_cases.llm_runtime import (
    llm_enabled_for_this_run as llm_enabled_for_this_run_use_case,
)
from ptarmigan_flow.application.use_cases.llm_runtime import (
    normalize_optional_secret as normalize_optional_secret_use_case,
)
from ptarmigan_flow.application.use_cases.llm_runtime import (
    parse_bool_token as parse_bool_token_use_case,
)
from ptarmigan_flow.application.use_cases.llm_runtime import (
    runtime_language_from_config as runtime_language_from_config_use_case,
)
from ptarmigan_flow.application.use_cases.llm_runtime import (
    should_enable_llm_correction_for_this_run as should_enable_llm_correction_for_this_run_use_case,
)
from ptarmigan_flow.application.use_cases.load_corrections import (
    load_corrections_with_diagnostics as load_corrections_with_diagnostics_use_case,
)
from ptarmigan_flow.config import (
    CLI_LLM_PROVIDERS,
    CLI_LLM_TIMEOUT_MAX,
    CLI_LLM_TIMEOUT_MIN,
    AppConfig,
    HaasTranscriptMode,
    InputDevicePolicy,
    LLMProvider,
    VLLMStartupPreset,
    default_config_path,
    is_opencode_model,
    load_config,
    validate_recording_start_sound_volume,
    write_config,
)
from ptarmigan_flow.launchd import (
    LAUNCH_AGENT_LABEL,
    consume_restart_permission_suppression,
    install_launch_agent,
    launch_agent_log_paths,
    launch_agent_path,
    read_launch_agent_plist,
    resolve_launch_agent_program_prefix,
    restart_launch_agent,
    uninstall_launch_agent,
)
from ptarmigan_flow.logging_setup import configure_logging
from ptarmigan_flow.permissions import (
    PermissionReport,
    check_all_permissions,
    check_permissions_in_launchd_context,
    format_permission_guidance,
    recommended_permission_target,
    request_accessibility_permission,
    request_all_permissions,
    request_input_monitoring_permission,
    request_microphone_permission,
    reset_app_bundle_tcc,
)
from ptarmigan_flow.stt import availability, model_download
from ptarmigan_flow.stt.factory import create_stt_backend, parse_stt_model
from ptarmigan_flow.stt.haas_runtime import SpeechCppRuntime, find_speech_executable
from ptarmigan_flow.stt.haas_worker import worker_idle_seconds
from ptarmigan_flow.stt.model_catalog import (
    CatalogEntry,
    search_hub_models,
    verified_model_entries,
)
from ptarmigan_flow.stt.model_families import (
    GRANITE_HF_MODEL_ID,
    WHISPER_HF_MODEL_ID,
    resolve_runtime_model_id,
    validate_stt_language,
)
from ptarmigan_flow.stt.tinyasr_artifact import (
    tinyasr_token_after_language_change,
    tinyasr_token_for_language,
    tinyasr_token_language,
)
from ptarmigan_flow.text_processing.interfaces import TextPostProcessor
from ptarmigan_flow.text_processing.llm import LLMPostProcessor

LOGGER = logging.getLogger(__name__)
_CLI_LLM_PRIVACY_NOTE = "Agent CLIs may send transcripts and glossary terms to a cloud service."
_OPENCODE_SETUP = (
    "OpenCode 1.19.0 requires a provider API key already saved in OpenCode. "
    "Use a model in provider/model format. Correction runs with isolated settings."
)
_ANSI_YELLOW = "\x1b[33m"
_ANSI_GREEN = "\x1b[32m"
_ANSI_RESET = "\x1b[0m"
_HOMEBREW_UPDATE_FORMULA = "ptarmigan-flow"
_HOMEBREW_RUNTIME_ENV_KEYS = (
    ENV_BOOTSTRAP_SCRIPT,
    ENV_LIBEXEC,
    ENV_VAR_DIR,
    ENV_PYTHON,
    ENV_UV,
)


def _resolve_app_version() -> str:
    try:
        return package_version("ptarmigan-flow")
    except PackageNotFoundError:
        return "0.0.0.dev0"


def _resolve_config_path(path_value: str | None) -> Path:
    if path_value:
        return Path(path_value).expanduser()
    return default_config_path()


def _load_corrections_with_diagnostics(
    config: object,
    *,
    config_path: Path,
) -> tuple[object | None, str | None]:
    return load_corrections_with_diagnostics_use_case(
        config,
        config_path=config_path,
    )


def _normalize_optional_secret(value: object) -> str | None:
    return normalize_optional_secret_use_case(value)


def _parse_bool_token(value: object) -> bool | None:
    return parse_bool_token_use_case(value)


def _launchd_llm_enabled_override_from_payload(payload: object) -> bool | None:
    return launchd_llm_enabled_override_from_payload_use_case(payload)


def _launchd_llm_enabled_override_from_env() -> bool | None:
    return launchd_llm_enabled_override_from_env_use_case()


def _format_optional_bool(value: bool | None) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "<unset>"


def _runtime_language_from_config(config: object) -> str:
    return runtime_language_from_config_use_case(config)


def _build_llm_settings_from_config(
    config: object,
    llm_cfg: object,
) -> object | None:
    return build_llm_settings_from_config_use_case(config, llm_cfg)


def _stt_model_from_config(config: object) -> str:
    stt_cfg = getattr(config, "stt", None)
    token = str(getattr(stt_cfg, "model", "")).strip()
    if not token:
        raise ValueError("stt.model is empty")
    return token


def _is_moonshine_stt_model(config: object) -> bool:
    prefix, _model_id = parse_stt_model(_stt_model_from_config(config))
    return prefix == "moonshine"


def _is_vllm_stt_model(config: object) -> bool:
    prefix, _model_id = parse_stt_model(_stt_model_from_config(config))
    return prefix == "vllm"


def _is_mlx_stt_model(config: object) -> bool:
    prefix, _model_id = parse_stt_model(_stt_model_from_config(config))
    return prefix == "mlx"


def _is_voxtral_stt_model(config: object) -> bool:
    prefix, _model_id = parse_stt_model(_stt_model_from_config(config))
    return prefix == "voxtral"


def _is_granite_stt_model(config: object) -> bool:
    prefix, _model_id = parse_stt_model(_stt_model_from_config(config))
    return prefix == "granite"


def _supports_ansi_styles() -> bool:
    return _supports_ansi_for_stream(sys.stdout)


def _supports_ansi_styles_stderr() -> bool:
    return _supports_ansi_for_stream(sys.stderr)


def _supports_ansi_for_stream(stream: object) -> bool:
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty) or not isatty():
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    term = str(os.environ.get("TERM", "")).strip().lower()
    if term in {"", "dumb"}:
        return False
    return True


def _dim(text: str) -> str:
    if not _supports_ansi_styles():
        return text
    return f"\x1b[2m{text}\x1b[0m"


def _yellow(text: str, *, stderr: bool = False) -> str:
    if stderr:
        if not _supports_ansi_styles_stderr():
            return text
    else:
        if not _supports_ansi_styles():
            return text
    return f"{_ANSI_YELLOW}{text}{_ANSI_RESET}"


def _green(text: str, *, stderr: bool = False) -> str:
    if stderr:
        if not _supports_ansi_styles_stderr():
            return text
    else:
        if not _supports_ansi_styles():
            return text
    return f"{_ANSI_GREEN}{text}{_ANSI_RESET}"


def _display_value(value: object) -> str:
    if value is None:
        return "<unset>"
    text = str(value)
    if text == "":
        return "<empty>"
    return text


def _display_secret(value: str | None) -> str:
    if value:
        return "<SET>"
    return "<unset>"


def _format_prompt(
    label: str,
    default_display: str,
    *,
    current_display: str | None = None,
    suffix: str | None = None,
) -> str:
    current = current_display if current_display is not None else default_display
    prompt = f"{label} [{default_display}] {_dim(f'(current: {current})')}"
    if suffix:
        prompt += f" {suffix}"
    return f"{prompt}: "


def _print_keep(value_display: str) -> None:
    print(_dim(f"keep: {value_display}"))


def _prompt_text(label: str, default: str) -> str:
    raw = input(
        _format_prompt(
            label,
            default,
            current_display=_display_value(default),
        )
    ).strip()
    if raw == "":
        _print_keep(_display_value(default))
        return default
    return raw


def _prompt_optional_text(label: str, default: str | None) -> str | None:
    default_display = "" if default is None else default
    raw = input(
        _format_prompt(
            label,
            default_display,
            current_display=_display_value(default),
            suffix="(Enter to keep, '-' to unset)",
        )
    ).strip()
    if raw == "":
        _print_keep(_display_value(default))
        return default
    if raw == "-":
        return None
    return raw


def _prompt_optional_secret(label: str, default: str | None) -> str | None:
    default_display = "<SET>" if default else ""
    raw = input(
        _format_prompt(
            label,
            default_display,
            current_display=_display_secret(default),
            suffix="(Enter to keep, '-' to unset)",
        )
    ).strip()
    if raw == "":
        _print_keep(_display_secret(default))
        return default
    if raw == "-":
        return None
    return raw


def _prompt_bool(label: str, default: bool) -> bool:
    suffix = "Y/n" if default else "y/N"
    while True:
        raw = (
            input(
                _format_prompt(
                    label,
                    suffix,
                    current_display=str(default).lower(),
                )
            )
            .strip()
            .lower()
        )
        if raw == "":
            _print_keep(str(default).lower())
            return default
        if raw in {"y", "yes", "true", "1", "on"}:
            return True
        if raw in {"n", "no", "false", "0", "off"}:
            return False
        print("Please enter y or n.")


def _prompt_choice(label: str, default: str, choices: list[str]) -> str:
    if not choices:
        raise ValueError("choices must not be empty")

    allowed = {choice.lower(): choice for choice in choices}
    default_index = 1
    for idx, choice in enumerate(choices, start=1):
        if choice == default:
            default_index = idx
            break

    while True:
        print(f"{label} {_dim(f'(current: {default})')}")
        for idx, choice in enumerate(choices, start=1):
            marker = _dim(" (current)") if choice == default else ""
            print(f"  {idx}. {choice}{marker}")

        raw = input(f"Select number [{default_index}]: ").strip()
        if raw == "":
            _print_keep(default)
            return default
        if raw.isdigit():
            selected = int(raw)
            if 1 <= selected <= len(choices):
                return choices[selected - 1]
            print(f"Please choose a number between 1 and {len(choices)}.")
            continue
        choice = allowed.get(raw.lower())
        if choice is not None:
            return choice
        print(f"Please choose a number between 1 and {len(choices)}.")


def _prompt_choice_with_descriptions(
    label: str,
    default: str,
    choices: list[tuple[str, str]],
    *,
    note: str | None = None,
) -> str:
    if not choices:
        raise ValueError("choices must not be empty")

    values = [value for value, _description in choices]
    allowed = {value.lower(): value for value in values}
    default_index = 1
    for idx, value in enumerate(values, start=1):
        if value == default:
            default_index = idx
            break

    while True:
        print(f"{label} {_dim(f'(current: {default})')}")
        if note:
            print(_dim(note))
        for idx, (value, description) in enumerate(choices, start=1):
            marker = _dim(" (current)") if value == default else ""
            print(f"  {idx}. {value}{marker}")
            print(f"     {description}")

        raw = input(f"Select number [{default_index}]: ").strip()
        if raw == "":
            _print_keep(default)
            return default
        if raw.isdigit():
            selected = int(raw)
            if 1 <= selected <= len(choices):
                return values[selected - 1]
            print(f"Please choose a number between 1 and {len(choices)}.")
            continue
        choice = allowed.get(raw.lower())
        if choice is not None:
            return choice
        print(f"Please choose a number between 1 and {len(choices)}.")


def _prompt_int(
    label: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    while True:
        raw = input(
            _format_prompt(
                label,
                str(default),
                current_display=str(default),
            )
        ).strip()
        if raw == "":
            value = default
        else:
            try:
                value = int(raw)
            except ValueError:
                print("Please enter an integer.")
                continue
        if minimum is not None and value < minimum:
            print(f"Please enter a value >= {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"Please enter a value <= {maximum}.")
            continue
        if raw == "":
            _print_keep(str(default))
        return value


def _prompt_float(
    label: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    while True:
        raw = input(
            _format_prompt(
                label,
                str(default),
                current_display=str(default),
            )
        ).strip()
        if raw == "":
            value = default
        else:
            try:
                value = float(raw)
            except ValueError:
                print("Please enter a number.")
                continue
        if not math.isfinite(value):
            print("Please enter a finite number.")
            continue
        if minimum is not None and value < minimum:
            print(f"Please enter a value >= {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"Please enter a value <= {maximum}.")
            continue
        if raw == "":
            _print_keep(str(default))
        return value


def _prompt_input_device(default: int | str | None) -> int | str | None:
    default_display = "" if default is None else str(default)
    raw = input(
        _format_prompt(
            "audio.input_device",
            default_display,
            current_display=_display_value(default),
            suffix="(name/index, Enter to keep, '-' to unset)",
        )
    ).strip()
    if raw == "":
        _print_keep(_display_value(default))
        return default
    if raw == "-":
        return None
    if raw.lstrip("-").isdigit():
        return int(raw)
    return raw


def _prompt_input_device_policy(default: object) -> str:
    default_text = str(getattr(default, "value", default)).strip().lower()
    choices = [member.value for member in InputDevicePolicy]
    if default_text not in choices:
        default_text = InputDevicePolicy.PLAYBACK_FRIENDLY.value
    return _prompt_choice("audio.input_device_policy", default_text, choices)


def _prompt_vllm_startup_preset(default: object) -> str:
    default_text = str(getattr(default, "value", default)).strip().lower()
    choices = [
        (
            VLLMStartupPreset.OFF.value,
            "Current behavior. No startup optimization; safest steady-state behavior.",
        ),
        (
            VLLMStartupPreset.BALANCED.value,
            "Faster cold start. Small steady-state tradeoff.",
        ),
        (
            VLLMStartupPreset.FASTEST.value,
            "Shortest cold start. Largest steady-state tradeoff.",
        ),
    ]
    values = [value for value, _description in choices]
    if default_text not in values:
        default_text = VLLMStartupPreset.OFF.value
    return _prompt_choice_with_descriptions(
        "stt.vllm.startup_preset",
        default_text,
        choices,
        note="Stored always. Used only when stt.model is vllm:...",
    )


def _query_input_devices() -> tuple[list[dict[str, Any]], int | None]:
    try:
        import sounddevice as sd
    except Exception as exc:
        raise RuntimeError(f"sounddevice is unavailable: {exc}") from exc

    try:
        raw_devices = sd.query_devices()
    except Exception as exc:
        raise RuntimeError(f"Failed to query audio devices: {exc}") from exc

    devices: list[dict[str, Any]] = []
    for index, device in enumerate(raw_devices):
        get_field = getattr(device, "get", None)
        if not callable(get_field):
            continue
        max_input_channels = int(get_field("max_input_channels", 0))
        if max_input_channels <= 0:
            continue
        name = str(get_field("name", f"Device {index}")).strip() or f"Device {index}"
        devices.append(
            {
                "index": index,
                "name": name,
                "max_input_channels": max_input_channels,
            }
        )

    default_input_index: int | None = None
    try:
        default_device = getattr(sd, "default", None)
        default_pair = getattr(default_device, "device", None)
        if isinstance(default_pair, (list, tuple)) and default_pair:
            default_candidate = default_pair[0]
            default_index = int(default_candidate)
            if default_index >= 0:
                default_input_index = default_index
    except Exception:
        default_input_index = None

    return devices, default_input_index


def _matches_configured_input_device(
    configured: int | str | None,
    *,
    index: int,
    name: str,
) -> bool:
    if configured is None:
        return False
    if isinstance(configured, int):
        return configured == index
    return configured == name


def _query_ollama_model_names(
    *,
    base_url: str,
    timeout_seconds: float,
    api_key: str | None,
) -> list[str]:
    base = base_url.rstrip("/") + "/"
    url = urljoin(base, "api/tags")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, method="GET", headers=headers)

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        raise RuntimeError(f"Ollama request failed (HTTP {exc.code})") from exc
    except URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"Ollama connection failed: {reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama request timed out") from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama endpoint returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Ollama endpoint returned unexpected payload")

    models = payload.get("models")
    if not isinstance(models, list):
        raise RuntimeError("Ollama response is missing 'models'")

    names: list[str] = []
    for item in models:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        names.append(name)
    return names


def _query_lmstudio_model_names(
    *,
    base_url: str,
    timeout_seconds: float,
    api_key: str | None,
) -> list[str]:
    base = base_url.rstrip("/") + "/"
    url = urljoin(base, "v1/models")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, method="GET", headers=headers)

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        raise RuntimeError(f"LM Studio request failed (HTTP {exc.code})") from exc
    except URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"LM Studio connection failed: {reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError("LM Studio request timed out") from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("LM Studio endpoint returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("LM Studio endpoint returned unexpected payload")

    models = payload.get("data")
    if not isinstance(models, list):
        raise RuntimeError("LM Studio response is missing 'data'")

    names: list[str] = []
    for item in models:
        if not isinstance(item, dict):
            continue
        name = str(item.get("id", "")).strip()
        if not name:
            continue
        names.append(name)
    return names


def _select_llm_model_and_save(
    *,
    config_path: Path,
    config: object,
    base_url: str,
    model_names: list[str],
) -> int:
    if not model_names:
        print(_yellow("Warning: No models were found.", stderr=True), file=sys.stderr)
        return 0

    llm_cfg = getattr(getattr(config, "text", None), "llm_correction", None)
    current_model = str(getattr(llm_cfg, "model", "")).strip()
    default_choice: int | None = None

    print(f"Config: {config_path}")
    print(f"Endpoint: {base_url}")
    print(f"Current text.llm_correction.model: {_display_value(current_model)}")
    print("Select model to save into config:")
    for menu_index, model_name in enumerate(model_names, start=1):
        marker = ""
        if model_name == current_model:
            marker = " (current)"
            default_choice = menu_index
        print(f"  {menu_index}. {model_name}{marker}")

    if default_choice is None:
        print(_yellow("Warning: current model is not in the available model list."))

    try:
        while True:
            prompt_default = "" if default_choice is None else str(default_choice)
            raw = input(f"Select number [{prompt_default}]: ").strip()
            if raw == "":
                if default_choice is None:
                    print("Please choose a number from the list.")
                    continue
                selected = default_choice
                _print_keep(str(default_choice))
            elif raw.isdigit():
                selected = int(raw)
            else:
                print(f"Please choose a number between 1 and {len(model_names)}.")
                continue

            if 1 <= selected <= len(model_names):
                break
            print(f"Please choose a number between 1 and {len(model_names)}.")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return 130

    config.text.llm_correction.model = model_names[selected - 1]
    write_config(config_path, config)
    print(_green(f"Updated config: {config_path}"))
    print(f"text.llm_correction.model = {config.text.llm_correction.model}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    del args
    print("Available list commands:")
    print("  devices    List audio input devices and save selected device to config")
    print("  model      List STT model presets and save selected model to config")
    print("  typing     List output typing modes and save selected mode to config")
    print("  ollama     List downloaded Ollama models")
    print("  lmstudio   List loaded LM Studio models")
    print("")
    print("Usage:")
    print("  pflow list devices")
    print("  pflow list model")
    print("  pflow list typing")
    print("  pflow list ollama")
    print("  pflow list lmstudio")
    return 0


def cmd_glossary(args: argparse.Namespace) -> int:
    del args
    print("Available glossary commands:")
    print("  list       List registered LLM correction glossary terms")
    print("  add        Add terms to the LLM correction glossary")
    print("  remove     Remove terms from the LLM correction glossary")
    print("")
    print("Usage:")
    print("  pflow glossary list")
    print("  pflow glossary add <term> [<term> ...]")
    print("  pflow glossary remove <term> [<term> ...]")
    return 0


def cmd_glossary_list(args: argparse.Namespace) -> int:
    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)
    terms = config.text.llm_correction.glossary
    if not terms:
        print("No glossary terms registered. Add one with `pflow glossary add <term>`.")
        return 0
    for term in terms:
        print(term)
    return 0


def cmd_glossary_add(args: argparse.Namespace) -> int:
    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)
    glossary = config.text.llm_correction.glossary
    added: list[str] = []
    invalid_count = 0
    for raw_term in args.terms:
        term = str(raw_term).strip()
        if not term:
            invalid_count += 1
            continue
        if term in glossary:
            print(_yellow(f"Already registered, skipped: {term}"))
            continue
        glossary.append(term)
        added.append(term)

    if invalid_count:
        print(
            f"Error: ignored {invalid_count} empty term(s); terms must not be blank.",
            file=sys.stderr,
        )
    if not added:
        print("No glossary terms were added.")
        return 1 if invalid_count else 0

    write_config(config_path, config)
    print(_green(f"Updated config: {config_path}"))
    for term in added:
        print(f"Added: {term}")
    return 0


def cmd_glossary_remove(args: argparse.Namespace) -> int:
    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)
    glossary = config.text.llm_correction.glossary
    removed: list[str] = []
    for raw_term in args.terms:
        term = str(raw_term).strip()
        if term and term in glossary:
            glossary.remove(term)
            removed.append(term)
        else:
            print(_yellow(f"Not registered, skipped: {term}"))

    if not removed:
        print("Error: no glossary terms were removed.", file=sys.stderr)
        return 1

    write_config(config_path, config)
    print(_green(f"Updated config: {config_path}"))
    for term in removed:
        print(f"Removed: {term}")
    return 0


def _huggingface_cache_hub_dir() -> Path:
    return model_download.huggingface_cache_hub_dir()


def _is_huggingface_model_downloaded(model_id: str) -> bool:
    return model_download.is_huggingface_repo_downloaded(model_id)


def _stt_model_downloaded_display(model_token: str) -> str:
    try:
        prefix, model_id = parse_stt_model(model_token)
    except ValueError:
        return "unknown"
    if prefix in {"haas", "kanaria", "tinyasr"}:
        return "yes" if model_download.is_model_downloaded(model_token) else "no"
    resolved_model_id = resolve_runtime_model_id(
        prefix=prefix,
        model_id=model_id,
        macos_arm64=_is_macos_arm64(),
    )
    if prefix in {"vllm", "mlx", "voxtral", "granite"}:
        return "yes" if _is_huggingface_model_downloaded(resolved_model_id) else "no"
    # moonshine-voice manages model cache internally.
    return "unknown"


def _stt_model_requires_startup_download(model_token: str) -> bool:
    return _stt_model_downloaded_display(model_token) == "no"


def _log_stt_startup_download_if_needed(model_token: str) -> None:
    if not _stt_model_requires_startup_download(model_token):
        return
    try:
        prefix, _model_id = parse_stt_model(model_token)
    except ValueError:
        return
    backend_label = {
        "granite": "Granite",
        "mlx": "MLX",
        "vllm": "vLLM",
        "voxtral": "Voxtral",
    }.get(prefix, prefix.upper())
    LOGGER.info(
        "Selected %s model is not downloaded yet; startup preflight will download it now",
        backend_label,
    )


def _emit_download_json(payload: dict[str, object]) -> None:
    print(json.dumps(payload), flush=True)


def cmd_download_model(args: argparse.Namespace) -> int:
    try:
        model_token = str(getattr(args, "model", "") or "").strip()
        if not model_token:
            config_path = _resolve_config_path(getattr(args, "config", None))
            model_token = _stt_model_from_config(load_config(config_path))

        prefix, _model_id = parse_stt_model(model_token)
        if prefix != "haas" and model_download.is_model_downloaded(model_token):
            _emit_download_json({"type": "done"})
            return 0

        def progress_callback(fraction: float | None, message: str) -> None:
            _emit_download_json(
                {
                    "type": "progress",
                    "fraction": None if fraction is None else float(fraction),
                    "message": str(message),
                }
            )

        model_download.download_model(model_token, progress_callback=progress_callback)
    except Exception as exc:
        _emit_download_json({"type": "error", "message": str(exc)})
        return 1
    _emit_download_json({"type": "done"})
    return 0


def _stt_model_entries(language: str, current_model: str = "") -> list[CatalogEntry]:
    """Verified presets; of the TinyASR models, only the configured language's and the current."""
    shown = {tinyasr_token_for_language(language), current_model}
    return [
        entry
        for entry in verified_model_entries()
        if entry.backend != "tinyasr" or entry.token in shown
    ]


def _stt_model_presets(language: str = "en", current_model: str = "") -> list[str]:
    return [entry.token for entry in _stt_model_entries(language, current_model)]


def _print_tinyasr_language_note(config: object) -> None:
    spoken = tinyasr_token_language(config.stt.model)
    if spoken and spoken != config.language.split("-", 1)[0].lower():
        print(
            _yellow(
                f"Note: {config.stt.model} recognizes only '{spoken}', but language = "
                f"'{config.language}'. Run `pflow config language` to change it."
            )
        )


def _cmd_list_model_hub_search(args: argparse.Namespace, query: str) -> int:
    backend = getattr(args, "backend", None)
    if not backend:
        print(
            _yellow(
                "Error: --hub-search requires --backend (granite|mlx|voxtral|vllm).",
                stderr=True,
            ),
            file=sys.stderr,
        )
        return 2

    limit = getattr(args, "limit", None) or 20
    try:
        hub_entries = search_hub_models(query, backend=backend, limit=limit)
    except RuntimeError as exc:
        print(_yellow(f"Warning: {exc}", stderr=True), file=sys.stderr)
        return 2

    if not hub_entries:
        print(f"No public Hugging Face Hub models matched query: {query}")
        return 0

    config_path = _resolve_config_path(args.config)
    if config_path.exists():
        current_model = _stt_model_from_config(load_config(config_path))
    else:
        current_model = AppConfig().stt.model
    default_choice: int | None = None

    print(f"Config: {config_path}")
    print(f"Current stt.model: {current_model}")
    print(f"Hugging Face Hub results for '{query}' (backend: {backend}):")
    for menu_index, entry in enumerate(hub_entries, start=1):
        marker = ""
        if entry.token == current_model:
            marker = " (current)"
            default_choice = menu_index
        downloaded_text = f" (downloaded: {_stt_model_downloaded_display(entry.token)})"
        print(f"  {menu_index}. {entry.token} [unverified Hub result]{downloaded_text}{marker}")

    if not _is_interactive_session():
        return 0

    print("Select STT model to save into config:")
    try:
        while True:
            prompt_default = "" if default_choice is None else str(default_choice)
            raw = input(f"Select number [{prompt_default}]: ").strip()
            if raw == "":
                if default_choice is None:
                    print("Please choose a number from the list.")
                    continue
                selected = default_choice
                _print_keep(str(default_choice))
            elif raw.isdigit():
                selected = int(raw)
            else:
                print(f"Please choose a number between 1 and {len(hub_entries)}.")
                continue

            if 1 <= selected <= len(hub_entries):
                break
            print(f"Please choose a number between 1 and {len(hub_entries)}.")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return 130

    selected_model = hub_entries[selected - 1].token
    try:
        parse_stt_model(selected_model)
    except ValueError as exc:
        print(_yellow(f"Warning: {exc}", stderr=True), file=sys.stderr)
        return 2

    config = load_config(config_path)
    config.stt.model = selected_model
    try:
        validate_stt_language(config.stt.model, config.language)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    write_config(config_path, config)
    print(_green(f"Updated config: {config_path}"))
    print(f"stt.model = {config.stt.model}")
    return 0


def cmd_list_model(args: argparse.Namespace) -> int:
    hub_query = getattr(args, "hub_search", None)
    if hub_query is not None:
        return _cmd_list_model_hub_search(args, hub_query)

    if not _is_interactive_session():
        print("`pflow list model` requires an interactive terminal.", file=sys.stderr)
        return 2

    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)
    current_model = _stt_model_from_config(config)

    model_choices = [*_stt_model_presets(config.language, current_model), "custom"]
    default_choice: int | None = None

    print(f"Config: {config_path}")
    print(f"Current stt.model: {current_model}")
    print(f"Current downloaded: {_stt_model_downloaded_display(current_model)}")
    print(
        _dim(
            "Hint: `pflow list model --hub-search <query> --backend <backend>` "
            "searches Hugging Face Hub."
        )
    )
    print("Select STT model to save into config:")
    for menu_index, model_name in enumerate(model_choices, start=1):
        marker = ""
        if model_name == current_model:
            marker = " (current)"
            default_choice = menu_index
        downloaded_text = ""
        verified_text = ""
        if model_name != "custom":
            verified_text = " [verified]"
            downloaded_text = f" (downloaded: {_stt_model_downloaded_display(model_name)})"
        print(f"  {menu_index}. {model_name}{verified_text}{downloaded_text}{marker}")

    if default_choice is None:
        print(_yellow("Warning: current stt.model is not in the preset list."))

    try:
        while True:
            prompt_default = "" if default_choice is None else str(default_choice)
            raw = input(f"Select number [{prompt_default}]: ").strip()
            if raw == "":
                if default_choice is None:
                    print("Please choose a number from the list.")
                    continue
                selected = default_choice
                _print_keep(str(default_choice))
            elif raw.isdigit():
                selected = int(raw)
            else:
                print(f"Please choose a number between 1 and {len(model_choices)}.")
                continue

            if 1 <= selected <= len(model_choices):
                break
            print(f"Please choose a number between 1 and {len(model_choices)}.")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return 130

    selected_model = model_choices[selected - 1]
    if selected_model == "custom":
        while True:
            token = _prompt_text(
                "stt.model.custom",
                current_model if default_choice is None else "",
            ).strip()
            try:
                parse_stt_model(token)
            except ValueError as exc:
                print(str(exc))
                continue
            selected_model = token
            break

    config.stt.model = selected_model
    try:
        validate_stt_language(config.stt.model, config.language)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    write_config(config_path, config)
    print(_green(f"Updated config: {config_path}"))
    print(f"stt.model = {config.stt.model}")
    _print_tinyasr_language_note(config)
    return 0


def cmd_list_typing(args: argparse.Namespace) -> int:
    if not _is_interactive_session():
        print("`pflow list typing` requires an interactive terminal.", file=sys.stderr)
        return 2

    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)
    output_cfg = getattr(config, "output", None)
    current_mode = str(getattr(output_cfg, "mode", "direct_typing")).strip().lower()
    mode_type = type(getattr(output_cfg, "mode", "direct_typing"))
    if hasattr(mode_type, "__members__"):
        mode_choices = [member.value for member in mode_type]
    else:
        mode_choices = ["direct_typing", "clipboard_paste"]

    default_choice: int | None = None
    print(f"Config: {config_path}")
    print(f"Current output.mode: {current_mode}")
    print("Select output mode to save into config:")
    for menu_index, mode_name in enumerate(mode_choices, start=1):
        marker = " (current)" if mode_name == current_mode else ""
        description = ""
        if mode_name == "direct_typing":
            description = " - type directly without clipboard"
        elif mode_name == "clipboard_paste":
            description = " - copy+paste via clipboard"
        print(f"  {menu_index}. {mode_name}{description}{marker}")
        if mode_name == current_mode:
            default_choice = menu_index

    if default_choice is None:
        print(_yellow("Warning: current output.mode is not in the mode list."))

    try:
        while True:
            prompt_default = "" if default_choice is None else str(default_choice)
            raw = input(f"Select number [{prompt_default}]: ").strip()
            if raw == "":
                if default_choice is None:
                    print("Please choose a number from the list.")
                    continue
                selected = default_choice
                _print_keep(str(default_choice))
            elif raw.isdigit():
                selected = int(raw)
            else:
                print(f"Please choose a number between 1 and {len(mode_choices)}.")
                continue

            if 1 <= selected <= len(mode_choices):
                break
            print(f"Please choose a number between 1 and {len(mode_choices)}.")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return 130

    selected_mode = mode_choices[selected - 1]
    try:
        output_cfg.mode = mode_type(selected_mode)
    except Exception:
        output_cfg.mode = selected_mode
    write_config(config_path, config)
    print(_green(f"Updated config: {config_path}"))
    print(f"output.mode = {output_cfg.mode}")
    return 0


def cmd_list_ollama(args: argparse.Namespace) -> int:
    if not _is_interactive_session():
        print("`pflow list ollama` requires an interactive terminal.", file=sys.stderr)
        return 2

    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)

    llm_cfg = getattr(getattr(config, "text", None), "llm_correction", None)
    if llm_cfg is None:
        print("Error: text.llm_correction is missing in config.", file=sys.stderr)
        return 2

    provider = str(getattr(llm_cfg, "provider", "")).strip().lower()
    if provider != "ollama":
        print(
            f'Error: `pflow list ollama` requires text.llm_correction.provider = "ollama" '
            f"(current: {provider or '<unset>'}).",
            file=sys.stderr,
        )
        return 2

    base_url = str(getattr(llm_cfg, "base_url", "")).strip()
    if not base_url:
        print("Error: text.llm_correction.base_url is empty.", file=sys.stderr)
        return 2
    timeout_seconds = float(getattr(llm_cfg, "timeout_seconds", 5.0))
    api_key = _normalize_optional_secret(getattr(llm_cfg, "api_key", None))

    try:
        model_names = _query_ollama_model_names(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
        )
    except Exception as exc:
        print(_yellow(f"Warning: {exc}", stderr=True), file=sys.stderr)
        return 2

    return _select_llm_model_and_save(
        config_path=config_path,
        config=config,
        base_url=base_url,
        model_names=model_names,
    )


def cmd_list_lmstudio(args: argparse.Namespace) -> int:
    if not _is_interactive_session():
        print("`pflow list lmstudio` requires an interactive terminal.", file=sys.stderr)
        return 2

    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)

    llm_cfg = getattr(getattr(config, "text", None), "llm_correction", None)
    if llm_cfg is None:
        print("Error: text.llm_correction is missing in config.", file=sys.stderr)
        return 2

    provider = str(getattr(llm_cfg, "provider", "")).strip().lower()
    if provider != "lmstudio":
        print(
            f'Error: `pflow list lmstudio` requires text.llm_correction.provider = "lmstudio" '
            f"(current: {provider or '<unset>'}).",
            file=sys.stderr,
        )
        return 2

    base_url = str(getattr(llm_cfg, "base_url", "")).strip()
    if not base_url:
        print("Error: text.llm_correction.base_url is empty.", file=sys.stderr)
        return 2
    timeout_seconds = float(getattr(llm_cfg, "timeout_seconds", 5.0))
    api_key = _normalize_optional_secret(getattr(llm_cfg, "api_key", None))

    try:
        model_names = _query_lmstudio_model_names(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
        )
    except Exception as exc:
        print(_yellow(f"Warning: {exc}", stderr=True), file=sys.stderr)
        return 2

    return _select_llm_model_and_save(
        config_path=config_path,
        config=config,
        base_url=base_url,
        model_names=model_names,
    )


def cmd_list_devices(args: argparse.Namespace) -> int:
    if not _is_interactive_session():
        print("`pflow list devices` requires an interactive terminal.", file=sys.stderr)
        return 2

    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)

    try:
        devices, default_input_index = _query_input_devices()
    except Exception as exc:
        print(_yellow(f"Warning: {exc}", stderr=True), file=sys.stderr)
        return 2

    current_input_device = getattr(getattr(config, "audio", None), "input_device", None)
    current_input_policy = str(
        getattr(getattr(config, "audio", None), "input_device_policy", "playback_friendly")
    )
    default_choice: int | None = 0 if current_input_device is None else None

    print(f"Config: {config_path}")
    print(f"Current audio.input_device: {_display_value(current_input_device)}")
    print(f"Current audio.input_device_policy: {current_input_policy}")
    print("Select input device to save into config:")
    current_marker = " (current)" if current_input_device is None else ""
    print(f"  0. system default (unset){current_marker}")
    for menu_index, device in enumerate(devices, start=1):
        index = int(device["index"])
        name = str(device["name"])
        max_input_channels = int(device["max_input_channels"])
        markers: list[str] = []
        if index == default_input_index:
            markers.append("default")
        if _matches_configured_input_device(current_input_device, index=index, name=name):
            markers.append("current")
            default_choice = menu_index
        marker_text = f" ({', '.join(markers)})" if markers else ""
        print(f"  {menu_index}. [{index}] {name} (inputs={max_input_channels}){marker_text}")

    if default_choice is None:
        print(
            _yellow("Warning: current audio.input_device is not in the detected input device list.")
        )

    try:
        while True:
            prompt_default = "" if default_choice is None else str(default_choice)
            raw = input(f"Select number [{prompt_default}]: ").strip()
            if raw == "":
                if default_choice is None:
                    print("Please choose a number from the list.")
                    continue
                selected = default_choice
                _print_keep(str(default_choice))
            elif raw.isdigit():
                selected = int(raw)
            else:
                print(f"Please choose a number between 0 and {len(devices)}.")
                continue

            if 0 <= selected <= len(devices):
                break
            print(f"Please choose a number between 0 and {len(devices)}.")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return 130

    if selected == 0:
        config.audio.input_device = None
    else:
        config.audio.input_device = str(devices[selected - 1]["name"])

    write_config(config_path, config)
    print(_green(f"Updated config: {config_path}"))
    print(f"audio.input_device = {_display_value(config.audio.input_device)}")
    return 0


def _is_interactive_session() -> bool:
    stdin = getattr(sys.stdin, "isatty", None)
    stdout = getattr(sys.stdout, "isatty", None)
    return bool(callable(stdin) and stdin() and callable(stdout) and stdout())


def _prompt_llm_correction_for_this_run(llm_cfg: object) -> bool:
    provider = str(getattr(llm_cfg, "provider", "")).strip().lower()
    if provider in CLI_LLM_PROVIDERS:
        print(_CLI_LLM_PRIVACY_NOTE)
    try:
        answer = input("Enable LLM post-correction for this run? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


def _prompt_launchd_llm_enabled(current: bool | None) -> bool:
    default = current if current is not None else False
    return _prompt_bool("Enable LLM correction for launchd runs", default)


def _preflight_llm_for_launchd(config: object) -> tuple[bool | None, str | None]:
    """Check HTTP providers. Return None for a CLI whose check is deferred."""
    llm_cfg = getattr(getattr(config, "text", None), "llm_correction", None)
    if llm_cfg is None:
        return False, "text.llm_correction is missing"
    settings = _build_llm_settings_from_config(config, llm_cfg)
    if settings is None:
        return False, "base_url/model is missing"
    if settings.provider in CLI_LLM_PROVIDERS:
        return None, None
    try:
        processor = LLMPostProcessor(settings)
        processor.preflight()
    except Exception as exc:
        return False, str(exc)
    return True, None


def _resolve_launchd_llm_enabled_override_for_command(
    *,
    current_override: bool | None,
    preflight_func: Callable[[], tuple[bool | None, str | None]],
) -> bool | None:
    if not _is_interactive_session():
        print(
            f"No TTY; keeping existing launchd LLM override: "
            f"{_format_optional_bool(current_override)}"
        )
        return current_override

    selected = _prompt_launchd_llm_enabled(current_override)
    if not selected:
        return False

    ok, reason = preflight_func()
    if ok is None:
        print(_CLI_LLM_PRIVACY_NOTE)
        print("Launchd LLM override set to true. The CLI first runs when correcting text.")
        return True
    if ok:
        print(
            _green(
                "LLM preflight succeeded during install/restart; launchd LLM override set to true."
            )
        )
        return True
    print(
        _yellow(
            "Warning: LLM preflight failed during install/restart; "
            "launchd LLM override set to false.",
            stderr=True,
        ),
        file=sys.stderr,
    )
    print(
        _yellow(
            "Warning: You selected YES, but it was switched to NO "
            "because the LLM endpoint was unreachable or invalid.",
            stderr=True,
        ),
        file=sys.stderr,
    )
    if reason:
        print(_yellow(f"Preflight detail: {reason}", stderr=True), file=sys.stderr)
    return False


def _should_enable_llm_correction_for_this_run(llm_cfg: object) -> bool:
    return should_enable_llm_correction_for_this_run_use_case(
        llm_cfg,
        is_interactive_session=_is_interactive_session,
        prompt_llm_for_this_run=lambda: _prompt_llm_correction_for_this_run(llm_cfg),
    )


def _llm_enabled_for_this_run(config: object) -> bool:
    llm_cfg = getattr(getattr(config, "text", None), "llm_correction", None)
    return llm_enabled_for_this_run_use_case(
        config,
        is_interactive_session=_is_interactive_session,
        prompt_llm_for_this_run=lambda: _prompt_llm_correction_for_this_run(llm_cfg),
    )


def _streaming_supported_by_output_mode(config: object) -> bool:
    output_cfg = getattr(config, "output", None)
    mode = str(getattr(output_cfg, "mode", "direct_typing")).strip().lower()
    return mode == "direct_typing"


def _build_runtime_post_processor(
    config: object,
    *,
    base_processor: TextPostProcessor,
    llm_enabled_override: bool | None = None,
) -> TextPostProcessor:
    llm_cfg = getattr(getattr(config, "text", None), "llm_correction", None)
    return build_runtime_post_processor_use_case(
        config,
        base_processor=base_processor,
        llm_enabled_override=llm_enabled_override,
        is_interactive_session=_is_interactive_session,
        prompt_llm_for_this_run=lambda: _prompt_llm_correction_for_this_run(llm_cfg),
        llm_processor_factory=LLMPostProcessor,
    )


def _format_secret_state(secret: str | None) -> str:
    if not secret:
        return "UNSET"
    return "SET"


def _prompt_stt_model(current: str, language: str) -> str:
    entries = _stt_model_entries(language, current)
    preset_tokens = [entry.token for entry in entries]
    choices = [(entry.token, f"{entry.description} [verified]") for entry in entries]
    choices.append(("custom", "Enter a custom <backend>:<model> token."))
    default = current if current in preset_tokens else "custom"
    selected = _prompt_choice_with_descriptions("stt.model", default, choices)
    if selected != "custom":
        return selected
    while True:
        token = _prompt_text("stt.model.custom", current if default == "custom" else "").strip()
        try:
            parse_stt_model(token)
        except ValueError as exc:
            print(str(exc))
            continue
        return token


def _prompt_haas_transcript_mode(
    current: HaasTranscriptMode = HaasTranscriptMode.INTENDED,
) -> HaasTranscriptMode:
    selected = _prompt_choice_with_descriptions(
        "stt.haas.transcript_mode",
        current.value,
        [
            ("intended", "Remove fillers and restarts; readable output."),
            ("verbatim", "Keep fillers and restarts as spoken."),
        ],
        note="Always stored. Used only when stt.model is haas:... Default: intended.",
    )
    return HaasTranscriptMode(selected)


def _prompt_language(current: str, *, allow_auto: bool = False) -> str:
    current_language = str(current).strip() or "en"
    builtins = [
        ("en", "English transcription/correction."),
        ("ja", "Japanese transcription/correction."),
        ("zh", "Chinese transcription/correction."),
    ]
    if allow_auto:
        builtins.append(("auto", "Haas: Japanese only, automatic language check."))
    choices = [*builtins, ("custom", "Enter another BCP 47 language code.")]
    builtin_values = [value for value, _description in builtins]
    default = current_language if current_language in builtin_values else "custom"
    selected = _prompt_choice_with_descriptions("language", default, choices)
    if selected != "custom":
        return selected

    custom_default = current_language if default == "custom" else ""
    while True:
        language = _prompt_text("language.custom", custom_default).strip()
        if not language:
            print("language must not be empty")
            continue
        if language.lower() == "auto" and not allow_auto:
            print("language='auto' is no longer supported; use an explicit value like 'ja' or 'en'")
            continue
        return language


def _edit_hotkey_section(config: object) -> None:
    config.hotkey.key = _prompt_text("hotkey.key", config.hotkey.key)


def _edit_audio_section(config: object) -> None:
    config.audio.sample_rate = _prompt_int("audio.sample_rate", config.audio.sample_rate, minimum=1)
    config.audio.channels = _prompt_int("audio.channels", config.audio.channels, minimum=1)
    config.audio.dtype = _prompt_text("audio.dtype", config.audio.dtype)
    config.audio.max_record_seconds = _prompt_int(
        "audio.max_record_seconds",
        config.audio.max_record_seconds,
        minimum=1,
    )
    config.audio.release_tail_seconds = _prompt_float(
        "audio.release_tail_seconds",
        float(config.audio.release_tail_seconds),
        minimum=0.0,
        maximum=1.0,
    )
    config.audio.hotkey_release_reconcile_seconds = _prompt_float(
        "audio.hotkey_release_reconcile_seconds",
        float(config.audio.hotkey_release_reconcile_seconds),
        minimum=0.0,
    )
    config.audio.hotkey_idle_reconcile_seconds = _prompt_float(
        "audio.hotkey_idle_reconcile_seconds",
        float(config.audio.hotkey_idle_reconcile_seconds),
        minimum=0.0,
    )
    config.audio.trailing_silence_seconds = _prompt_float(
        "audio.trailing_silence_seconds",
        float(config.audio.trailing_silence_seconds),
        minimum=0.0,
        maximum=1.0,
    )
    config.audio.input_device = _prompt_input_device(config.audio.input_device)
    selected_input_device_policy = _prompt_input_device_policy(config.audio.input_device_policy)
    config.audio.input_device_policy = type(config.audio.input_device_policy)(
        selected_input_device_policy
    )
    config.audio.recording_start_sound = _prompt_bool(
        "audio.recording_start_sound (play a sound when recording starts on macOS)",
        config.audio.recording_start_sound,
    )
    config.audio.recording_start_sound_volume = _prompt_float(
        "audio.recording_start_sound_volume (0.0–1.0)",
        config.audio.recording_start_sound_volume,
        minimum=0.0,
        maximum=1.0,
    )


def _edit_stt_section(config: object) -> None:
    config.stt.model = _prompt_stt_model(config.stt.model, config.language)
    _print_tinyasr_language_note(config)
    config.stt.idle_shutdown_seconds = _prompt_float(
        "stt.idle_shutdown_seconds",
        float(config.stt.idle_shutdown_seconds),
        minimum=0.0,
    )
    selected_vllm_startup_preset = _prompt_vllm_startup_preset(config.stt.vllm.startup_preset)
    config.stt.vllm.startup_preset = type(config.stt.vllm.startup_preset)(
        selected_vllm_startup_preset
    )
    if parse_stt_model(config.stt.model)[0] == "haas":
        config.stt.haas.transcript_mode = _prompt_haas_transcript_mode(
            config.stt.haas.transcript_mode
        )


def _edit_language_section(config: object) -> None:
    if config.stt.model.startswith("haas:"):
        config.language = _prompt_language(config.language, allow_auto=True)
        return
    while True:
        language = _prompt_language(config.language)
        if language == config.language:
            return
        model = tinyasr_token_after_language_change(config.stt.model, language)
        if model is not None:
            break
        print(
            f"TinyASR has no model for language {language!r}. Choose another language, or "
            "cancel and select another model with `pflow list model` first."
        )
    config.language = language
    if model != config.stt.model:
        config.stt.model = model
        print(f"stt.model = {model} (TinyASR follows the language)")
        if not model_download.is_model_downloaded(model):
            print(f"Download it with `pflow download-model --model {model}`.")


def _edit_model_section(config: object) -> None:
    config.model.device = _prompt_text("model.device", config.model.device)


def _edit_output_section(config: object) -> None:
    output_mode_choices = [mode.value for mode in type(config.output.mode)]
    selected_output_mode = _prompt_choice(
        "output.mode",
        config.output.mode.value,
        output_mode_choices,
    )
    config.output.mode = type(config.output.mode)(selected_output_mode)
    config.output.paste_shortcut = _prompt_text(
        "output.paste_shortcut",
        config.output.paste_shortcut,
    )


def _edit_runtime_section(config: object) -> None:
    config.runtime.log_level = _prompt_text("runtime.log_level", config.runtime.log_level)
    config.runtime.notify_on_error = _prompt_bool(
        "runtime.notify_on_error",
        bool(config.runtime.notify_on_error),
    )
    config.runtime.ui_enabled = _prompt_bool(
        "runtime.ui_enabled",
        bool(config.runtime.ui_enabled),
    )
    config.runtime.activity_indicator_enabled = _prompt_bool(
        "runtime.activity_indicator_enabled",
        bool(config.runtime.activity_indicator_enabled),
    )
    config.runtime.activity_indicator_margin_right = _prompt_int(
        "runtime.activity_indicator_margin_right",
        int(config.runtime.activity_indicator_margin_right),
        minimum=0,
    )
    config.runtime.activity_indicator_margin_bottom = _prompt_int(
        "runtime.activity_indicator_margin_bottom",
        int(config.runtime.activity_indicator_margin_bottom),
        minimum=0,
    )
    config.runtime.activity_indicator_size = _prompt_int(
        "runtime.activity_indicator_size",
        int(config.runtime.activity_indicator_size),
        minimum=16,
    )


def _edit_text_section(config: object) -> None:
    config.text.dictionary_path = _prompt_optional_text(
        "text.dictionary_path",
        config.text.dictionary_path,
    )

    llm = config.text.llm_correction
    llm_mode_choices = [mode.value for mode in type(llm.mode)]
    selected_llm_mode = _prompt_choice(
        "text.llm_correction.mode",
        llm.mode.value,
        llm_mode_choices,
    )
    llm.mode = type(llm.mode)(selected_llm_mode)

    known_llm_providers = [provider.value for provider in LLMProvider]
    current_llm_provider = str(llm.provider).strip().lower()
    provider_default = (
        current_llm_provider if current_llm_provider in known_llm_providers else "other"
    )
    print(
        "Opt-in CLI providers are Codex (codex), Claude Code (claude-code), "
        "and OpenCode (opencode)."
    )
    print(_CLI_LLM_PRIVACY_NOTE)
    selected_llm_provider = _prompt_choice(
        "text.llm_correction.provider",
        provider_default,
        known_llm_providers + ["other"],
    )
    if selected_llm_provider == "other":
        other_default = (
            current_llm_provider
            if current_llm_provider and current_llm_provider not in known_llm_providers
            else ""
        )
        while True:
            provider_other = _prompt_text(
                "text.llm_correction.provider_other",
                other_default,
            ).strip()
            if provider_other:
                llm.provider = provider_other
                break
            print("Provider cannot be empty.")
    else:
        llm.provider = selected_llm_provider
    provider = llm.provider.strip().lower()
    uses_cli = provider in CLI_LLM_PROVIDERS
    if uses_cli:
        if provider == LLMProvider.OPENCODE:
            print(_OPENCODE_SETUP)
            while True:
                model = _prompt_text("text.llm_correction.cli_model", llm.cli_model).strip()
                if is_opencode_model(model):
                    llm.cli_model = model
                    break
                print("Enter an OpenCode model in provider/model format.")
        else:
            print("An empty CLI model uses the CLI's built-in default with isolated settings.")
            llm.cli_model = (
                _prompt_optional_text("text.llm_correction.cli_model", llm.cli_model) or ""
            )
        llm.cli_timeout_seconds = _prompt_float(
            "text.llm_correction.cli_timeout_seconds",
            llm.cli_timeout_seconds,
            minimum=CLI_LLM_TIMEOUT_MIN,
            maximum=CLI_LLM_TIMEOUT_MAX,
        )
    else:
        llm.base_url = _prompt_text("text.llm_correction.base_url", llm.base_url)
        llm.model = _prompt_text("text.llm_correction.model", llm.model)
        llm.timeout_seconds = _prompt_float(
            "text.llm_correction.timeout_seconds",
            float(llm.timeout_seconds),
            minimum=0.5,
            maximum=5.0,
        )
    llm.max_input_chars = _prompt_int(
        "text.llm_correction.max_input_chars",
        int(llm.max_input_chars),
        minimum=50,
        maximum=5000,
    )
    if uses_cli:
        return
    llm.api_key = _prompt_optional_secret(
        "text.llm_correction.api_key",
        _normalize_optional_secret(llm.api_key),
    )
    llm.enabled_tools = _prompt_bool(
        "text.llm_correction.enabled_tools",
        bool(llm.enabled_tools),
    )


def _edit_all_config_sections(config: object) -> None:
    _edit_hotkey_section(config)
    _edit_audio_section(config)
    _edit_stt_section(config)
    _edit_language_section(config)
    _edit_model_section(config)
    _edit_output_section(config)
    _edit_runtime_section(config)
    _edit_text_section(config)


def _config_section_specs() -> list[tuple[str, str, Callable[[object], None]]]:
    return [
        ("hotkey", "Edit hotkey trigger settings", _edit_hotkey_section),
        ("audio", "Edit recording and input device settings", _edit_audio_section),
        ("language", "Edit transcription language", _edit_language_section),
        ("stt", "Edit STT backend and model settings", _edit_stt_section),
        ("model", "Edit model execution device", _edit_model_section),
        ("output", "Edit output typing and paste settings", _edit_output_section),
        ("runtime", "Edit runtime UI and logging settings", _edit_runtime_section),
        ("text", "Edit dictionary and LLM correction settings", _edit_text_section),
        ("all", "Edit the full config", _edit_all_config_sections),
    ]


def _config_section_help_items() -> list[tuple[str, str]]:
    return [(name, description) for name, description, _editor in _config_section_specs()]


def _resolve_config_section_editor(section_name: str) -> Callable[[object], None] | None:
    normalized = section_name.strip().lower()
    for name, _description, editor in _config_section_specs():
        if name == normalized:
            return editor
    return None


def _prompt_config_section() -> str:
    specs = _config_section_specs()
    names = [name for name, _description, _editor in specs]
    print("Select config section to edit:")
    for index, (name, description, _editor) in enumerate(specs, start=1):
        print(f"  {index}. {name} - {description}")
    while True:
        raw = input(f"Select number [1-{len(specs)}]: ").strip()
        if raw.isdigit():
            selected = int(raw)
            if 1 <= selected <= len(specs):
                return names[selected - 1]
        else:
            lowered = raw.lower()
            if lowered in names:
                return lowered
        print(f"Please choose a number between 1 and {len(specs)}.")


def _print_config_editor_intro(config_path: Path) -> None:
    print(f"Config: {config_path}")
    print("Press Enter to keep current values. Use '-' to unset optional fields.")
    print(_dim("(current: ...) and keep lines are shown in dim text."))
    print("")


def _run_config_editor(*, config_path: Path, section_name: str | None) -> int:
    config = load_config(config_path, allow_legacy_model_size=True)
    _print_config_editor_intro(config_path)
    try:
        selected_section = section_name or _prompt_config_section()
        if section_name is None:
            print("")
        editor = _resolve_config_section_editor(selected_section)
        if editor is None:
            print(f"Unknown config section: {selected_section}", file=sys.stderr)
            return 2
        editor(config)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return 130

    try:
        validate_stt_language(config.stt.model, config.language)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    write_config(config_path, config)
    print(f"Updated config: {config_path}")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    volume = getattr(args, "recording_start_sound_volume", None)
    if volume is not None:
        try:
            volume = validate_recording_start_sound_volume(volume)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        config_path = _resolve_config_path(args.config)
        config = load_config(config_path, allow_legacy_model_size=True)
        config.audio.recording_start_sound_volume = volume
        write_config(config_path, config)
        print(f"Updated config: {config_path}")
        return 0

    if not _is_interactive_session():
        print("`pflow config` requires an interactive terminal.", file=sys.stderr)
        return 2

    config_path = _resolve_config_path(getattr(args, "config", None))
    section_name = getattr(args, "config_target", None)
    return _run_config_editor(config_path=config_path, section_name=section_name)


def cmd_init(args: argparse.Namespace) -> int:
    if not _is_interactive_session():
        print("`pflow init` requires an interactive terminal.", file=sys.stderr)
        return 2

    config_path = _resolve_config_path(args.config)
    return _run_config_editor(config_path=config_path, section_name="all")


def _has_moonshine_backend() -> bool:
    return bool(find_spec("moonshine_voice"))


def _has_vllm_backend() -> bool:
    return bool(find_spec("vllm"))


def _has_websockets_backend() -> bool:
    return bool(find_spec("websockets"))


def _has_mlx_backend() -> bool:
    return bool(find_spec("mlx_whisper"))


def _is_macos_arm64() -> bool:
    machine = platform.machine().strip().lower()
    return sys.platform == "darwin" and machine in {"arm64", "aarch64"}


def _has_voxtral_mlx_backend() -> bool:
    return _is_macos_arm64() and bool(find_spec("voxmlx"))


def _has_voxtral_transformers_backend() -> bool:
    return (
        bool(find_spec("transformers"))
        and bool(find_spec("mistral_common"))
        and bool(find_spec("torch"))
    )


def _has_voxtral_backend() -> bool:
    if _is_macos_arm64():
        return _has_voxtral_mlx_backend()
    return _has_voxtral_transformers_backend()


def _has_granite_mlx_backend() -> bool:
    return _is_macos_arm64() and bool(find_spec("mlx_audio"))


def _has_granite_transformers_backend() -> bool:
    return bool(find_spec("transformers")) and bool(find_spec("torch"))


def _has_granite_backend() -> bool:
    if _is_macos_arm64():
        return _has_granite_mlx_backend()
    return _has_granite_transformers_backend()


def _backend_guidance() -> str:
    return "Moonshine backend package is missing. Install dependencies and run `uv sync` again."


def _vllm_backend_guidance(missing: list[str]) -> str:
    missing_text = ", ".join(sorted(missing))
    machine = platform.machine().strip().lower()
    if sys.platform == "darwin" and machine in {"arm64", "aarch64"}:
        return (
            f"vLLM backend dependencies are missing ({missing_text}). "
            "Local vLLM is not currently available on macOS arm64 in this environment. "
            f"Use stt.model=granite:{GRANITE_HF_MODEL_ID}, "
            f"stt.model=mlx:{WHISPER_HF_MODEL_ID} "
            "(for example: `pflow list model`), "
            "or use stt.model=moonshine:base, or run vLLM on a Linux host."
        )
    return (
        f"vLLM backend dependencies are missing ({missing_text}). "
        "Install them (example: `uv add vllm websockets`) or switch stt.model to moonshine:base."
    )


def _mlx_backend_guidance() -> str:
    return (
        "MLX backend dependency is missing (mlx-whisper). "
        "Install it (example: `uv add mlx-whisper`) or switch stt.model to moonshine:base."
    )


def _voxtral_backend_guidance() -> str:
    if _is_macos_arm64():
        return (
            "Voxtral backend dependencies are missing. "
            "On macOS arm64, install voxmlx (example: `uv add voxmlx`) "
            "or switch stt.model to moonshine:base."
        )
    return (
        "Voxtral backend dependencies are missing. "
        'Install them (example: `uv add --upgrade transformers "mistral-common[audio]"`) '
        "or switch stt.model to moonshine:base."
    )


def _granite_backend_guidance() -> str:
    if _is_macos_arm64():
        return (
            "Granite backend dependencies are missing. "
            "On macOS arm64, install mlx-audio (example: `uv add mlx-audio`) "
            "or switch stt.model to moonshine:base."
        )
    return (
        "Granite backend dependencies are missing. "
        "Install them (example: `uv add --upgrade transformers torch`) "
        "or switch stt.model to moonshine:base."
    )


def _format_command(command: list[str]) -> str:
    return " ".join(command)


def _is_homebrew_managed_runtime() -> bool:
    return all(str(os.environ.get(key, "")).strip() for key in _HOMEBREW_RUNTIME_ENV_KEYS)


def _resolve_brew_path() -> str | None:
    return shutil.which("brew")


def _resolve_update_helper_command() -> str | None:
    for candidate in ("pflow", "ptarmigan-flow"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _derive_launch_agent_config_path(
    launchd_payload: dict[str, object] | None,
) -> Path | None:
    if not isinstance(launchd_payload, dict):
        return None

    program_args = launchd_payload.get("ProgramArguments")
    if not isinstance(program_args, list):
        return None

    parts = [str(part) for part in program_args]
    try:
        run_index = parts.index("run")
    except ValueError:
        return None

    run_args = parts[run_index + 1 :]
    for idx, token in enumerate(run_args):
        if token == "--config" and idx + 1 < len(run_args):
            value = str(run_args[idx + 1]).strip()
            if value:
                return Path(value).expanduser()
        if token.startswith("--config="):
            value = token.split("=", 1)[1].strip()
            if value:
                return Path(value).expanduser()
    return None


def _file_digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _app_bundle_state(bundle_path: Path) -> tuple[str | None, str | None, str | None]:
    executable_path = app_bundle_executable_path(bundle_path)
    info_plist_path = bundle_path / "Contents" / "Info.plist"
    metadata_path = bundle_path / "Contents" / "Resources" / "bootstrap.json"
    return (
        _file_digest(executable_path),
        _file_digest(info_plist_path),
        _file_digest(metadata_path),
    )


def _install_or_update_app_bundle_for_refresh() -> tuple[Path | None, bool]:
    bundle_path = default_app_bundle_path()
    before = _app_bundle_state(bundle_path)
    installed = install_app_bundle_from_env(bundle_path)
    if installed is None:
        return None, False
    after = _app_bundle_state(installed)
    return installed, before != after


def _report_app_bundle_install(bundle_path: Path) -> None:
    print(_green(f"Installed app bundle: {bundle_path}"))


def _reset_app_bundle_permissions() -> None:
    tcc_reset_ok = reset_app_bundle_tcc(APP_BUNDLE_IDENTIFIER)
    if tcc_reset_ok:
        print(
            _green(
                "TCC permissions reset for PtarmiganFlow.app. "
                "Re-grant Accessibility and Input Monitoring in "
                "System Settings -> Privacy & Security."
            )
        )
        return

    print(
        _yellow(
            "Warning: could not reset TCC permissions automatically. "
            "If Accessibility or Input Monitoring appear stale, "
            "remove and re-add PtarmiganFlow manually in System Settings.",
            stderr=True,
        ),
        file=sys.stderr,
    )


def _refresh_launch_agent_after_update(
    launchd_payload: dict[str, object] | None,
) -> int:
    helper_command = _resolve_update_helper_command()
    if helper_command is None:
        print(
            _yellow(
                "Warning: ptarmigan-flow was updated, but the installed CLI wrapper "
                "could not be found for launch agent refresh.",
                stderr=True,
            ),
            file=sys.stderr,
        )
        print(
            "Run `pflow install-launch-agent --no-request-permissions "
            "--allow-missing-permissions --no-install-app-bundle` to refresh it.",
            file=sys.stderr,
        )
        return 2

    refresh_command = [
        helper_command,
        "_refresh-launch-agent-after-update",
    ]

    try:
        result = subprocess.run(
            refresh_command,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except OSError as exc:
        print(
            _yellow(
                "Warning: ptarmigan-flow was updated, but refreshing the installed "
                "launch agent failed.",
                stderr=True,
            ),
            file=sys.stderr,
        )
        print(str(exc), file=sys.stderr)
        print(
            f"Run `{_format_command(refresh_command)}` to refresh it manually.",
            file=sys.stderr,
        )
        return 2

    if result.returncode == 0:
        return 0

    print(
        _yellow(
            "Warning: ptarmigan-flow was updated, but refreshing the installed "
            "launch agent failed.",
            stderr=True,
        ),
        file=sys.stderr,
    )
    print(
        f"Run `{_format_command(refresh_command)}` to refresh it manually.",
        file=sys.stderr,
    )
    return 2


def cmd_refresh_launch_agent_after_update(args: argparse.Namespace) -> int:
    del args
    if not _is_homebrew_managed_runtime():
        print(
            "Launch agent refresh is unavailable in this context. "
            "Run this via Homebrew-installed `pflow`.",
            file=sys.stderr,
        )
        return 2

    launchd_payload = read_launch_agent_plist()
    if launchd_payload is None:
        print("Launch agent is not installed.")
        return 0

    config_path = _derive_launch_agent_config_path(launchd_payload) or default_config_path()
    llm_enabled_override = _launchd_llm_enabled_override_from_payload(launchd_payload)

    bundle_path, bundle_changed = _install_or_update_app_bundle_for_refresh()
    if bundle_path is not None:
        _report_app_bundle_install(bundle_path)
        if bundle_changed:
            _reset_app_bundle_permissions()

    try:
        if llm_enabled_override is None:
            plist_path = install_launch_agent(config_path)
        else:
            plist_path = install_launch_agent(
                config_path,
                llm_enabled_override=llm_enabled_override,
            )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(_green(f"Installed launch agent: {plist_path}"))
    launchd_override_text = _format_optional_bool(llm_enabled_override)
    if llm_enabled_override is True:
        print(_green(f"Launchd LLM enabled override: {launchd_override_text}"))
    else:
        print(f"Launchd LLM enabled override: {launchd_override_text}")
    return 0


def _format_launchd_permission_guidance(
    report: PermissionReport,
    *,
    target_executable: str | None,
) -> str:
    lines = [
        "Missing macOS permissions detected for launchd runtime:",
        *[f"- {item}" for item in report.missing],
        "",
        "Open: System Settings -> Privacy & Security",
        "Then enable this app in:",
        "- Accessibility",
        "- Input Monitoring",
        "- Microphone",
    ]
    if target_executable:
        lines.extend(
            [
                "",
                f"Launchd target executable: {target_executable}",
            ]
        )
    lines.extend(
        [
            "",
            "If the app does not appear in Input Monitoring, rerun "
            "`ptarmigan-flow install-launch-agent --request-permissions`.",
        ]
    )
    return "\n".join(lines)


def _remove_stale_pyc_modules(module_names: list[str]) -> None:
    """Delete stale .pyc files for modules that no longer exist as source.

    Scans the installed ptarmigan_flow package directory (works for both
    development editable installs and Homebrew installs).
    """
    import ptarmigan_flow as _pkg

    pkg_dir = Path(_pkg.__file__).parent
    removed = 0
    for cache_dir in pkg_dir.rglob("__pycache__"):
        for name in module_names:
            for pyc in cache_dir.glob(f"{name}*.pyc"):
                try:
                    pyc.unlink()
                    LOGGER.debug("Removed stale pyc: %s", pyc)
                    removed += 1
                except OSError:
                    pass
    if removed:
        LOGGER.info("Removed %d stale pyc file(s) from package cache", removed)


def cmd_run(args: argparse.Namespace) -> int:
    _remove_stale_pyc_modules(["terminal_handoff"])

    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)
    configure_logging(config.runtime.log_level)

    correction_result, correction_error = _load_corrections_with_diagnostics(
        config,
        config_path=config_path,
    )
    if correction_error is not None:
        LOGGER.error("Failed to load transcription correction dictionary: %s", correction_error)
        return 5
    assert correction_result is not None
    for warning in correction_result.warnings:
        LOGGER.warning(warning.message)
    if correction_result.loaded:
        LOGGER.info(
            _green(
                "Transcription correction dictionary loaded: "
                "path=%s exact=%d regex=%d disabled_regex=%d",
                stderr=True,
            ),
            correction_result.path,
            correction_result.rules.exact_count,
            correction_result.rules.regex_count,
            correction_result.disabled_regex_count,
        )

    try:
        if _is_moonshine_stt_model(config) and not _has_moonshine_backend():
            LOGGER.error(_backend_guidance())
            return 3
        if _is_vllm_stt_model(config):
            LOGGER.info(
                "Selected vLLM model downloaded: %s",
                _stt_model_downloaded_display(_stt_model_from_config(config)),
            )
            missing: list[str] = []
            if not _has_vllm_backend():
                missing.append("vllm")
            if not _has_websockets_backend():
                missing.append("websockets")
            if missing:
                _, model_id = parse_stt_model(_stt_model_from_config(config))
                if model_id == "mistralai/Voxtral-Mini-4B-Realtime-2602" and _has_voxtral_backend():
                    LOGGER.warning(_vllm_backend_guidance(missing))
                    LOGGER.warning("Using local Voxtral backend for this run instead of vLLM")
                    config.stt.model = f"voxtral:{model_id}"
                else:
                    LOGGER.error(_vllm_backend_guidance(missing))
                    return 3
        if _is_voxtral_stt_model(config):
            LOGGER.info(
                "Selected Voxtral model downloaded: %s",
                _stt_model_downloaded_display(_stt_model_from_config(config)),
            )
            if not _has_voxtral_backend():
                LOGGER.error(_voxtral_backend_guidance())
                return 3
        if _is_granite_stt_model(config):
            LOGGER.info(
                "Selected Granite model downloaded: %s",
                _stt_model_downloaded_display(_stt_model_from_config(config)),
            )
            if not _has_granite_backend():
                LOGGER.error(_granite_backend_guidance())
                return 3
        if _is_mlx_stt_model(config):
            LOGGER.info(
                "Selected MLX model downloaded: %s",
                _stt_model_downloaded_display(_stt_model_from_config(config)),
            )
            if not _has_mlx_backend():
                LOGGER.error(_mlx_backend_guidance())
                return 3
    except Exception as exc:
        LOGGER.error("Invalid stt.model configuration: %s", exc)
        return 2

    report = check_all_permissions()
    in_launchd_context = os.environ.get("XPC_SERVICE_NAME") == LAUNCH_AGENT_LABEL
    suppressed_after_restart = in_launchd_context and consume_restart_permission_suppression()
    if in_launchd_context and not report.all_granted:
        if suppressed_after_restart:
            LOGGER.info("Skipping permission request once after restart-launch-agent")
        else:
            # Trigger prompts from daemon context so launchd-triggered runs can obtain trust.
            if not report.accessibility:
                request_accessibility_permission()
            if not report.input_monitoring:
                request_input_monitoring_permission()
            if not report.microphone:
                request_microphone_permission()
            report = check_all_permissions()
    if not report.all_granted:
        LOGGER.warning(format_permission_guidance(report))

    llm_enabled = _llm_enabled_for_this_run(config)
    post_processor = _build_runtime_post_processor(
        config,
        base_processor=correction_result.rules,
        llm_enabled_override=llm_enabled,
    )
    output_cfg = getattr(config, "output", None)
    output_mode = str(getattr(output_cfg, "mode", "clipboard_paste")).strip().lower()
    output_supports_streaming = _streaming_supported_by_output_mode(config)
    enable_streaming = (not llm_enabled) and output_supports_streaming
    if llm_enabled:
        LOGGER.info("LLM correction is enabled; STT streaming output is disabled for this run")
    elif not output_supports_streaming:
        LOGGER.info("Output mode disables STT streaming for this run (%s)", output_mode)
    _log_stt_startup_download_if_needed(_stt_model_from_config(config))
    daemon = build_daemon(
        config,
        post_processor=post_processor,
        enable_streaming=enable_streaming,
    )
    try:
        if _stt_model_from_config(config).startswith("haas:"):
            guidance = availability.backend_runtime_guidance("haas")
            if guidance:
                raise RuntimeError(guidance)
            if not model_download.is_model_downloaded(config.stt.model):
                model_download.download_model(
                    config.stt.model,
                    progress_callback=lambda fraction, message: LOGGER.info("Haas: %s", message),
                )
        backend = daemon.transcriber.preflight_model()
        LOGGER.info(_green("Model preflight OK (%s)", stderr=True), backend)
        warmup = getattr(daemon.transcriber, "warmup_for_low_latency", None)
        if callable(warmup):
            try:
                warmup()
            except Exception:
                LOGGER.warning("Startup model warmup failed", exc_info=True)
        runtime_status = getattr(daemon.transcriber, "runtime_status", None)
        if callable(runtime_status):
            LOGGER.info(runtime_status())
        else:
            LOGGER.info("🚀 Runtime state: %s", daemon.transcriber.backend_summary())
    except Exception as exc:
        LOGGER.error("Model preflight failed: %s", exc)
        if "incompatible architecture" in str(exc).lower():
            LOGGER.error(
                "Detected architecture mismatch between Python runtime and Moonshine binaries. "
                "Run `ptarmigan-flow doctor` and ensure arm64 python@3.11 + uv are available on "
                "Apple Silicon (typically under /opt/homebrew)."
            )
        return 4

    previous_sigterm = None
    terminating = False

    def stop_on_sigterm(signum, _frame):
        nonlocal terminating
        if not terminating:
            terminating = True
            raise SystemExit(128 + signum)

    try:
        if _stt_model_from_config(config).startswith("haas:") and worker_idle_seconds():
            previous_sigterm = signal.signal(signal.SIGTERM, stop_on_sigterm)
        daemon.run_forever()
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
    finally:
        terminating = True
        try:
            daemon.stop()
        finally:
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


def cmd_check_permissions(args: argparse.Namespace) -> int:
    report = request_all_permissions() if args.request else check_all_permissions()
    print("Microphone:", "OK" if report.microphone else "MISSING")
    print("Accessibility:", "OK" if report.accessibility else "MISSING")
    print("Input Monitoring:", "OK" if report.input_monitoring else "MISSING")

    if report.all_granted:
        print(_green("\nAll required permissions are granted."))
        return 0

    print("\n" + format_permission_guidance(report))
    if not args.request:
        print(
            "\nTip: run `uv run ptarmigan-flow check-permissions --request` "
            "once to trigger prompts."
        )
    return 2


def cmd_install_launch_agent(args: argparse.Namespace) -> int:
    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)
    current_launchd_payload = read_launch_agent_plist()
    current_launchd_llm_override = _launchd_llm_enabled_override_from_payload(
        current_launchd_payload
    )
    desired_launchd_llm_override = _resolve_launchd_llm_enabled_override_for_command(
        current_override=current_launchd_llm_override,
        preflight_func=lambda: _preflight_llm_for_launchd(config),
    )
    if getattr(args, "install_app_bundle", True):
        bundle_path = install_app_bundle_from_env()
        if bundle_path is not None:
            _report_app_bundle_install(bundle_path)
            _reset_app_bundle_permissions()

    permission_check_command = [*resolve_launch_agent_program_prefix(), "check-permissions"]
    if args.request_permissions:
        permission_check_command.append("--request")
    print(f"Launchd permission check command: {_format_command(permission_check_command)}")

    probe = check_permissions_in_launchd_context(command=permission_check_command)
    if probe.report is None:
        print(
            "Could not verify launchd permission state before installing launch agent.",
            file=sys.stderr,
        )
        if probe.error:
            print(probe.error, file=sys.stderr)
        if probe.stdout:
            print(f"Launchd check stdout:\n{probe.stdout}", file=sys.stderr)
        if probe.stderr:
            print(f"Launchd check stderr:\n{probe.stderr}", file=sys.stderr)
        if not args.allow_missing_permissions:
            print(
                "\nLaunch agent installation was aborted because launchd permission state "
                "could not be verified.",
                file=sys.stderr,
            )
            print(
                "Retry after fixing permission checks, or run with "
                "`--allow-missing-permissions` to install anyway.",
                file=sys.stderr,
            )
            return 2

        print(
            _yellow(
                "Warning: continuing with unverified permissions because "
                "`--allow-missing-permissions` was specified.",
                stderr=True,
            ),
            file=sys.stderr,
        )
    elif not probe.report.all_granted:
        guidance = _format_launchd_permission_guidance(
            probe.report,
            target_executable=permission_check_command[0] if permission_check_command else None,
        )
        if not args.allow_missing_permissions:
            print(guidance, file=sys.stderr)
            print(
                "\nLaunch agent installation was aborted because missing launchd permissions can "
                "prevent hotkey detection and paste output.",
                file=sys.stderr,
            )
            print(
                "Retry after granting permissions, or run with "
                "`--allow-missing-permissions` to install anyway.",
                file=sys.stderr,
            )
            return 2

        print(
            _yellow(
                "Warning: continuing with missing permissions because "
                "`--allow-missing-permissions` was specified.",
                stderr=True,
            ),
            file=sys.stderr,
        )
        print(guidance, file=sys.stderr)

    if desired_launchd_llm_override is None:
        plist_path = install_launch_agent(config_path)
    else:
        plist_path = install_launch_agent(
            config_path,
            llm_enabled_override=desired_launchd_llm_override,
        )
    print(_green(f"Installed launch agent: {plist_path}"))
    launchd_override_text = _format_optional_bool(desired_launchd_llm_override)
    if desired_launchd_llm_override is True:
        print(_green(f"Launchd LLM enabled override: {launchd_override_text}"))
    else:
        print(f"Launchd LLM enabled override: {launchd_override_text}")
    return 0


def cmd_uninstall_launch_agent(args: argparse.Namespace) -> int:
    del args
    removed = uninstall_launch_agent()
    if removed:
        print(_green(f"Removed launch agent: {launch_agent_path()}"))
    else:
        print("Launch agent is not installed.")
    return 0


def cmd_restart_launch_agent(args: argparse.Namespace) -> int:
    del args
    if not launch_agent_path().exists():
        print("Launch agent is not installed.")
        return 2

    current_launchd_payload = read_launch_agent_plist()
    current_launchd_llm_override = _launchd_llm_enabled_override_from_payload(
        current_launchd_payload
    )

    def _preflight_for_restart() -> tuple[bool | None, str | None]:
        config = load_config(_resolve_config_path(None))
        return _preflight_llm_for_launchd(config)

    desired_launchd_llm_override = _resolve_launchd_llm_enabled_override_for_command(
        current_override=current_launchd_llm_override,
        preflight_func=_preflight_for_restart,
    )

    try:
        if desired_launchd_llm_override is None:
            restarted = restart_launch_agent()
        else:
            restarted = restart_launch_agent(llm_enabled_override=desired_launchd_llm_override)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not restarted:
        print("Launch agent is not installed.")
        return 2
    print(_green(f"Restarted launch agent: {launch_agent_path()}"))
    launchd_override_text = _format_optional_bool(desired_launchd_llm_override)
    if desired_launchd_llm_override is True:
        print(_green(f"Launchd LLM enabled override: {launchd_override_text}"))
    else:
        print(f"Launchd LLM enabled override: {launchd_override_text}")
    return 0


def cmd_install_app_bundle(args: argparse.Namespace) -> int:
    app_path = Path(args.path).expanduser() if args.path else default_app_bundle_path()
    installed = install_app_bundle_from_env(app_path)
    if installed is None:
        print(
            "App bundle install is unavailable in this context. "
            "Run this via Homebrew-installed `pflow`.",
            file=sys.stderr,
        )
        return 2
    print(_green(f"Installed app bundle: {installed}"))
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    del args
    if not _is_homebrew_managed_runtime():
        print(
            "Homebrew update is unavailable in this context. "
            "Run this via Homebrew-installed `pflow`.",
            file=sys.stderr,
        )
        return 2

    brew_path = _resolve_brew_path()
    if brew_path is None:
        print("Homebrew `brew` command is not available.", file=sys.stderr)
        return 2

    update_command = [brew_path, "upgrade", _HOMEBREW_UPDATE_FORMULA]
    launchd_payload = read_launch_agent_plist() if launch_agent_path().exists() else None

    try:
        result = subprocess.run(update_command, check=False)
    except OSError as exc:
        print(f"Failed to run Homebrew update: {exc}", file=sys.stderr)
        return 2

    if result.returncode != 0:
        return result.returncode

    print(_green(f"Updated Homebrew formula: {_HOMEBREW_UPDATE_FORMULA}"))

    if launchd_payload is None:
        return 0

    refresh_status = _refresh_launch_agent_after_update(launchd_payload)
    if refresh_status == 0:
        print(_green("Refreshed installed launch agent."))
    return refresh_status


def _derive_launchd_permission_check_command(
    launchd_payload: dict[str, object] | None,
) -> list[str]:
    """Resolve a check-permissions command that matches launchd runtime context."""
    default_command = ["pflow", "check-permissions"]
    if not isinstance(launchd_payload, dict):
        return default_command

    program_args = launchd_payload.get("ProgramArguments")
    if not isinstance(program_args, list) or not program_args:
        return default_command

    resolved_parts = [str(part) for part in program_args]
    if "run" in resolved_parts:
        run_index = resolved_parts.index("run")
        prefix = resolved_parts[:run_index]
        if prefix:
            return [*prefix, "check-permissions"]

    if resolved_parts:
        return [resolved_parts[0], "check-permissions"]
    return default_command


def _derive_launchd_permission_target(launchd_payload: dict[str, object] | None) -> str | None:
    """Resolve permission target path used by launchd daemon process."""
    if not isinstance(launchd_payload, dict):
        return None
    program_args = launchd_payload.get("ProgramArguments")
    if not isinstance(program_args, list) or not program_args:
        return None
    target = str(program_args[0]).strip()
    return target or None


def _latest_launchd_runtime_warning(err_log_path: Path) -> str | None:
    """Return latest launchd runtime warning text from daemon stderr log when present."""
    result = _latest_launchd_runtime_warning_with_timestamp(err_log_path)
    if result is None:
        return None
    return result[0]


def _latest_launchd_runtime_warning_with_timestamp(
    err_log_path: Path,
) -> tuple[str, str | None] | None:
    """Return (warning_message, detected_timestamp) from daemon stderr log, or None.

    *detected_timestamp* is the raw log line prefix of the first matching line,
    or None when no timestamp could be extracted.
    """
    if not err_log_path.exists():
        return None
    try:
        lines = err_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not lines:
        return None

    latest_start = 0
    for idx, line in enumerate(lines):
        if "Ptarmigan Flow daemon starting" in line:
            latest_start = idx

    recent = lines[latest_start:]

    def _extract_timestamp(line: str) -> str | None:
        """Return leading timestamp portion of a log line if recognisable."""
        # Common format: "2026-02-27 10:00:00,100 ..."
        parts = line.split(" ")
        if len(parts) >= 2 and len(parts[0]) == 10 and parts[0].count("-") == 2:
            return f"{parts[0]} {parts[1]}"
        return None

    for line in recent:
        if "This process is not trusted!" in line:
            return "pynput listener is not trusted in daemon runtime context", _extract_timestamp(
                line
            )
    for line in recent:
        if "Missing macOS permissions detected:" in line:
            return "daemon runtime detected missing macOS permissions", _extract_timestamp(line)
    return None


def _print_codesign_info(target_path: str) -> None:
    """Print codesign metadata for the app bundle derived from *target_path*."""
    # Determine the bundle path: if target is already an .app, use it directly;
    # otherwise try the default PtarmiganFlow.app and resolve the executable mtime.
    candidate_bundle = default_app_bundle_path()
    exec_path = app_bundle_executable_path(candidate_bundle)

    if exec_path.exists():
        try:
            mtime = exec_path.stat().st_mtime
            mtime_str = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            print(f"App bundle executable mtime: {mtime_str} ({exec_path})")
        except OSError:
            pass

    codesign_info = get_app_bundle_codesign_info(candidate_bundle)
    if codesign_info:
        for key in ("CDHash", "Identifier", "TeamIdentifier", "Signature Type"):
            if key in codesign_info:
                print(f"App bundle {key}: {codesign_info[key]}")
    else:
        print(f"App bundle codesign info: unavailable ({candidate_bundle})")


def _haas_diagnostics(model_token: str) -> list[str]:
    lines = [f"Haas Q8_0 downloaded: {_stt_model_downloaded_display(model_token)}"]
    runtime = SpeechCppRuntime()
    try:
        executable = find_speech_executable()
        if executable is not None:
            lines.append(f"speech.cpp executable: {executable}")
        version = runtime.check_version(generation=runtime.generation)
        lines.append(f"speech.cpp version: {'.'.join(map(str, version))} (>=0.20.0 required)")
    except RuntimeError as exc:
        lines.append(f"speech.cpp: ERROR ({exc})")
    finally:
        runtime.close()
    return lines


def cmd_doctor(args: argparse.Namespace) -> int:
    config_path = _resolve_config_path(args.config)
    config = load_config(config_path)
    correction_result, correction_error = _load_corrections_with_diagnostics(
        config,
        config_path=config_path,
    )

    os_machine = os.uname().machine if hasattr(os, "uname") else "unknown"
    py_machine = platform.machine()

    print(f"Platform: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"OS machine: {os_machine}")
    print(f"Python machine: {py_machine}")
    print(f"Config: {config_path}")
    if config.stt.model.startswith("haas:"):
        for line in _haas_diagnostics(config.stt.model):
            print(line)
    if correction_error is not None:
        print(f"Correction dictionary: ERROR ({correction_error})")
    else:
        assert correction_result is not None
        print(f"Correction dictionary path: {correction_result.path}")
        if not correction_result.loaded:
            print("Correction dictionary: DISABLED (file not found)")
        elif correction_result.warnings:
            print(
                "Correction dictionary: WARN "
                f"(exact={correction_result.rules.exact_count}, "
                f"regex={correction_result.rules.regex_count}, "
                f"disabled_regex={correction_result.disabled_regex_count})"
            )
            for warning in correction_result.warnings:
                print(_yellow(f"Correction dictionary warning: {warning.message}"))
        else:
            print(
                _green(
                    "Correction dictionary: OK "
                    f"(exact={correction_result.rules.exact_count}, "
                    f"regex={correction_result.rules.regex_count})"
                )
            )
    llm_cfg = getattr(getattr(config, "text", None), "llm_correction", None)
    if llm_cfg is None:
        print("LLM correction: DISABLED")
    else:
        mode = str(getattr(llm_cfg, "mode", "never"))
        provider = str(getattr(llm_cfg, "provider", "ollama"))
        max_input_chars = int(getattr(llm_cfg, "max_input_chars", 500))
        print(f"LLM correction mode: {mode}")
        if provider.strip().lower() in CLI_LLM_PROVIDERS:
            settings = _build_llm_settings_from_config(config, llm_cfg)
            assert settings is not None
            model = settings.model or "<CLI default>"
            if settings.provider == LLMProvider.OPENCODE:
                if not is_opencode_model(settings.model):
                    model = "<requires provider/model>"
                print(_OPENCODE_SETUP)
            print(
                f"LLM correction config: provider={provider} "
                f"cli_model={model} "
                f"cli_timeout_seconds={settings.timeout_seconds:.2f} "
                f"max_input_chars={max_input_chars}"
            )
            print(_CLI_LLM_PRIVACY_NOTE)
        else:
            base_url = str(getattr(llm_cfg, "base_url", ""))
            model = str(getattr(llm_cfg, "model", ""))
            timeout_seconds = float(getattr(llm_cfg, "timeout_seconds", 5.0))
            enabled_tools = bool(getattr(llm_cfg, "enabled_tools", False))
            api_key = _normalize_optional_secret(getattr(llm_cfg, "api_key", None))
            print(
                "LLM correction config: "
                f"provider={provider} base_url={base_url} model={model} "
                f"timeout_seconds={timeout_seconds:.2f} max_input_chars={max_input_chars} "
                f"enabled_tools={enabled_tools} api_key={_format_secret_state(api_key)}"
            )
    print(f"Permission target (recommended): {recommended_permission_target()}")
    launchd_payload = read_launch_agent_plist()
    out_log_path, err_log_path = launch_agent_log_paths()
    if launchd_payload is None:
        print(f"LaunchAgent plist: MISSING ({launch_agent_path()})")
        print("Install LaunchAgent: pflow install-launch-agent")
        launchd_permission_target = None
        print("Launchd LLM enabled override: <unset>")
    else:
        print(f"LaunchAgent plist: FOUND ({launch_agent_path()})")
        print(f"LaunchAgent label: {launchd_payload.get('Label', 'UNKNOWN')}")
        program_args = launchd_payload.get("ProgramArguments")
        if isinstance(program_args, list) and program_args:
            print(f"LaunchAgent program: {' '.join(str(part) for part in program_args)}")
        else:
            print("LaunchAgent program: UNKNOWN")
        launchd_llm_override = _launchd_llm_enabled_override_from_payload(launchd_payload)
        launchd_llm_override_text = _format_optional_bool(launchd_llm_override)
        if launchd_llm_override is True:
            print(_green(f"Launchd LLM enabled override: {launchd_llm_override_text}"))
        else:
            print(f"Launchd LLM enabled override: {launchd_llm_override_text}")
        launchd_permission_target = _derive_launchd_permission_target(launchd_payload)
        if launchd_permission_target:
            print(f"Launchd permission target (recommended): {launchd_permission_target}")
    print(f"Daemon stdout log: {out_log_path}")
    print(f"Daemon stderr log: {err_log_path}")
    runtime_warning_result = _latest_launchd_runtime_warning_with_timestamp(err_log_path)
    runtime_warning: str | None = None
    runtime_warning_timestamp: str | None = None
    if runtime_warning_result is not None:
        runtime_warning, runtime_warning_timestamp = runtime_warning_result
        timestamp_suffix = f" at {runtime_warning_timestamp}" if runtime_warning_timestamp else ""
        print(_yellow(f"Launchd runtime status: WARNING ({runtime_warning}{timestamp_suffix})"))

    for pkg in (
        "moonshine_voice",
        "sounddevice",
        "pynput",
        "websockets",
        "vllm",
        "mlx_audio",
        "mlx_whisper",
        "torch",
        "transformers",
        "mistral_common",
    ):
        print(f"Package {pkg}:", "FOUND" if find_spec(pkg) else "MISSING")

    requires_moonshine_backend = False
    try:
        requires_moonshine_backend = _is_moonshine_stt_model(config)
    except ValueError as exc:
        print(f"stt.model: ERROR ({exc})")

    if requires_moonshine_backend and not _has_moonshine_backend():
        print(_backend_guidance())
    try:
        if _is_granite_stt_model(config) and not _has_granite_backend():
            print(_granite_backend_guidance())
    except ValueError:
        pass

    try:
        stt_backend = create_stt_backend(config)
        print("Transcriber:", stt_backend.backend_summary())
    except Exception as exc:
        print(f"Transcriber: ERROR ({exc})")

    report = check_all_permissions()
    terminal_status = "OK" if report.all_granted else "INCOMPLETE"
    if report.all_granted:
        print(_green(f"Terminal permissions: {terminal_status}"))
    else:
        print(f"Terminal permissions: {terminal_status}")

    launchd_report = None
    probe_error = False
    should_check_launchd = bool(getattr(args, "launchd_check", False))
    if should_check_launchd:
        launchd_command = _derive_launchd_permission_check_command(launchd_payload)
        probe = check_permissions_in_launchd_context(command=launchd_command)
        if probe.command:
            print(f"Launchd check command: {_format_command(probe.command)}")
        else:
            print(f"Launchd check command: {_format_command(launchd_command)}")

        # Show app bundle codesign info alongside the launchd permission check
        if launchd_permission_target:
            _print_codesign_info(launchd_permission_target)

        if probe.report is not None:
            launchd_report = probe.report
            launchd_status = "OK" if launchd_report.all_granted else "INCOMPLETE"
            if launchd_report.all_granted:
                print(_green(f"Launchd permissions: {launchd_status}"))
            else:
                print(f"Launchd permissions: {launchd_status}")
            if not launchd_report.all_granted:
                print(f"Launchd missing permissions: {', '.join(launchd_report.missing)}")
            if set(launchd_report.missing) != set(report.missing):
                print(
                    "Permission mismatch detected between terminal and launchd contexts. "
                    "Grant permissions for the launchd target shown above."
                )
            if runtime_warning:
                print(
                    "Launchd runtime log indicates trust failure despite check output. "
                    "Restart the launch agent after granting permissions."
                )
        else:
            probe_error = True
            print("Launchd permissions: ERROR")
            if probe.error:
                print(f"Launchd check error: {probe.error}")
            if probe.stdout:
                print(f"Launchd check stdout: {probe.stdout}")
            if probe.stderr:
                print(f"Launchd check stderr: {probe.stderr}")

    # Determine overall permissions status:
    # - INCOMPLETE: any definitive permission missing
    # - WARN: all checks pass but runtime log shows trust failure (TCC instability)
    # - OK: everything is granted and no runtime warning
    effective_incomplete = not report.all_granted
    if launchd_report is not None:
        effective_incomplete = effective_incomplete or not launchd_report.all_granted
    if probe_error:
        effective_incomplete = True

    # WARN = launchd check reports OK, but runtime log shows "not trusted"
    # This indicates TCC registered the permission but the signing identity may have drifted.
    effective_warn = (
        not effective_incomplete
        and runtime_warning is not None
        and launchd_report is not None
        and launchd_report.all_granted
    )
    # When launchd check was not run, runtime_warning alone causes INCOMPLETE (existing behaviour)
    if runtime_warning and not should_check_launchd:
        effective_incomplete = True

    if effective_incomplete:
        print("Permissions: INCOMPLETE")
    elif effective_warn:
        print(_yellow("Permissions: WARN (launchd check OK but runtime not trusted)"))
    else:
        print(_green("Permissions: OK"))

    if not report.all_granted:
        print(format_permission_guidance(report))
    elif launchd_report is not None and not launchd_report.all_granted:
        if launchd_permission_target:
            print(
                "Grant permissions for this launchd target and restart the launch agent: "
                f"{launchd_permission_target}"
            )
        else:
            print(
                "Grant permissions for the launchd target shown above and restart the launch agent."
            )
    elif probe_error:
        print("Could not verify launchd permission state from launchctl output.")
    elif effective_warn:
        target = launchd_permission_target or str(recommended_permission_target())
        print(
            "Launchd check reports OK but runtime log shows trust failure. "
            "This typically means the app bundle was re-signed and TCC lost the binding. "
            "Re-grant Accessibility/Input Monitoring for this target and restart: "
            f"{target}"
        )
    elif runtime_warning:
        target = launchd_permission_target or str(recommended_permission_target())
        print(
            "Launchd runtime log indicates trust failure. "
            "Re-grant Accessibility/Input Monitoring for this target and restart: "
            f"{target}"
        )

    if platform.system() == "Darwin" and os_machine == "arm64" and py_machine != "arm64":
        print(
            _yellow(
                "\nWarning: Apple Silicon macOS is running an x86_64 Python environment "
                "(likely Rosetta). Moonshine packages may be unavailable. "
                "Use an arm64 Python interpreter."
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    from ptarmigan_flow.presentation.cli.parser import build_parser as _build_parser

    return _build_parser()


def main() -> int:
    from ptarmigan_flow.presentation.cli.parser import build_parser

    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
