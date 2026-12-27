"""Configuration loading and validation."""

from __future__ import annotations

import json
import logging
import math
import platform
import re
import shutil
import sys
import tomllib
from enum import Enum, StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator

from ptarmigan_flow.stt.model_families import COHERE_NANO_MODEL_TOKEN, validate_stt_language

LOGGER = logging.getLogger(__name__)


class OutputMode(StrEnum):
    """Supported output modes."""

    DIRECT_TYPING = "direct_typing"
    CLIPBOARD_PASTE = "clipboard_paste"


class LLMProvider(StrEnum):
    """Supported providers for LLM text correction."""

    OLLAMA = "ollama"
    LMSTUDIO = "lmstudio"
    CODEX = "codex"
    CLAUDE_CODE = "claude-code"
    OPENCODE = "opencode"


CLI_LLM_PROVIDERS = {
    LLMProvider.CODEX: "Codex CLI",
    LLMProvider.CLAUDE_CODE: "Claude Code CLI",
    LLMProvider.OPENCODE: "OpenCode CLI",
}
CLI_LLM_TIMEOUT_DEFAULT = 30.0
CLI_LLM_TIMEOUT_MIN = 0.5
CLI_LLM_TIMEOUT_MAX = 120.0
READABLE_FORMAT_STYLES = ("off", "email", "chat")
_OPENCODE_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._:/@+\[\]-]*")


def normalize_readable_format(value: object) -> str:
    """Return the readable-format style, mapping legacy bools (true -> email)."""
    if isinstance(value, bool):
        return "email" if value else "off"
    if isinstance(value, str):
        style = value.strip().lower()
        style = {"true": "email", "false": "off"}.get(style, style)
        if style in READABLE_FORMAT_STYLES:
            return style
    raise ValueError(f"readable_format must be one of {', '.join(READABLE_FORMAT_STYLES)}")


def is_opencode_model(value: object) -> bool:
    """Check OpenCode's required provider/model selector."""
    return isinstance(value, str) and _OPENCODE_MODEL.fullmatch(value.strip()) is not None


class LLMCorrectionMode(StrEnum):
    """Runtime activation mode for LLM correction."""

    ALWAYS = "always"
    NEVER = "never"
    ASK = "ask"


class InputDevicePolicy(StrEnum):
    """Input device selection policy when input_device is unset."""

    PLAYBACK_FRIENDLY = "playback_friendly"
    SYSTEM_DEFAULT = "system_default"
    EXTERNAL_PREFERRED = "external_preferred"


class VLLMStartupPreset(StrEnum):
    """Supported startup presets for local vLLM servers."""

    OFF = "off"
    BALANCED = "balanced"
    FASTEST = "fastest"


class HaasTranscriptMode(StrEnum):
    """Transcript styles supported by Haas-ja-v1.5."""

    VERBATIM = "verbatim"
    INTENDED = "intended"


def normalize_haas_transcript_mode(value: str) -> str:
    """Validate a Haas runtime option and return its canonical string."""
    mode = value.strip().lower() if isinstance(value, str) else ""
    if mode not in tuple(HaasTranscriptMode):
        raise ValueError("Haas transcript_mode must be one of: intended, verbatim")
    return mode


class HotkeyConfig(BaseModel):
    """Hotkey configuration."""

    key: str = "right_cmd"


def validate_recording_start_sound_volume(value: object) -> float:
    """Return the numeric playback volume on the 0.0–1.0 scale."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError("audio.recording_start_sound_volume must be a number between 0.0 and 1.0")
    return float(value)


class AudioConfig(BaseModel):
    """Audio capture configuration."""

    sample_rate: int = 16000
    channels: int = 1
    dtype: str = "float32"
    max_record_seconds: int = 30
    release_tail_seconds: float = 0.25
    hotkey_release_reconcile_seconds: float = 0.25
    hotkey_idle_reconcile_seconds: float = 1.0
    trailing_silence_seconds: float = 1.0
    input_device: int | str | None = None
    input_device_policy: InputDevicePolicy = InputDevicePolicy.PLAYBACK_FRIENDLY
    recording_start_sound: bool = False
    recording_start_sound_volume: Annotated[
        float, BeforeValidator(validate_recording_start_sound_volume)
    ] = 0.4


class ModelConfig(BaseModel):
    """Model configuration."""

    device: str = "mps"


class SttVLLMConfig(BaseModel):
    """vLLM-specific STT configuration."""

    startup_preset: VLLMStartupPreset = VLLMStartupPreset.OFF


class SttHaasConfig(BaseModel):
    """Haas-specific STT configuration."""

    transcript_mode: HaasTranscriptMode = HaasTranscriptMode.INTENDED


class SttConfig(BaseModel):
    """Speech-to-text backend configuration."""

    model: str = "moonshine:tiny"
    idle_shutdown_seconds: float = 30.0
    vllm: SttVLLMConfig = Field(default_factory=SttVLLMConfig)
    haas: SttHaasConfig = Field(default_factory=SttHaasConfig)


class OutputConfig(BaseModel):
    """Output injection configuration."""

    mode: OutputMode = OutputMode.DIRECT_TYPING
    paste_shortcut: str = "cmd+v"


class RuntimeConfig(BaseModel):
    """Runtime configuration."""

    log_level: str = "INFO"
    notify_on_error: bool = True
    ui_enabled: bool = True
    activity_indicator_enabled: bool = True
    activity_indicator_margin_right: int = 24
    activity_indicator_margin_bottom: int = 24
    activity_indicator_size: int = 42


class LLMCorrectionConfig(BaseModel):
    """Optional LLM correction settings."""

    mode: LLMCorrectionMode = LLMCorrectionMode.NEVER
    provider: str = LLMProvider.OLLAMA.value
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:7b-instruct"
    timeout_seconds: float = 5.0
    cli_model: str = ""
    cli_timeout_seconds: float = CLI_LLM_TIMEOUT_DEFAULT
    max_input_chars: int = 500
    api_key: str | None = None
    enabled_tools: bool = False
    # Line-break style the LLM applies for readability: "off", "email", or "chat".
    readable_format: Literal["off", "email", "chat"] = "off"
    # Preferred spellings of terms that may appear in dictation.
    glossary: list[str] = Field(default_factory=list)
    # Ollama "think" parameter (e.g. "low"); omitted from requests when unset.
    think: str | None = None

    @field_validator("cli_timeout_seconds")
    @classmethod
    def _clamp_cli_timeout(cls, value: float) -> float:
        if not math.isfinite(value):
            return CLI_LLM_TIMEOUT_DEFAULT
        return min(max(value, CLI_LLM_TIMEOUT_MIN), CLI_LLM_TIMEOUT_MAX)

    @field_validator("readable_format", mode="before")
    @classmethod
    def _coerce_readable_format(cls, value: Any) -> Any:
        return normalize_readable_format(value)

    @field_validator("think", mode="before")
    @classmethod
    def _coerce_think(cls, value: Any) -> Any:
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, str) and not value.strip():
            return None
        return value


class TextConfig(BaseModel):
    """Transcript text post-processing configuration."""

    dictionary_path: str | None = None
    llm_correction: LLMCorrectionConfig = Field(default_factory=LLMCorrectionConfig)


class AppConfig(BaseModel):
    """Top-level app configuration."""

    hotkey: HotkeyConfig = Field(default_factory=HotkeyConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    language: str = "en"
    stt: SttConfig = Field(default_factory=SttConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    text: TextConfig = Field(default_factory=TextConfig)

    @model_validator(mode="after")
    def _validate_model_language(self) -> AppConfig:
        validate_stt_language(self.stt.model, self.language)
        return self


def default_config_path() -> Path:
    """Return default user config path."""
    return Path("~/.config/ptarmigan-flow/config.toml").expanduser()


def _clamp_audio_seconds(value: float, *, field_name: str) -> float:
    if value < 0.0:
        LOGGER.warning("audio.%s=%s is below 0.0; using 0.0", field_name, value)
        return 0.0
    if value > 1.0:
        LOGGER.warning("audio.%s=%s exceeds 1.0; using 1.0", field_name, value)
        return 1.0
    return value


def _clamp_non_negative_seconds(value: float, *, field_name: str) -> float:
    if value < 0.0:
        LOGGER.warning("audio.%s=%s is below 0.0; using 0.0", field_name, value)
        return 0.0
    return value


def _clamp_stt_non_negative_seconds(value: float, *, field_name: str) -> float:
    if value < 0.0:
        LOGGER.warning("stt.%s=%s is below 0.0; using 0.0", field_name, value)
        return 0.0
    return value


def _clamp_runtime_non_negative_int(value: int, *, field_name: str, minimum: int = 0) -> int:
    if value < minimum:
        LOGGER.warning(
            "runtime.%s=%s is below %s; using %s",
            field_name,
            value,
            minimum,
            minimum,
        )
        return minimum
    return value


def _clamp_llm_timeout_seconds(value: float) -> float:
    if value < 0.5:
        LOGGER.warning("text.llm_correction.timeout_seconds=%s is below 0.5; using 0.5", value)
        return 0.5
    if value > 5.0:
        LOGGER.warning("text.llm_correction.timeout_seconds=%s exceeds 5.0; using 5.0", value)
        return 5.0
    return value


def _clamp_llm_max_input_chars(value: int) -> int:
    if value < 50:
        LOGGER.warning("text.llm_correction.max_input_chars=%s is below 50; using 50", value)
        return 50
    if value > 5000:
        LOGGER.warning("text.llm_correction.max_input_chars=%s exceeds 5000; using 5000", value)
        return 5000
    return value


def _normalize_top_level_language(value: str, *, model: str = "") -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError("language must not be empty")
    validate_stt_language(model, normalized)
    if model.partition(":")[0].strip().lower() in {"haas", "kanaria"}:
        return normalized.lower()
    return normalized


def _normalize_stt_model(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError("stt.model must not be empty")
    from ptarmigan_flow.stt.factory import parse_stt_model

    prefix, model_id = parse_stt_model(normalized)
    if prefix in {"haas", "kanaria", "tinyasr"}:
        return f"{prefix}:{model_id}"
    return normalized


def _dump_toml(data: dict[str, Any]) -> str:
    """Serialize TOML without requiring optional dependencies."""
    text_cfg = data.get("text")
    llm_cfg = text_cfg.get("llm_correction") if isinstance(text_cfg, dict) else None
    readable_format = "off"
    if isinstance(llm_cfg, dict):
        readable_format = normalize_readable_format(llm_cfg.get("readable_format", "off"))
        data = {
            **data,
            "text": {**text_cfg, "llm_correction": {**llm_cfg, "readable_format": readable_format}},
        }
    try:
        import tomli_w

        return tomli_w.dumps(data)
    except Exception:
        input_device = data["audio"].get("input_device")
        if input_device is None:
            input_device_line = ""
        elif isinstance(input_device, str):
            input_device_line = f'input_device = "{input_device}"\n'
        else:
            input_device_line = f"input_device = {input_device}\n"

        dictionary_path = data["text"].get("dictionary_path")
        if dictionary_path is None:
            dictionary_path_line = ""
        else:
            dictionary_path_line = f'dictionary_path = "{dictionary_path}"\n'
        llm_correction = data["text"].get("llm_correction", {})
        cli_timeout = llm_correction.get("cli_timeout_seconds", CLI_LLM_TIMEOUT_DEFAULT)
        llm_api_key = llm_correction.get("api_key")
        if llm_api_key is None:
            llm_api_key_line = ""
        else:
            llm_api_key_line = f'api_key = "{llm_api_key}"\n'
        llm_glossary = llm_correction.get("glossary") or []
        llm_glossary_items = ", ".join(_toml_string(str(term)) for term in llm_glossary)
        llm_glossary_line = f"glossary = [{llm_glossary_items}]\n"
        llm_think = llm_correction.get("think")
        if llm_think is None:
            llm_think_line = ""
        else:
            llm_think_line = f"think = {_toml_string(str(llm_think))}\n"
        audio_cfg = data["audio"]
        stt_cfg = data["stt"]
        stt_vllm_cfg = stt_cfg.get("vllm", {})
        haas_mode = stt_cfg.get("haas", {}).get("transcript_mode", HaasTranscriptMode.INTENDED)
        runtime_cfg = data["runtime"]
        runtime_ui_enabled = str(runtime_cfg.get("ui_enabled", True)).lower()
        runtime_indicator_enabled = str(runtime_cfg.get("activity_indicator_enabled", True)).lower()
        runtime_margin_right = runtime_cfg.get("activity_indicator_margin_right", 24)
        runtime_margin_bottom = runtime_cfg.get("activity_indicator_margin_bottom", 24)
        runtime_indicator_size = runtime_cfg.get("activity_indicator_size", 42)

        return (
            f'language = "{data.get("language", "en")}"\n\n'
            "[hotkey]\n"
            f'key = "{data["hotkey"]["key"]}"\n\n'
            "[audio]\n"
            f"sample_rate = {audio_cfg['sample_rate']}\n"
            f"channels = {audio_cfg['channels']}\n"
            f'dtype = "{audio_cfg["dtype"]}"\n'
            f"max_record_seconds = {audio_cfg['max_record_seconds']}\n"
            f"release_tail_seconds = {audio_cfg['release_tail_seconds']}\n"
            f"hotkey_release_reconcile_seconds = {audio_cfg['hotkey_release_reconcile_seconds']}\n"
            f"hotkey_idle_reconcile_seconds = {audio_cfg['hotkey_idle_reconcile_seconds']}\n"
            f"trailing_silence_seconds = {audio_cfg['trailing_silence_seconds']}\n"
            f"{input_device_line}\n"
            f'input_device_policy = "{audio_cfg["input_device_policy"]}"\n'
            f"recording_start_sound = {str(audio_cfg['recording_start_sound']).lower()}\n"
            f"recording_start_sound_volume = {audio_cfg['recording_start_sound_volume']}\n"
            "\n"
            "[stt]\n"
            f'model = "{stt_cfg["model"]}"\n'
            f"idle_shutdown_seconds = {stt_cfg.get('idle_shutdown_seconds', 30.0)}\n\n"
            "[stt.vllm]\n"
            f'startup_preset = "{stt_vllm_cfg.get("startup_preset", "off")}"\n\n'
            "[stt.haas]\n"
            f'transcript_mode = "{haas_mode}"\n\n'
            "[model]\n"
            f'device = "{data["model"]["device"]}"\n\n'
            "[output]\n"
            f'mode = "{data["output"]["mode"]}"\n'
            f'paste_shortcut = "{data["output"]["paste_shortcut"]}"\n\n'
            "[runtime]\n"
            f'log_level = "{runtime_cfg["log_level"]}"\n'
            f"notify_on_error = {str(runtime_cfg['notify_on_error']).lower()}\n"
            f"ui_enabled = {runtime_ui_enabled}\n"
            f"activity_indicator_enabled = {runtime_indicator_enabled}\n"
            f"activity_indicator_margin_right = {runtime_margin_right}\n"
            f"activity_indicator_margin_bottom = {runtime_margin_bottom}\n"
            f"activity_indicator_size = {runtime_indicator_size}\n\n"
            "[text]\n"
            f"{dictionary_path_line}\n"
            "[text.llm_correction]\n"
            f'mode = "{llm_correction.get("mode", "never")}"\n'
            f'provider = "{llm_correction.get("provider", "ollama")}"\n'
            f'base_url = "{llm_correction.get("base_url", "http://localhost:11434")}"\n'
            f'model = "{llm_correction.get("model", "qwen2.5:7b-instruct")}"\n'
            f"timeout_seconds = {llm_correction.get('timeout_seconds', 5.0)}\n"
            f"cli_model = {_toml_string(llm_correction.get('cli_model', ''))}\n"
            f"cli_timeout_seconds = {cli_timeout}\n"
            f"max_input_chars = {llm_correction.get('max_input_chars', 500)}\n"
            f"enabled_tools = {str(llm_correction.get('enabled_tools', False)).lower()}\n"
            f"readable_format = {_toml_string(readable_format)}\n"
            f"{llm_api_key_line}"
            f"{llm_glossary_line}"
            f"{llm_think_line}"
        )


def _toml_string(value: str) -> str:
    """Return a TOML basic string literal (JSON escaping is TOML-compatible here)."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _migrate_legacy_llm_correction(raw: dict[str, Any]) -> None:
    text_cfg = raw.get("text")
    if not isinstance(text_cfg, dict):
        return
    llm_cfg = text_cfg.get("llm_correction")
    if not isinstance(llm_cfg, dict):
        return
    if "mode" not in llm_cfg:
        enabled = llm_cfg.get("enabled")
        if isinstance(enabled, bool):
            llm_cfg["mode"] = "always" if enabled else "never"
            LOGGER.warning(
                "text.llm_correction.enabled is deprecated; "
                'use text.llm_correction.mode = "always|never|ask" instead'
            )
    if "enabled_tools" in llm_cfg:
        return
    disable_tools = llm_cfg.get("disable_tools")
    if isinstance(disable_tools, bool):
        llm_cfg["enabled_tools"] = not disable_tools
        LOGGER.warning(
            "text.llm_correction.disable_tools is deprecated; "
            "use text.llm_correction.enabled_tools instead"
        )


def _reject_legacy_model_language(raw: dict[str, Any]) -> None:
    model_cfg = raw.get("model")
    if not isinstance(model_cfg, dict):
        return
    if "language" not in model_cfg:
        return
    raise ValueError("model.language is no longer supported; use top-level language instead")


def _reject_legacy_model_size(raw: dict[str, Any]) -> None:
    model_cfg = raw.get("model")
    if not isinstance(model_cfg, dict):
        return
    if "size" not in model_cfg:
        return
    raise ValueError("model.size is no longer supported; use stt.model instead")


def _migrate_legacy_model_size(raw: dict[str, Any]) -> None:
    model_cfg = raw.get("model")
    if not isinstance(model_cfg, dict):
        return
    legacy_size = model_cfg.pop("size", None)
    if legacy_size is None:
        return

    legacy_size_token = str(legacy_size).strip().lower()
    if legacy_size_token in {"tiny", "base"}:
        stt_cfg = raw.get("stt")
        if not isinstance(stt_cfg, dict):
            stt_cfg = {}
            raw["stt"] = stt_cfg
        if not str(stt_cfg.get("model", "")).strip():
            stt_cfg["model"] = f"moonshine:{legacy_size_token}"
    LOGGER.warning("model.size is deprecated and was migrated to stt.model (moonshine backend)")


def _to_primitive(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _to_primitive(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_primitive(item) for item in value]
    return value


def write_example_config(path: Path) -> None:
    """Write an example config file."""
    default_cfg = AppConfig()
    write_config(path, default_cfg)


def write_config(path: Path, config: AppConfig) -> None:
    """Write a concrete app config file."""
    if hasattr(config, "model_dump"):
        cfg = config.model_dump(mode="json")
    else:
        cfg = config.dict()
    cfg = _to_primitive(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump_toml(cfg), encoding="utf-8")


def ensure_config_exists(path: Path) -> None:
    """Ensure config file exists at the path."""
    if path.exists():
        return

    if getattr(sys, "frozen", False) and sys.platform == "darwin" and platform.machine() == "arm64":
        write_config(path, AppConfig(stt=SttConfig(model=COHERE_NANO_MODEL_TOKEN)))
        return

    bundled = Path(__file__).resolve().parents[2] / "config.example.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if bundled.exists():
        shutil.copyfile(bundled, path)
        return

    write_example_config(path)


def load_config(path: Path | None = None, *, allow_legacy_model_size: bool = False) -> AppConfig:
    """Load configuration from TOML."""
    config_path = path or default_config_path()
    ensure_config_exists(config_path)
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _migrate_legacy_llm_correction(raw)
    _reject_legacy_model_language(raw)
    if allow_legacy_model_size:
        _migrate_legacy_model_size(raw)
    else:
        _reject_legacy_model_size(raw)
    if hasattr(AppConfig, "model_validate"):
        config = AppConfig.model_validate(raw)
    else:
        config = AppConfig.parse_obj(raw)

    config.audio.release_tail_seconds = _clamp_audio_seconds(
        float(config.audio.release_tail_seconds),
        field_name="release_tail_seconds",
    )
    config.audio.hotkey_release_reconcile_seconds = _clamp_non_negative_seconds(
        float(config.audio.hotkey_release_reconcile_seconds),
        field_name="hotkey_release_reconcile_seconds",
    )
    config.audio.hotkey_idle_reconcile_seconds = _clamp_non_negative_seconds(
        float(config.audio.hotkey_idle_reconcile_seconds),
        field_name="hotkey_idle_reconcile_seconds",
    )
    config.audio.trailing_silence_seconds = _clamp_audio_seconds(
        float(config.audio.trailing_silence_seconds),
        field_name="trailing_silence_seconds",
    )
    config.text.llm_correction.timeout_seconds = _clamp_llm_timeout_seconds(
        float(config.text.llm_correction.timeout_seconds),
    )
    config.text.llm_correction.max_input_chars = _clamp_llm_max_input_chars(
        int(config.text.llm_correction.max_input_chars),
    )
    config.stt.idle_shutdown_seconds = _clamp_stt_non_negative_seconds(
        float(config.stt.idle_shutdown_seconds),
        field_name="idle_shutdown_seconds",
    )
    config.runtime.activity_indicator_margin_right = _clamp_runtime_non_negative_int(
        int(config.runtime.activity_indicator_margin_right),
        field_name="activity_indicator_margin_right",
    )
    config.runtime.activity_indicator_margin_bottom = _clamp_runtime_non_negative_int(
        int(config.runtime.activity_indicator_margin_bottom),
        field_name="activity_indicator_margin_bottom",
    )
    config.runtime.activity_indicator_size = _clamp_runtime_non_negative_int(
        int(config.runtime.activity_indicator_size),
        field_name="activity_indicator_size",
        minimum=16,
    )
    config.stt.model = _normalize_stt_model(str(config.stt.model))
    config.language = _normalize_top_level_language(str(config.language), model=config.stt.model)
    return config
