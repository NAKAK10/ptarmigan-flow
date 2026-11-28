import sys
import tomllib
from pathlib import Path

import pytest

from ptarmigan_flow.config import (
    AppConfig,
    VLLMStartupPreset,
    load_config,
    write_config,
    write_example_config,
)


def test_write_example_and_load_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    write_example_config(cfg_path)

    loaded = load_config(cfg_path)
    assert isinstance(loaded, AppConfig)
    assert loaded.hotkey.key == "right_cmd"
    assert loaded.language == "en"
    assert loaded.stt.model == "moonshine:tiny"
    assert loaded.stt.idle_shutdown_seconds == 30.0
    assert loaded.stt.vllm.startup_preset.value == "off"
    assert loaded.audio.release_tail_seconds == 0.25
    assert loaded.audio.hotkey_release_reconcile_seconds == 0.25
    assert loaded.audio.hotkey_idle_reconcile_seconds == 1.0
    assert loaded.audio.trailing_silence_seconds == 1.0
    assert loaded.audio.input_device_policy.value == "playback_friendly"
    assert loaded.output.mode.value == "direct_typing"
    assert loaded.runtime.ui_enabled is True
    assert loaded.runtime.activity_indicator_enabled is True
    assert loaded.runtime.activity_indicator_margin_right == 24
    assert loaded.runtime.activity_indicator_margin_bottom == 24
    assert loaded.runtime.activity_indicator_size == 42
    assert loaded.text.dictionary_path is None
    assert loaded.text.llm_correction.mode.value == "never"
    assert loaded.text.llm_correction.provider == "ollama"
    assert loaded.text.llm_correction.timeout_seconds == 5.0
    assert loaded.text.llm_correction.max_input_chars == 500
    assert loaded.text.llm_correction.enabled_tools is False
    assert loaded.text.llm_correction.think is False


def test_config_example_documents_language_choices() -> None:
    example = Path("config.example.toml").read_text(encoding="utf-8")

    assert "# language choices:" in example
    assert "#   en: English transcription/correction" in example
    assert "#   ja: Japanese transcription/correction" in example
    assert "#   zh: Chinese transcription/correction" in example


def test_load_config_creates_missing_file(tmp_path: Path) -> None:
    cfg_path = tmp_path / "new.toml"
    loaded = load_config(cfg_path)

    assert cfg_path.exists()
    assert loaded.audio.sample_rate == 16000
    assert loaded.audio.hotkey_release_reconcile_seconds == 0.25
    assert loaded.audio.hotkey_idle_reconcile_seconds == 1.0
    assert loaded.audio.trailing_silence_seconds == 1.0
    assert loaded.audio.input_device_policy.value == "playback_friendly"
    assert loaded.stt.idle_shutdown_seconds == 30.0
    assert loaded.stt.vllm.startup_preset.value == "off"
    assert loaded.stt.model == "moonshine:tiny"
    assert loaded.language == "en"
    assert loaded.output.mode.value == "direct_typing"
    assert loaded.runtime.ui_enabled is True
    assert loaded.runtime.activity_indicator_enabled is True
    assert loaded.runtime.activity_indicator_margin_right == 24
    assert loaded.runtime.activity_indicator_margin_bottom == 24
    assert loaded.runtime.activity_indicator_size == 42


def test_load_config_accepts_input_device_policy(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30
input_device = 3
input_device_policy = "external_preferred"

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.audio.input_device == 3
    assert loaded.audio.input_device_policy.value == "external_preferred"


def test_write_config_round_trips_string_input_device(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    config = load_config(cfg_path)
    config.audio.input_device = "USB Desk Mic"

    write_config(cfg_path, config)

    loaded = load_config(cfg_path)
    assert loaded.audio.input_device == "USB Desk Mic"


def test_write_config_round_trips_vllm_startup_preset(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    config = load_config(cfg_path)
    config.stt.model = "vllm:mistralai/Voxtral-Mini-4B-Realtime-2602"
    config.stt.vllm.startup_preset = VLLMStartupPreset.BALANCED

    write_config(cfg_path, config)

    loaded = load_config(cfg_path)
    assert loaded.stt.model == "vllm:mistralai/Voxtral-Mini-4B-Realtime-2602"
    assert loaded.stt.vllm.startup_preset == VLLMStartupPreset.BALANCED


def test_write_config_round_trips_llm_glossary_and_think(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    config = load_config(cfg_path)
    config.text.llm_correction.glossary = ["issue", "PR", 'say "hi"', "C:\\path", "日本語"]
    config.text.llm_correction.think = "low"

    write_config(cfg_path, config)

    loaded = load_config(cfg_path)
    assert loaded.text.llm_correction.glossary == [
        "issue",
        "PR",
        'say "hi"',
        "C:\\path",
        "日本語",
    ]
    assert loaded.text.llm_correction.think == "low"


def test_load_config_defaults_missing_llm_think_to_false(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[text.llm_correction]\nprovider = "ollama"\n', encoding="utf-8")

    assert load_config(cfg_path).text.llm_correction.think is False


@pytest.mark.parametrize("use_fallback_writer", [False, True])
@pytest.mark.parametrize(
    ("literal", "expected"),
    [("true", True), ("false", False), ('"TRUE"', True), ('"false"', False), ('"  "', False)],
)
def test_llm_think_round_trips_as_toml_boolean(
    tmp_path: Path, monkeypatch, literal: str, expected: bool, use_fallback_writer: bool
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f"[text.llm_correction]\nthink = {literal}\n", encoding="utf-8")
    if use_fallback_writer:
        monkeypatch.setitem(sys.modules, "tomli_w", None)

    loaded = load_config(cfg_path)
    assert loaded.text.llm_correction.think is expected
    # Populate optional fields so tomli_w can serialize without falling back.
    loaded.audio.input_device = "Test microphone"
    loaded.text.dictionary_path = str(tmp_path / "dictionary.toml")
    loaded.text.llm_correction.api_key = "test-key"
    write_config(cfg_path, loaded)
    assert tomllib.loads(cfg_path.read_text())["text"]["llm_correction"]["think"] is expected
    assert load_config(cfg_path).text.llm_correction.think is expected


def test_load_config_rejects_invalid_vllm_startup_preset(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "vllm:mistralai/Voxtral-Mini-4B-Realtime-2602"

[stt.vllm]
startup_preset = "turbo"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="startup_preset"):
        load_config(cfg_path)


def test_load_config_clamps_audio_tail_durations_over_limit(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30
release_tail_seconds = 2.5
trailing_silence_seconds = 3.0

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.audio.release_tail_seconds == 1.0
    assert loaded.audio.trailing_silence_seconds == 1.0


def test_load_config_clamps_audio_tail_durations_under_zero(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30
release_tail_seconds = -0.5
trailing_silence_seconds = -2.0

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.audio.release_tail_seconds == 0.0
    assert loaded.audio.trailing_silence_seconds == 0.0


def test_load_config_clamps_hotkey_reconcile_seconds_under_zero(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30
hotkey_release_reconcile_seconds = -0.5
hotkey_idle_reconcile_seconds = -1.0

[stt]
model = "moonshine:base"
idle_shutdown_seconds = -5.0

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.audio.hotkey_release_reconcile_seconds == 0.0
    assert loaded.audio.hotkey_idle_reconcile_seconds == 0.0
    assert loaded.stt.idle_shutdown_seconds == 0.0


def test_load_config_clamps_activity_indicator_bounds(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
activity_indicator_enabled = true
activity_indicator_margin_right = -8
activity_indicator_margin_bottom = -9
activity_indicator_size = 10
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.runtime.activity_indicator_margin_right == 0
    assert loaded.runtime.activity_indicator_margin_bottom == 0
    assert loaded.runtime.activity_indicator_size == 16


def test_load_config_accepts_runtime_ui_enabled_toggle(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
ui_enabled = false
activity_indicator_enabled = true
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.runtime.ui_enabled is False
    assert loaded.runtime.activity_indicator_enabled is True


def test_load_config_clamps_llm_timeout_and_input_chars(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true

[text.llm_correction]
mode = "always"
provider = "ollama"
base_url = "http://localhost:11434"
model = "qwen2.5:7b-instruct"
timeout_seconds = 10.0
max_input_chars = 10
enabled_tools = false
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.text.llm_correction.timeout_seconds == 5.0
    assert loaded.text.llm_correction.max_input_chars == 50


def test_load_config_maps_legacy_disable_tools_to_enabled_tools(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true

[text.llm_correction]
mode = "always"
provider = "ollama"
base_url = "http://localhost:11434"
model = "qwen2.5:7b-instruct"
disable_tools = false
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.text.llm_correction.enabled_tools is True


def test_load_config_maps_legacy_enabled_to_mode(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true

[text.llm_correction]
enabled = true
provider = "ollama"
base_url = "http://localhost:11434"
model = "qwen2.5:7b-instruct"
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.text.llm_correction.mode.value == "always"


def test_load_config_accepts_custom_llm_provider(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "ja"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true

[text.llm_correction]
mode = "always"
provider = "custom-provider"
base_url = "http://localhost:8080"
model = "my-model"
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path)
    assert loaded.text.llm_correction.provider == "custom-provider"


def test_load_config_rejects_auto_language(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
language = "auto"

[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "moonshine:base"

[model]
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="auto"):
        load_config(cfg_path)


def test_load_config_rejects_legacy_model_language(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[stt]
model = "moonshine:base"

[model]
language = "ja"
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="model\\.language"):
        load_config(cfg_path)


def test_load_config_rejects_legacy_model_size(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[model]
size = "base"
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="model\\.size"):
        load_config(cfg_path)


def test_load_config_migrates_legacy_model_size_when_opted_in(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        """
[hotkey]
key = "right_cmd"

[audio]
sample_rate = 16000
channels = 1
dtype = "float32"
max_record_seconds = 30

[model]
size = "tiny"
device = "mps"

[output]
mode = "clipboard_paste"
paste_shortcut = "cmd+v"

[runtime]
log_level = "INFO"
notify_on_error = true
""".strip(),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path, allow_legacy_model_size=True)
    assert loaded.stt.model == "moonshine:tiny"
