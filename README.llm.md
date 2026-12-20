# README for LLMs and Agents

Optional Japanese Haas Q8_0 setup, runtime discovery, pinned downloads and recording
limits are documented in [docs/haas.md](docs/haas.md). Settings → Haas offers
**Install speech.cpp** / **Retry** for the official pinned 0.20.0 macOS arm64 Metal
ZIP, verified with a hardcoded SHA256, on Apple Silicon (including Rosetta).
There is no `pflow` runtime installation command; manual speech.cpp >=0.20.0 setup
remains available, and Intel Macs need a compatible source build. Runtime priority
is explicit `PTARMIGAN_FLOW_SPEECH_CPP_PATH`, then the managed runtime, then external
PATH/common locations. Installing speech.cpp through the app activates the managed
runtime unless the explicit environment override is set, without changing external
files or configuration; failures preserve the old managed copy.
The GGUF model download is separate. Haas is selected explicitly; existing model
and language settings stay unchanged.

If you are an LLM/agent working with this repository, read this file first.
It is intentionally detailed so you can answer most operational questions without guessing.

## For LLM Agents
Use this repository as the primary reference:
https://github.com/NAKAK10/ptarmigan-flow

## Scope and Reader
- Primary README files are intentionally short for end users.
- This file holds extended operational notes, edge cases, troubleshooting flows, and config reference.

## Command Entry Points
- `pflow` is an alias of `ptarmigan-flow`.
- Show global help: `ptarmigan-flow --help`
- Show command help: `ptarmigan-flow <command> --help`

## Frequently Used Commands
- `ptarmigan-flow init`: interactively edit `config.toml`.
- `ptarmigan-flow config`: interactively edit one config section (`audio`, `stt`, `output`, etc.).
- `ptarmigan-flow run`: run the daemon.
- `ptarmigan-flow install-launch-agent`: install launchd auto-start.
- `ptarmigan-flow restart-launch-agent`: restart launchd service.
- `ptarmigan-flow uninstall-launch-agent`: remove launchd service.
- `ptarmigan-flow doctor`: runtime diagnostics.
- `ptarmigan-flow check-permissions --request`: request/check macOS permissions.
- `ptarmigan-flow list`: show list subcommands.
- `ptarmigan-flow list devices`: list/select input devices and save to config.
- `ptarmigan-flow list model`: list/select STT model presets and save to config.
- `ptarmigan-flow list model --hub-search <query> --backend <backend> --limit 20`: search public Hugging Face Hub ASR models and show them as unverified results.
- `ptarmigan-flow list ollama`: list/select downloaded Ollama models and save selection to config.
- `ptarmigan-flow list lmstudio`: list/select loaded LM Studio models and save selection to config.

## Permission Setup
Settings location: `System Settings -> Privacy & Security`

Required macOS permissions:
- Accessibility
- Input Monitoring
- Microphone

Terminal run flow:
1. `pflow check-permissions --request`
2. `pflow run`

LaunchAgent flow:
1. `pflow install-launch-agent`
2. Grant permissions for `~/Applications/PtarmiganFlow.app/Contents/MacOS/PtarmiganFlow`
3. `pflow restart-launch-agent`
4. `pflow doctor --launchd-check`

## LaunchAgent Notes
- `install-launch-agent` requests missing permissions by default.
- `install-launch-agent` checks permissions using the same executable target launchd will run.
- `install-launch-agent` creates/updates `~/Applications/PtarmiganFlow.app` by default and wires launchd to that executable.
- If required permissions remain missing, installation is aborted by default to avoid unstable runtime behavior.
- Use `--allow-missing-permissions` only when you intentionally want to install anyway.
- Runtime auto-recovery output is quiet on success; use `--verbose-bootstrap` when you need full bootstrap logs.
- After granting permissions in System Settings, run `pflow restart-launch-agent` to apply changes immediately.
- `install-app-bundle` is an advanced/manual command and not required for normal operation.
- Permissions are tied to executable path/code signature, not command aliases.

App bundle CDHash stability note:
- `install-launch-agent` and `install-app-bundle` only overwrite/re-sign when executable, `Info.plist`, or `bootstrap.json` changed.
- This minimizes unnecessary CDHash changes and reduces accidental macOS TCC permission rebinding loss.

## Troubleshooting

### `doctor` permission states
| State | Meaning |
| --- | --- |
| `Permissions: OK` | All permissions granted, no runtime warning. |
| `Permissions: WARN` | Launchd check is OK, but runtime log reports trust failure (often TCC binding loss after re-sign/CDHash change). |
| `Permissions: INCOMPLETE` | One or more required permissions are missing. |

### `Permissions: WARN` recovery
When `pflow doctor --launchd-check` shows `Permissions: WARN (launchd check OK but runtime not trusted)`:
1. Run `pflow doctor --launchd-check` and inspect executable target/CDHash lines.
2. Re-grant Accessibility and Input Monitoring for the shown executable target.
3. Run `pflow restart-launch-agent`.
4. Run `pflow doctor --launchd-check` again and confirm `Permissions: OK`.

## Config Reference
Default config path: `~/.config/ptarmigan-flow/config.toml`
If missing, it is auto-created on first run.

Key settings:
- `hotkey.key`: recording trigger key.
- `audio.input_device`: explicit input device (name or index). `null`/unset means system default.
- `audio.recording_start_sound`: play a short sound when recording starts on macOS (default `false`).
- `audio.recording_start_sound_volume`: recording start sound volume from `0.0` (silent) to `1.0` (maximum),
  default `0.4`. The macOS app displays 0–100%. Use `pflow config audio` for interactive changes or
  `pflow config audio --recording-start-sound-volume 0.65` for a non-interactive update. Restart voice input
  after changing either setting.
- `audio.trailing_silence_seconds`: silence appended before transcription (default `1.0`, clamped to `0.0..1.0`).
- `output.mode`: `direct_typing` (clipboard non-destructive) or `clipboard_paste`.
- `text.dictionary_path`: optional correction dictionary path.
- `text.llm_correction.mode`: `always` / `never` / `ask`.
- `text.llm_correction.provider`: `ollama` / `lmstudio` / `codex` / `claude-code` / `opencode`.
- `text.llm_correction.base_url`: endpoint URL for Ollama or LM Studio.
- `text.llm_correction.model`: model served by the HTTP endpoint.
- `text.llm_correction.timeout_seconds`: HTTP timeout, clamped to `0.5..5.0`, default `5.0`.
- `text.llm_correction.cli_model`: required `provider/model` for OpenCode. Codex and Claude
  Code accept an empty value and use the CLI’s built-in default when run with isolated settings.
- `text.llm_correction.cli_timeout_seconds`: CLI timeout, clamped to `0.5..120.0`, default `30.0`.
- `text.llm_correction.max_input_chars`: clamped to `50..5000`.
- `text.llm_correction.enabled_tools`: tool-calling switch for supporting endpoints.
- `text.llm_correction.readable_format`: `"off"` (default), `"email"` (greeting on its own line,
  blank lines between paragraphs), or `"chat"` (one sentence per line, blank lines only at topic
  changes). Legacy `true`/`false` are accepted (`true` means `"email"`).
  Applies only when correction runs (`mode = "always"`, or `ask` answered yes). Output containing
  line breaks is pasted via the clipboard in every `output.mode`, so `direct_typing` never presses
  Return (the clipboard is overwritten). Text beyond `max_input_chars` is not formatted.
- `text.llm_correction.glossary`: preferred term spellings; manage with `pflow glossary list|add|remove`.
- `stt.model`: backend/model token (`moonshine:tiny`, `moonshine:base`, `granite:<model-id>`, `voxtral:<model-id>`, `mlx:<model-id>`, `vllm:<model-id>`).
- `stt.idle_shutdown_seconds`: idle seconds before releasing backend resources (`30.0` default, clamped to `>=0.0`, `0` disables idle shutdown).
- `stt.vllm.startup_preset`: vLLM cold-start preset (`off` / `balanced` / `fastest`; default `off`, stored always, applied only for `vllm:` models).
- `runtime.ui_enabled`: enable/disable runtime UI overlays (`true` by default).
- `runtime.activity_indicator_enabled`: show right-bottom activity icon during recording/transcription.
- `runtime.activity_indicator_margin_right`: right offset in pixels (`>=0`).
- `runtime.activity_indicator_margin_bottom`: bottom offset in pixels (`>=0`).
- `runtime.activity_indicator_size`: overlay icon size in pixels (`>=16`).
- `language`: transcription/correction language (explicit value such as `ja` / `en`; `auto` unsupported).
- `model.device`: `mps` / `cpu`.

Language selection:
- `pflow config language` and `pflow init` show a described picker for `en`, `ja`, `zh`, and `custom`.
- `en`: English transcription/correction.
- `ja`: Japanese transcription/correction.
- `zh`: Chinese transcription/correction.
- `custom`: any non-empty explicit language code other than `auto`.

STT model selection:
- `pflow list model` shows verified presets.
- `pflow list model --hub-search whisper --backend mlx --limit 20` searches Hugging Face Hub with ASR filtering.
- Hub results are marked `unverified Hub result` and save as `stt.model = "<backend>:<repo_id>"`.
- `HF_TOKEN` is optional. If present, it is sent as an Authorization header to reduce rate-limit issues or access models visible to that account.

Correction dictionary:
- Default path: `~/.config/ptarmigan-flow/transcription_corrections.toml`
- Template file: `transcription_corrections.example.toml`
- Missing dictionary path only warns and startup continues.
- Invalid dictionary TOML fails startup with diagnostics.

## Agent CLI correction

Install the selected CLI under the macOS account that runs PtarmiganFlow. Set up file-based
CLI login or a Codex token for `codex`, and set up Claude Code credentials for `claude-code`.
The app and LaunchAgent can have a different `PATH` and environment from an interactive shell.

In **Settings → LLM Correction**, select the provider and set the mode to **Always** or
**Ask each time**. Save and restart dictation to apply the settings. In a terminal, use
`pflow config text` or edit `~/.config/ptarmigan-flow/config.toml` directly.

```toml
[text.llm_correction]
mode = "ask"
provider = "codex"  # or "claude-code"
cli_model = ""      # use the CLI's built-in default with isolated settings
cli_timeout_seconds = 30.0
```

For `opencode`, use [OpenCode 1.19.0](https://github.com/anomalyco/opencode/releases/tag/v1.19.0).
Use `/connect` in OpenCode to save an API key for a built-in provider, then set `cli_model`
to the full `provider/model` ID for that provider. Correction uses an isolated OpenCode
configuration with that saved key. OAuth and plugin-based providers are unsupported.
OpenCode correction is unavailable when system or managed OpenCode configuration is present.

When enabled, correction gives the selected CLI up to `max_input_chars` characters of
transcript and the configured glossary. The CLI may send that text to a cloud service. The HTTP
settings `base_url`, `model`, `timeout_seconds`, `api_key`, `enabled_tools`, and `think`
apply to HTTP providers. The agent CLI timeout includes process startup and correction.

Agent CLIs run only when there is text to correct. When the CLI is unavailable, fails, or
times out, PtarmiganFlow outputs the transcript from before the AI step. The selected
provider stays the same. LLM correction defaults to `never`. When running through launchd,
an explicit LaunchAgent LLM override takes precedence over the mode.

## Installation and Runtime Notes
- Recommended install: `brew install ptarmigan-flow`
- Download release app: `PtarmiganFlow-macos-arm64.zip` for Apple Silicon or `PtarmiganFlow-macos-x86_64.zip` for Intel from GitHub Releases.
- Update the release app: `Pt` menu → `Check for Updates…` (also checked once after launch). It downloads the matching zip, verifies codesign/spctl/Team ID/bundle ID/version, swaps the bundle in place, and relaunches; dev builds or non-writable locations open the release page instead.
- Optional helper (legacy migration + retry): `./scripts/install_brew.sh`
- Update: `pflow update`
- Uninstall: `brew uninstall ptarmigan-flow`
- `pflow update` runs `brew upgrade ptarmigan-flow` and refreshes the installed launch agent when present.

Release app notes:
- The downloadable Mac app is built by `.github/workflows/release-macos-app.yml` with PyInstaller on `macos-15` for arm64 and `macos-15-intel` for x86_64.
- The app release build uses `packaging/macos/requirements-release.txt` and intentionally ships the compact Moonshine runtime only. Optional Torch/Transformers/MLX/MLX-audio/VoxMLX backends remain for the normal CLI/Homebrew environment.
- The workflow signs with a Developer ID Application certificate, notarizes, staples, zips `PtarmiganFlow.app`, and attaches `PtarmiganFlow-macos-arm64.zip` plus `PtarmiganFlow-macos-x86_64.zip` to a draft GitHub Release.
- The arm64 workflow leg repackages the pinned `moonshine-voice==0.0.49` PyPI wheel. The Intel leg checks out `moonshine-ai/moonshine` with Git LFS, source-builds Moonshine, downloads the official `onnxruntime-osx-x86_64` binary, repackages the local wheel as `py3-none-any`, and validates that `moonshine_voice/libmoonshine.dylib` plus `libonnxruntime` include x86_64 before signing.
- The app setup window checks Microphone, Accessibility, and Input Monitoring permissions and provides buttons for permission requests, login startup, restart, and config editing.
- This path is separate from the Homebrew `install-app-bundle` runtime wrapper.
- Required GitHub Secrets: `APPLE_CERTIFICATE_BASE64`, `APPLE_CERTIFICATE_PASSWORD`, `APPLE_TEAM_ID`, `APPLE_ID`, and `APPLE_APP_SPECIFIC_PASSWORD`.
- Release preparation details for Pages and Apple signing secrets live in `docs/release-prep.md`.

Homebrew/runtime notes:
- If Homebrew auto-update causes issues, use `HOMEBREW_NO_AUTO_UPDATE=1` only when needed.
- During `brew install`, the formula validates `python@3.11` health using `platform.mac_ver()`.
- If `/usr/local/opt/python@3.11/bin/python3.11` is broken, install automatically falls back to `/opt/homebrew/opt/python@3.11/bin/python3.11` (and `/opt/homebrew/opt/uv/bin/uv`) when available.
- If install fails with `Broken Python installation, platform.mac_ver() returned an empty value`, run:
  1. `brew reinstall python@3.11`
  2. `./scripts/install_brew.sh`
- If the same error persists, the tap may still have an older formula revision. Refresh tap metadata and reinstall:
  1. `brew untap nakak10/ptarmigan-flow`
  2. `brew tap nakak10/ptarmigan-flow https://github.com/NAKAK10/ptarmigan-flow`
  3. `brew update`
  4. `brew reinstall ptarmigan-flow`
- If runtime is broken, startup attempts auto-repair under `$(brew --prefix)/var/ptarmigan-flow`.

Architecture compatibility (Apple Silicon / Intel):
- Startup runs runtime self-diagnostics, including `moonshine_voice/libmoonshine.dylib` load checks.
- On Apple Silicon with `/usr/local` Homebrew, x86_64 Python runtime can conflict with arm64 dylibs.
- On mismatch, runtime rebuild of `$(brew --prefix)/var/ptarmigan-flow/.venv-<arch>` is attempted.
- If still failing, fallback to `/opt/homebrew` `python@3.11` and `uv` is attempted.

STT backend notes:
- `granite:ibm-granite/granite-4.0-1b-speech` is available as a preset in `pflow list model` / `pflow init`.
- `mlx:openai/whisper-large-v3-turbo` is available as a preset in `pflow list model` / `pflow init`.
- On macOS arm64, the Whisper preset resolves to the MLX-compatible repo `mlx-community/whisper-large-v3-turbo` at runtime.
- Granite runs as a non-realtime backend in this app: transcription starts after key release rather than streaming while recording.
- On macOS arm64, Granite uses `mlx-audio` and resolves the canonical HF id to the local MLX variant.
- On other platforms, Granite uses `transformers>=4.52.1` with `torch`.
- `stt.vllm.startup_preset` is always configurable, but only affects `vllm:` models at runtime.
- For `vllm:` models, `--max-model-len` is derived from `audio.max_record_seconds`: `<=30s -> 2048`, `<=60s -> 4096`, `>60s -> 8192`.

## Development (Minimal)
Prerequisites:
- macOS (Apple Silicon / arm64 preferred)
- Python 3.11
- `uv`

Quick setup:
1. `git clone https://github.com/NAKAK10/ptarmigan-flow.git`
2. `cd ptarmigan-flow`
3. `uv sync --extra dev`
4. `uv run ptarmigan-flow doctor`
5. `uv run pytest`

Useful files when changing behavior:
- `src/ptarmigan_flow/cli.py` (CLI)
- `src/ptarmigan_flow/homebrew_bootstrap.py` (Homebrew startup / self-repair)
- `Formula/ptarmigan-flow.rb` (distribution formula)
