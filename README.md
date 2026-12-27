<div align="center">
  <img src="https://github.com/user-attachments/assets/2d14cfd0-ec79-4b31-b634-e7c995528726" alt="ptarmigan flow banner" width="800">
</div>

# ptarmigan-flow

## Document

- Public site: https://nakak10.github.io/ptarmigan-flow/

A push-to-talk transcription daemon for macOS.
It records only while a global hotkey is held, and when released it transcribes with Moonshine and pastes into the active app.
It uses Moonshine from the official repository: https://github.com/moonshine-ai/moonshine

[日本語](./README.ja.md)

For detailed operational notes, edge cases, troubleshooting, and full command/config reference, see [README.llm.md](./README.llm.md).

## For LLM Agents
Fetch the installation guide and follow it:

```bash
curl -s https://raw.githubusercontent.com/NAKAK10/ptarmigan-flow/main/README.llm.md
```

## Quickstart
```bash
brew install ptarmigan-flow
ptarmigan-flow doctor
ptarmigan-flow check-permissions --request
ptarmigan-flow run
```
`pflow` is a shorthand alias, so `pflow doctor` / `pflow run` also work.

The recording start sound is off by default. On macOS, turn it on in **Settings → Recording start sound**
and set **Recording start sound volume** from 0% to 100% (default 40%).
Run `pflow config audio` to edit both settings interactively, or run
`pflow config audio --recording-start-sound-volume 0.65` to set the volume to 65%.
Restart voice input to apply the changes.

If playback audio quality drops while recording (for example with Bluetooth headsets),
set `audio.input_device_policy = "playback_friendly"` and keep `audio.input_device` unset.

## Download the Mac App
Download the signed and notarized build for your Mac from GitHub Releases:

- Apple Silicon: https://github.com/NAKAK10/ptarmigan-flow/releases/latest/download/PtarmiganFlow-macos-arm64.zip
- Intel: https://github.com/NAKAK10/ptarmigan-flow/releases/latest/download/PtarmiganFlow-macos-x86_64.zip

The Intel build uses the pinned `moonshine-voice==0.0.49` version by checking
out `moonshine-ai/moonshine`, building Moonshine from source, and bundling the
official `onnxruntime-osx-x86_64` binary before the release workflow validates
the native libraries.

Unzip `PtarmiganFlow-macos-arm64.zip` or `PtarmiganFlow-macos-x86_64.zip`, move `PtarmiganFlow.app` to Applications, open it, and use the setup window to check Microphone, Accessibility, and Input Monitoring permissions.

To update the app, choose **Check for Updates…** in the `Pt` menu bar menu. The app also checks once shortly after launch and shows **Update to vX.Y.Z…** in the menu when a new release is available. Updating downloads the release for your Mac, verifies its code signature, Gatekeeper approval, Team ID, bundle ID, and version, then replaces the app in place and relaunches it. Permissions carry over because the signature stays the same. If the app cannot replace itself (for example, it is not in a writable folder such as Applications, or it is a local development build), it opens the release page instead.

Maintainer release setup, including Pages and Apple signing secrets, is documented in [docs/release-prep.md](docs/release-prep.md).

### Permission shows "ON" in System Settings but the app still says it is not granted

This affects **locally built / unsigned (ad-hoc signed) apps only** — the signed and
notarized release builds above are not affected.

macOS ties Accessibility and Input Monitoring permissions to the app's code signature. An
ad-hoc signed build has no stable identity, so macOS matches by a hash (`cdhash`) that changes
**every time you rebuild**. After a rebuild, System Settings keeps showing the app as "ON", but
that grant is bound to the previous build, so the new binary is not actually trusted and the
setup window stays on the Accessibility / Input Monitoring step.

Re-grant the permission for the current build:

```bash
tccutil reset Accessibility com.ptarmiganflow.app
tccutil reset ListenEvent com.ptarmiganflow.app
```

Then relaunch the app and allow it again in **System Settings → Privacy & Security →
Accessibility / Input Monitoring** (removing the existing entry with "−" and re-adding it is the
most reliable). The onboarding then detects the grant and advances on its own. You need to repeat
this after each rebuild unless you sign the app with a stable signing identity.

## Usage Sample Video

https://github.com/user-attachments/assets/f763be1b-54af-4342-886d-016837be7884

## Command Reference
For optional Japanese Haas Q8_0 recognition, the Mac app's Settings Haas card offers
**Install speech.cpp** / **Retry** for pinned speech.cpp 0.20.0 on Apple Silicon
(including Rosetta). Manual speech.cpp >=0.20.0 installation remains available;
Intel Macs require a compatible source build. See [Haas setup and limitations](docs/haas.md)
for runtime precedence and the separate GGUF model download. Your current model stays selected
until you explicitly choose Haas in Settings or `pflow list model`.

### Core Commands
| Command | Description |
| --- | --- |
| `ptarmigan-flow init` | Interactively edit `config.toml` with current values as defaults. |
| `ptarmigan-flow run` | Run the background daemon. |
| `ptarmigan-flow update` | Update the Homebrew install and refresh the installed launch agent if present. |
| `ptarmigan-flow install-launch-agent` | One-time setup: install the launchd agent for auto-start at login. |
| `ptarmigan-flow restart-launch-agent` | Restart the launchd agent to apply newly granted macOS permissions. |

For full command list and options:
- `ptarmigan-flow --help`
- `ptarmigan-flow <command> --help`

## Installation (Homebrew)
### Fast path (recommended)
```bash
brew install ptarmigan-flow
```

### Optional helper (legacy migration + retry)
```bash
./scripts/install_brew.sh
```

### Troubleshooting install failures
If `brew install ptarmigan-flow` fails with:
`Broken Python installation, platform.mac_ver() returned an empty value`

The formula now validates `/usr/local/opt/python@3.11` and automatically
falls back to `/opt/homebrew/opt/python@3.11` when available.
If both runtimes are unhealthy, repair Python and retry:

```bash
brew reinstall python@3.11
./scripts/install_brew.sh
```

If you still see the same error, your tap may still have an older formula.
Refresh the tap and reinstall:

```bash
brew untap nakak10/ptarmigan-flow
brew tap nakak10/ptarmigan-flow https://github.com/NAKAK10/ptarmigan-flow
brew update
brew reinstall ptarmigan-flow
```

Update / uninstall:
```bash
pflow update
brew uninstall ptarmigan-flow
```
`pflow update` runs `brew upgrade ptarmigan-flow` and refreshes the installed launch agent when present.

## Model and Language Selection
Use `pflow list model` to select verified STT presets. To search public Hugging Face Hub ASR models, run:

```bash
pflow list model --hub-search whisper --backend mlx --limit 20
```

Hub results are marked `unverified Hub result`; they keep the same `stt.model = "<backend>:<repo_id>"` format. `HF_TOKEN` is optional and is only used to raise rate limits or access models your account can see.

Use `pflow config language` or `pflow init` to select `en`, `ja`, `zh`, or a custom language code with descriptions.

### Kanaria Japanese transcription

The optional [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria) preset runs on
the CPU and returns a transcript when you finish recording. It supports Japanese
utterances up to 60 seconds. In a local Apple Silicon build with Kanaria bundled,
choose Kanaria and Japanese in Settings and use the model card's Download button.
Cohere Transcribe 2.0 Nano is the packaged app default on Apple Silicon.

For the Python CLI, install the runtime in the environment that runs `pflow`.

```bash
uv pip install --only-binary :all: 'sherpa-onnx==2.0.3'
pflow config language  # Choose ja
pflow list model       # Choose kanaria:Parakeet-Inc/kanaria
```

The first CLI run downloads the four INT8 preset files (about 287 MB). The app and
CLI share the Hugging Face cache and can transcribe offline after setup.

### TinyASR

[TinyASR](https://github.com/dkaraush/tinyasr) is a small INT4 recognizer with models
for 75 languages (about 30–39 MB per model). Select it with one language code as the
model id, for example `stt.model = "tinyasr:ja"`. Recognition runs after you finish
recording (no live incremental text).

In the Mac app, open **Settings** and choose **Language** (English, Japanese or
Chinese). The TinyASR card switches to that language's model: press **Download**, then
select and save it. If TinyASR is already selected, changing the language moves the
selection too; the new model is never downloaded on its own. The first Download builds
the library on your Mac and fetches the model; it needs the Xcode Command Line Tools and
[Rust](https://rustup.rs) 1.85 or later, and the card tells you what is missing. From
the CLI:

```bash
pflow config language                     # a selected TinyASR model follows the language
pflow download-model --model tinyasr:ja   # same build + download (git, C toolchain, Rust)
pflow list model                          # lists TinyASR for the configured language
```

Other languages can be set directly, for example `stt.model = "tinyasr:ko"` in
`config.toml`. English uses the `en-ru-uk` model.

The library is built and models are downloaded into `~/.cache/ptarmigan-flow/tinyasr`
(override with `PTARMIGAN_TINYASR_HOME`). The TinyASR revision is pinned and model
files are checked against it; `PTARMIGAN_TINYASR_REF` selects another revision and
`PTARMIGAN_TINYASR_LIB` points to a prebuilt library.

**License:** TinyASR, including its model files, is licensed under
**GPL-3.0-or-later**. It is not committed to this repository or bundled in the Mac
app; you build and download it yourself.

## Optional AI text correction

Enable correction in **Settings → LLM Correction** or with `pflow config text`. In addition
to Ollama and LM Studio, you can opt in to Codex, Claude Code, or OpenCode. OpenCode 1.19.0
requires a saved provider API key and an explicit `provider/model`. Agent CLIs can send
transcripts and glossary terms to a cloud service.
See [agent CLI setup and configuration](README.llm.md#agent-cli-correction).

Set **Readable formatting** (`[text.llm_correction] readable_format = "off" | "email" | "chat"`)
to have the LLM add line breaks. `"email"` puts the greeting on its own line and separates
paragraphs with blank lines; `"chat"` puts one sentence per line with blank lines only at topic
changes. Legacy `true`/`false` still work (`true` means `"email"`). It only works while LLM correction runs. Output with line
breaks is pasted through the clipboard (replacing its contents) even in `direct_typing` mode so chat apps do not send
the message early. Text beyond `max_input_chars` (default 500) is not formatted.

### LLM Correction Glossary
Register preferred spellings for the LLM correction step (`[text.llm_correction].glossary`):

```bash
pflow glossary list                  # show registered terms
pflow glossary add issue PR          # add terms (duplicates are skipped)
pflow glossary remove PR             # remove terms
```
