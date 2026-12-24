# Haas Japanese v1.5 (Q8_0)

Haas is an optional Japanese recognizer. Your current model, language and other
settings stay unchanged until you explicitly select it. This integration supports
only `haas:sakasegawa/Haas-ja-v1.5-GGUF`, using its pinned Q8_0 file. It does not
make arbitrary Hugging Face GGUF models compatible with speech.cpp, llama.cpp,
Ollama or LM Studio.

## Install speech.cpp from the Mac app

On Apple Silicon, open Settings and use **Install speech.cpp** on the Haas card
(or **Retry** after a failure). This also works when the app runs under Rosetta
on Apple Silicon. The app downloads only the official pinned speech.cpp **0.20.0
macOS arm64 Metal ZIP**, verifies its hardcoded SHA256, and installs the standalone
`speech` executable at:

```text
~/Library/Application Support/ptarmigan-flow/runtimes/speech.cpp/0.20.0/macos-arm64-metal/speech
```

No sudo, Homebrew or shell changes are needed. Existing external executables and
configuration are left untouched. Explicitly installing through the app activates
this managed runtime unless `PTARMIGAN_FLOW_SPEECH_CPP_PATH` overrides it. Failed
installs preserve the previous managed copy. Installing speech.cpp does not
download the GGUF model; use the separate model Download action below.

Intel Macs have no official upstream macOS binary and cannot use this app-managed
installer. Use the manual/source installation instructions below. The installer
is a Settings action; there is no corresponding `pflow` installation command.

## Manual runtime installation (CLI or source build)

Install **nyosegawa/speech.cpp 0.20.0 or later** using its
[installation documentation](https://github.com/nyosegawa/speech.cpp/blob/v0.20.0/docs/install.md)
and [release archives](https://github.com/nyosegawa/speech.cpp/releases). Choose the
archive for your platform and verify its release SHA256SUMS before installing.
The macOS release is for Apple Silicon; Intel Macs need a compatible source build.
The executable is not bundled with Ptarmigan Flow; manual installation remains
available for CLI users and compatible source builds.

Confirm the installation yourself with `speech --version`; it must identify itself
as `speech.cpp` and report at least `0.20.0`.

Executable discovery searches, in order:

1. `PTARMIGAN_FLOW_SPEECH_CPP_PATH`: one executable path, including paths with spaces;
   arguments or shell commands are not accepted. An invalid override is an error.
2. The managed runtime at the Application Support path above.
3. `PATH`.
4. `~/.local/bin/speech` (the official installer's command location).
5. `/opt/homebrew/bin/speech`, then `/usr/local/bin/speech`.

For example, a CLI session can use
`export PTARMIGAN_FLOW_SPEECH_CPP_PATH="/absolute/path/to/speech"`.
A Finder-launched app may not inherit shell exports or Homebrew's PATH. Installing
through the Haas card or at a searched location avoids depending on those exports.
Restart the app after changing its runtime environment. Availability discovery checks paths only;
background preflight checks the version, checksum and an actual short recognition.

## Choose the model and language

In Settings, choose **Japanese** in Language and **Haas Japanese v1.5 (Q8_0)** in
the existing model selector, then save. A conflicting English or Chinese selection
is rejected with guidance; selecting Haas does not silently change your language.
The model card remains visible before speech.cpp is installed and explains the
runtime requirement. **Automatic** is also available for Haas, but the model still
recognizes Japanese only. Other backends' language behavior is unchanged.
When leaving Haas with `auto` selected, explicitly choose a language supported by
the next backend. In the CLI, choose `ja` first with `pflow config language`, then
change the model; the GUI lets you change both fields before saving.

For the CLI:

```sh
pflow config language       # choose ja before selecting Haas
pflow list model            # choose haas:sakasegawa/Haas-ja-v1.5-GGUF
pflow download-model --model haas:sakasegawa/Haas-ja-v1.5-GGUF
pflow doctor
pflow run
```

`pflow config stt` also includes the preset. Or explicitly set both values in
`~/.config/ptarmigan-flow/config.toml`:

```toml
language = "ja" # "auto" is also accepted for Haas

[stt]
model = "haas:sakasegawa/Haas-ja-v1.5-GGUF"
```

The separate GUI model Download action and CLI download command fetch only
`Haas-629M-ja-v1.5-Q8_0.gguf` (683,840,800 bytes), from revision
`ddee7137f2df76c246607664c136d2a29aba30a2`. Its SHA-256 is
`33e969d6609e7f511b2bdadbbe32630ce86ec68f179c9d8ee51639d07aea294b`.
These values come from the
[speech.cpp 0.20.0 catalog](https://github.com/nyosegawa/speech.cpp/blob/v0.20.0/tools/catalog/catalog.json).
Other quantizations, old revisions and README-only snapshots do not count as
downloaded. Cache status checks the exact filename and size; downloading and
preflight verify the checksum. To repair corrupt cached bytes, run the explicit
`download-model --model ...` command again, or explicitly retry the GUI download;
both verify the checksum and re-fetch if needed. Ordinary GUI status stays a
cheap filename/size check.

The cache respects `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME` and
`XDG_CACHE_HOME`, falling back to `~/.cache/huggingface/hub`. A complete pinned
file works offline. CLI startup downloads a missing file after permissions are
checked; the GUI uses its existing download/progress flow before startup.

## Fillers / output style

Ptarmigan Flow defaults to `intended` for Haas-ja-v1.5, which removes fillers
such as えーと and あの along with restarts for more readable text. To keep them
as spoken, choose `verbatim` in Mac app Settings under **Filler handling
(Haas v1.5)** (**フィラー処理**) or run `pflow config stt`. You can also set
the mode in your config file.

```toml
[stt.haas]
transcript_mode = "verbatim"
```

The setting applies to live, one-shot, and resident worker transcription.
If dictation is already running, stop and start it to load the new mode.
Enabled LLM correction can also remove fillers after transcription, including
when Haas uses `verbatim`.

## Latency and recording limits

Haas v1.5 uses speech.cpp 0.20.0 for live incremental transcription. With
streaming enabled, `direct_typing` output, and LLM correction off, partial text
appears while you hold the hotkey. Speech.cpp processes 160 ms chunks
(`chunk_size_ms=160`) with 400 ms of audio after each one (`right_context_ms=400`)
and uses silero-vad to segment speech. Algorithmic latency is about 0.56 seconds,
plus processing time. That is the shortest latency the
[Haas-ja-v1.5 model card](https://huggingface.co/third-intelligence/Haas-ja-v1.5)
recommends; its accuracy is slightly lower than at the 0.8-second default.
Loading the model can delay the first partial update.

Speech.cpp automatically fetches the 1.2 MB silero-vad model on first live use
and caches it locally. If live transcription fails, for example when using VAD
offline before the first download, release runs offline one-shot transcription on
the full recording. On release the app reconciles the final transcript with any
text already typed and appends the remaining text.

With streaming disabled, the default one-shot path starts a fresh process and
loads the weights after release. OS file caches and runtime or driver caches
can speed up subsequent loads. Preflight runs a separate short probe and
discards its text.

In a limited local smoke on an M3 with 16 GB RAM using the previous Haas preset,
the same synthesized Japanese utterance was recognized exactly in two `ja`
adapter calls and one `auto` call. Initial preflight took 5.63 seconds;
the following adapter calls took 0.26–0.32 seconds, and repeated raw CLI calls
took 0.22–0.30 seconds. These are observations from one short input and machine,
not a robust benchmark, guaranteed latency or a comparison with Whisper accuracy.

The existing `[model] device` setting is honored: `cpu` passes `--device cpu`,
`gpu` explicitly requests a GPU, and `auto` lets speech.cpp choose the first GPU
or the CPU when none is available. The app's existing `mps` default maps to
`auto`, allowing Metal on supported Macs without passing an unsupported literal
`mps`. Other values, including runtime-specific device names, are rejected by
this adapter with guidance to choose one of these settings.

Use short push-to-talk utterances in one-shot mode. The model can drop sentences
in long, multi-sentence recordings, and its attention memory grows with input
length. Live mode uses VAD segmentation with a 60-second maximum speech segment.
The default recording limit is 30 seconds.

Requests have a 20–60 second inference timeout. Nonzero exits, model-limited or
incomplete results, and malformed output are errors. Stopping voice input
cancels the owned process and cleans up any temporary WAV.
Actual end-to-end latency and recognition quality depend on the machine and audio;
no benchmark result is promised by this integration.

### Experimental resident worker

With Haas already selected and installed, start a CLI trial with a 30-second
idle limit:

```sh
PFLOW_HAAS_WORKER_IDLE_SECONDS=30 pflow run
```

The variable accepts whole seconds from 1 through 120. Unset, `0`, or invalid
values use the standard per-utterance process. The first eligible recording
starts a worker after the normal one-shot preflight. Later 16 kHz recordings
reuse its loaded model while the worker is resident. The idle limit starts
again after each completed recognition. At expiry the worker exits and the
next eligible recording starts a fresh process. Its model can occupy RAM or
GPU memory during this interval.

The worker requires a compatible speech.cpp protocol-4 handshake. If startup
fails, the CLI uses one-shot inference with the same runtime, language and
device for the rest of the session. Other input rates use one-shot inference.
After audio goes to the worker, a timeout or bad response fails that utterance
and shuts down the worker. A protocol violation also disables the worker for
the rest of the session. Ctrl-C and SIGTERM stop and reap it.

For a local comparison, DEBUG logging includes `haas_worker_timing` with
cold startup and request durations and `haas_worker_lifecycle` with the reason
the process was reaped. These records omit paths, audio and transcripts. CPU
recognition was checked with synthesized audio. Metal performance and idle
CPU and memory usage still need measurement on the trial machine.
