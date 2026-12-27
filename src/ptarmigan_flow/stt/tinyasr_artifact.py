"""Pinned TinyASR upstream, model files, cache layout and native library setup.

TinyASR (https://github.com/dkaraush/tinyasr) is GPL-3.0-or-later. Its library and
model files are never committed or bundled: models are fetched on first use and the
shared library is built locally from the pinned upstream revision.

This module has no third-party imports so that factory/config validation stays cheap.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

TINYASR_LICENSE = "GPL-3.0-or-later"
TINYASR_DEFAULT_REPO = "dkaraush/tinyasr"
# Verified revision (upstream library API version 10).
TINYASR_DEFAULT_REF = "39021c5372df3d311c9968583c60331e03ab097b"
TINYASR_API_VERSION = 10

TINYASR_HOME_ENV = "PTARMIGAN_TINYASR_HOME"
TINYASR_LIB_ENV = "PTARMIGAN_TINYASR_LIB"
TINYASR_REF_ENV = "PTARMIGAN_TINYASR_REF"
TINYASR_REPO_ENV = "PTARMIGAN_TINYASR_REPO"

TINYASR_SETUP_COMMAND = "uv run python -m ptarmigan_flow.stt.tinyasr_artifact setup"
TINYASR_VAD_FILE = "silero_vad.onnx.gz"

# Git blob SHA-1 of each gzipped file in models/ at TINYASR_DEFAULT_REF. These are
# only enforced when the default repo and ref are in use.
TINYASR_PINNED_BLOBS: dict[str, str] = {
    "am.tzf.gz": "16a7dd25be899759c681947841406842d7687f32",
    "ar.tzf.gz": "e5b5af55e1ffcb6a8810ac80c3f84070c519e02d",
    "be.tzf.gz": "4511fad2161cfce94c09f848f9a7ce9930f0c2af",
    "bg-sr-hr-bs-sl-mk.tzf.gz": "b9ac452fb4267758da0232cb4420d6fa2fa7e804",
    "bn.tzf.gz": "ee34ebaeaf5d2688142e9a1fb9daab21744f19a0",
    "el.tzf.gz": "5818dac493899ecc51719473660717419e3ff072",
    "en-es-it-pt.tzf.gz": "fa7fd4dd5521159511303a93b307cef17dfbd7b7",
    "en-fa.tzf.gz": "7e05ada18689b74815f301c02157c898bbd855a5",
    "en-km.tzf.gz": "d27d2c9df9ecf6fdb60a7a4f5a08e22a402c2264",
    "en-ru-uk.tzf.gz": "b3c9fc7d8f0270eaeae847dfb85d43e81450308f",
    "fa.tzf.gz": "548616f1c77cf1bc24e23b851b1d4f83310f2871",
    "fr-de.tzf.gz": "12ade73014b8d33d2b7b12fa23b8e8fd5e9180e0",
    "gu-bn-pa-si-or-as.tzf.gz": "55dd275c1bdfaf5ed1d01f5681bac8d145a0c1f2",
    "he.tzf.gz": "31950e1a4d12af7f8964f91aefaf7d0b8449eb45",
    "hi-mr-ur.tzf.gz": "27176a4e7ca0cb5f1b4fe709a5c60c257c372aeb",
    "hu-fi-et.tzf.gz": "06470ed242f8447ce4fbd9ff5474ab6a1bc18161",
    "id-ms.tzf.gz": "e62b09365ba24bfeb475a8704dd6c37104669bf6",
    "ja.tzf.gz": "72c82e4d2acc91d8a00adabec8f50d2e7c1266e4",
    "ka-hy.tzf.gz": "912d07579523bce90740b97f6c34507873ecd3dd",
    "kk-ky.tzf.gz": "2c7ee4f5d434a94861f4b47bc2fa406a59605ee1",
    "ko.tzf.gz": "f9bdfb76ffc02fc10a2ae16b1b759f62f5679b08",
    "ku.tzf.gz": "de6b8d4792a4e1aaaba0ccf8cc228ff0fa72f65a",
    "lt-lv.tzf.gz": "86b59bf69fd4cba0d93dbf651f8c6f20320f57d8",
    "mn.tzf.gz": "a41a44c3da359041fa0ba9e0a9220cd4bd11a799",
    "my.tzf.gz": "43675ed1906ef782fd3e6638925d9512b7a50d9a",
    "nl-sv-no-da-is-af.tzf.gz": "3899856af968762647f00c6d296a93497e87b93b",
    "pl-cs-sk.tzf.gz": "793fdfaa21522e330f0e2d62b8bd8154be4d40df",
    "ro-sq.tzf.gz": "46092b338d97dc2892daa5025f33ea5ce5cccf6c",
    "silero_vad.onnx.gz": "a7c248644718ed29544de783889463a292995045",
    "ta-te-kn-ml.tzf.gz": "023013fca051f4992c716fc187a42eb3ffd15deb",
    "tg.tzf.gz": "4890e8659d226ac50c34392eb592f522c1387aa7",
    "th-lo.tzf.gz": "63c26a1290c918b402e7cb198f3a9e934bc73ff5",
    "tk.tzf.gz": "4747052681da3087fc354083ac8924fad98e2e24",
    "tr-az.tzf.gz": "1aaa2c366bd33dc6d269f126d5704a2b4aecc2c7",
    "tt-ba.tzf.gz": "a1416247f9cfb009222f5ae4fe6ee2463b132fdb",
    "uz.tzf.gz": "c401f86636f691edb358866ac1deafed68cc812f",
    "vi.tzf.gz": "eeb9ddeb0ea627bf6e808eb1381d3c5a2d6fd790",
    "yue.tzf.gz": "072482a3ba57013df0d1028769ff7af8dfa1e42d",
    "zh.tzf.gz": "ba43ae0609a817720c61a403bf7f7dd3039740b4",
}

# English is in four files. Upstream offers it only from en-ru-uk (web/index.html, and
# the English row of benchmark.html); the other three just keep English words inside
# their own languages.
_PREFERRED_MODEL_STEMS = {"en": "en-ru-uk"}

ProgressCallback = Callable[[float | None, str], None]


def _model_file_stems() -> list[str]:
    return sorted(
        name.removesuffix(".tzf.gz") for name in TINYASR_PINNED_BLOBS if name.endswith(".tzf.gz")
    )


def normalize_tinyasr_language(language: str) -> str:
    """Canonicalize a language code: ``JA`` -> ``ja``, ``UZ-Cyrl`` -> ``uz-Cyrl``.

    The primary subtag is lowercased (upstream language codes are lowercase); any
    script/region subtags are kept as written.
    """
    code = language.strip()
    if not code or any(sep in code for sep in ",; \t"):
        raise ValueError(
            f"TinyASR takes exactly one language code (example: tinyasr:ja); got {language!r}"
        )
    base, sep, rest = code.partition("-")
    return f"{base.lower()}{sep}{rest}"


def resolve_tinyasr_model_file(language: str) -> str:
    """Map a language code (``ja``, ``uz-Cyrl``...) to the upstream gzipped model file.

    A preferred file, then one named after the language alone, wins over the first
    multi-language file (alphabetically) listing the language.
    """
    code = normalize_tinyasr_language(language)
    base = code.split("-", 1)[0]
    if base in _PREFERRED_MODEL_STEMS:
        return f"{_PREFERRED_MODEL_STEMS[base]}.tzf.gz"
    stems = _model_file_stems()
    if base in stems:
        return f"{base}.tzf.gz"
    for stem in stems:
        if base in stem.split("-"):
            return f"{stem}.tzf.gz"
    raise ValueError(
        f"TinyASR has no model for language {code!r}. Supported language codes: "
        + ", ".join(tinyasr_language_codes())
    )


def tinyasr_token_language(model: str) -> str | None:
    """Primary language a ``tinyasr:<code>`` token recognizes; None for other backends."""
    prefix, _sep, code = model.strip().partition(":")
    if prefix.strip().lower() != "tinyasr":
        return None
    return code.strip().split("-", 1)[0].lower()


def tinyasr_token_for_language(language: str) -> str | None:
    """Model token for a transcription language, or None when TinyASR has no model.

    Region subtags are dropped (``en-US`` -> ``tinyasr:en``): upstream rejects them.
    """
    base = language.strip().split("-", 1)[0].lower()
    return f"tinyasr:{base}" if base in tinyasr_language_codes() else None


def tinyasr_token_after_language_change(model: str, language: str) -> str | None:
    """The model to use once the user changes the language to ``language``.

    Other backends and a TinyASR model already recognizing the language are returned
    unchanged; None means TinyASR has no model for the language.
    """
    current = tinyasr_token_language(model)
    if current is None or current == language.strip().split("-", 1)[0].lower():
        return model
    return tinyasr_token_for_language(language)


def tinyasr_language_codes() -> list[str]:
    codes: set[str] = set()
    for stem in _model_file_stems():
        codes.update(stem.split("-"))
    return sorted(codes)


def tinyasr_repo() -> str:
    return os.environ.get(TINYASR_REPO_ENV, "").strip() or TINYASR_DEFAULT_REPO


def tinyasr_ref() -> str:
    return os.environ.get(TINYASR_REF_ENV, "").strip() or TINYASR_DEFAULT_REF


def tinyasr_is_pinned() -> bool:
    return tinyasr_repo() == TINYASR_DEFAULT_REPO and tinyasr_ref() == TINYASR_DEFAULT_REF


def tinyasr_home() -> Path:
    explicit = os.environ.get(TINYASR_HOME_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
    return cache_home / "ptarmigan-flow" / "tinyasr"


def _safe_ref_dir(ref: str) -> str:
    """Turn a git ref into a single, non-traversing directory name."""
    name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in ref)
    if not name.strip("."):
        # "", ".", ".." (and other dot-only names) would resolve to a parent directory.
        raise ValueError(
            f"{TINYASR_REF_ENV}={ref!r} is not a usable git ref; set it to a commit, tag "
            f"or branch name, or unset it to use the pinned {TINYASR_DEFAULT_REF[:12]}"
        )
    return name


def _rmtree_within(target: Path, parent: Path) -> None:
    """Delete ``target`` only if it resolves strictly inside ``parent``."""
    resolved_parent = parent.resolve()
    resolved = target.resolve()
    if resolved == resolved_parent or not resolved.is_relative_to(resolved_parent):
        raise RuntimeError(f"Refusing to delete {target}: it is not inside {parent}")
    shutil.rmtree(resolved)


def tinyasr_models_dir() -> Path:
    return tinyasr_home() / "models" / _safe_ref_dir(tinyasr_ref())


def tinyasr_library_filename() -> str:
    if sys.platform == "darwin":
        return "libtinyasr.dylib"
    if sys.platform == "win32":
        return "tinyasr.dll"
    return "libtinyasr.so"


def tinyasr_default_library_path() -> Path:
    return tinyasr_home() / "lib" / _safe_ref_dir(tinyasr_ref()) / tinyasr_library_filename()


def tinyasr_explicit_library_path() -> Path | None:
    """Library path set via ``PTARMIGAN_TINYASR_LIB`` (whether or not it exists)."""
    explicit = os.environ.get(TINYASR_LIB_ENV, "").strip()
    return Path(explicit).expanduser() if explicit else None


def find_tinyasr_library() -> Path | None:
    try:
        path = tinyasr_explicit_library_path() or tinyasr_default_library_path()
    except ValueError:  # unusable PTARMIGAN_TINYASR_REF; setup reports why
        return None
    return path if path.is_file() else None


def _setup_action() -> str:
    if getattr(sys, "frozen", False):
        return "press Download on the TinyASR card in Settings"
    return f"run `{TINYASR_SETUP_COMMAND}`"


def tinyasr_setup_guidance() -> str:
    if getattr(sys, "frozen", False):
        return f"TinyASR native library is not set up; {_setup_action()}."
    return (
        "TinyASR native library is not set up. Build it from the pinned upstream "
        f"({tinyasr_repo()}@{tinyasr_ref()[:12]}, {TINYASR_LICENSE}) with "
        f"`{TINYASR_SETUP_COMMAND}` (or `bash scripts/setup-tinyasr.sh`; requires git and a "
        f"Rust toolchain >= 1.85), or set {TINYASR_LIB_ENV} to a prebuilt "
        f"{tinyasr_library_filename()}."
    )


def tinyasr_library_repair_guidance() -> str:
    """How to recover from a library that exists but cannot be used."""
    explicit = tinyasr_explicit_library_path()
    if explicit is not None:
        return (
            f"The library comes from {TINYASR_LIB_ENV}={explicit} and is never overwritten "
            f"by setup. Point {TINYASR_LIB_ENV} at a working {tinyasr_library_filename()}, "
            f"or unset it (`unset {TINYASR_LIB_ENV}`) and {_setup_action()} "
            "to build the pinned upstream."
        )
    if getattr(sys, "frozen", False):
        return f"To rebuild it, delete {tinyasr_default_library_path()} and {_setup_action()}."
    return (
        f"Rebuild it with `{TINYASR_SETUP_COMMAND}` (setup re-checks the existing library "
        "and rebuilds it when it cannot be loaded)."
    )


def tinyasr_model_cache_guidance() -> str:
    return (
        f"If the cached model files are corrupted, delete {tinyasr_models_dir()} and "
        f"{_setup_action()} to download them again."
    )


@dataclass(frozen=True, slots=True)
class TinyASRModelPaths:
    asr: Path
    vad: Path


def _uncompressed_name(gz_name: str) -> str:
    return gz_name.removesuffix(".gz")


def tinyasr_cached_model_paths(language: str) -> TinyASRModelPaths | None:
    try:
        model_dir = tinyasr_models_dir()
    except ValueError:  # unusable PTARMIGAN_TINYASR_REF; fetching reports why
        return None
    asr = model_dir / _uncompressed_name(resolve_tinyasr_model_file(language))
    vad = model_dir / _uncompressed_name(TINYASR_VAD_FILE)
    try:
        if all(path.is_file() and path.stat().st_size > 0 for path in (asr, vad)):
            return TinyASRModelPaths(asr=asr, vad=vad)
    except OSError:
        return None
    return None


def git_blob_sha1(path: Path) -> str:
    size = path.stat().st_size
    digest = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_url(gz_name: str) -> str:
    return f"https://raw.githubusercontent.com/{tinyasr_repo()}/{tinyasr_ref()}/models/{gz_name}"


def _download(url: str, destination: Path, progress: ProgressCallback, label: str) -> None:
    # Shared with speech.cpp: the frozen app's OpenSSL may lack system roots.
    from ptarmigan_flow.stt.speech_cpp_installer import _ssl_context

    request = Request(url, headers={"User-Agent": "ptarmigan-flow"})
    with (
        urlopen(request, timeout=60, context=_ssl_context()) as response,
        destination.open("wb") as out,
    ):
        total = int(response.headers.get("Content-Length") or 0)
        received = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            received += len(chunk)
            progress(min(received / total, 1.0) if total else None, f"downloading {label}")


def _fetch_one(gz_name: str, model_dir: Path, progress: ProgressCallback) -> Path:
    target = model_dir / _uncompressed_name(gz_name)
    if target.is_file() and target.stat().st_size > 0:
        return target
    model_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=model_dir, prefix=".fetch-") as tmp:
        compressed = Path(tmp) / gz_name
        _download(_model_url(gz_name), compressed, progress, gz_name)
        expected = TINYASR_PINNED_BLOBS.get(gz_name) if tinyasr_is_pinned() else None
        if expected is not None:
            progress(None, f"verifying {gz_name}")
            actual = git_blob_sha1(compressed)
            if actual != expected:
                raise RuntimeError(
                    f"TinyASR model {gz_name} failed verification (git blob {actual}, "
                    f"expected {expected})"
                )
        partial = Path(tmp) / target.name
        with gzip.open(compressed, "rb") as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        os.replace(partial, target)
    return target


def ensure_tinyasr_models(
    language: str,
    *,
    progress_callback: ProgressCallback | None = None,
) -> TinyASRModelPaths:
    """Fetch (once) and return the uncompressed model + Silero VAD files for a language."""
    progress = progress_callback or (lambda *_: None)
    cached = tinyasr_cached_model_paths(language)
    if cached is not None:
        progress(1.0, "ready")
        return cached
    model_dir = tinyasr_models_dir()
    vad = _fetch_one(TINYASR_VAD_FILE, model_dir, progress)
    asr = _fetch_one(resolve_tinyasr_model_file(language), model_dir, progress)
    progress(1.0, "ready")
    return TinyASRModelPaths(asr=asr, vad=vad)


def _build_env() -> dict[str, str]:
    """Environment whose PATH also covers tools a Finder-launched app cannot see."""
    extra = [str(Path.home() / ".cargo/bin"), "/opt/homebrew/bin", "/usr/local/bin"]
    path = os.environ.get("PATH") or os.defpath
    return dict(os.environ, PATH=os.pathsep.join([path, *extra]))


def _require_build_tools(env: dict[str, str]) -> None:
    """Name everything that is missing at once; never install or prompt for it."""
    missing: list[str] = []
    if sys.platform == "darwin":
        # Without the developer tools /usr/bin/git and cc are stubs that open an
        # install dialog, so ask xcode-select instead of running them.
        probe = subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True, check=False)
        if probe.returncode != 0:
            missing.append("Xcode Command Line Tools (run `xcode-select --install` in Terminal)")
    if not missing and shutil.which("git", path=env["PATH"]) is None:
        missing.append("git")
    if shutil.which("cargo", path=env["PATH"]) is None:
        missing.append("a Rust toolchain >= 1.85 (https://rustup.rs)")
    if missing:
        raise RuntimeError(
            f"Building TinyASR requires {' and '.join(missing)}. Install what is missing and retry."
        )


def _run_build_step(
    args: list[str], *, cwd: Path, env: dict[str, str], log: Callable[[str], None]
) -> None:
    """Run one git/cargo command, forwarding output and keeping its tail for errors."""
    tail: deque[str] = deque(maxlen=6)
    with subprocess.Popen(
        args,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            if line := line.strip():
                log(line)
                tail.append(line)
    if process.returncode != 0:
        detail = " ".join(tail)[-600:]
        raise RuntimeError(
            f"`{' '.join(args[:2])}` failed with status {process.returncode}: {detail}"
        )


def build_tinyasr_library(*, log: Callable[[str], None] = print) -> Path:
    """Clone the pinned upstream and build the C API as a shared library."""
    ref = tinyasr_ref()
    sources_root = tinyasr_home() / "src"
    source = sources_root / _safe_ref_dir(ref)  # validates the ref before anything else
    env = _build_env()
    _require_build_tools(env)
    if not (source / "Cargo.toml").is_file():
        sources_root.mkdir(parents=True, exist_ok=True)
        # Check out beside the final path so an interrupted fetch is never built.
        staging = sources_root / f".{source.name}.partial"
        for stale in (source, staging):
            if stale.exists():
                _rmtree_within(stale, sources_root)
        url = f"https://github.com/{tinyasr_repo()}.git"
        log(f"Fetching {url} @ {ref}")
        staging.mkdir()
        # Fetch only source at the ref; models are downloaded separately on demand.
        for args in (
            ["init", "-q"],
            ["remote", "add", "origin", url],
            ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", ref],
            ["sparse-checkout", "set", "--no-cone", "/*", "!/models/", "!/web/"],
            ["checkout", "-q", "FETCH_HEAD"],
        ):
            _run_build_step(["git", *args], cwd=staging, env=env, log=log)
        os.replace(staging, source)
    log("Building TinyASR shared library (cargo, release)")
    _run_build_step(
        [
            "cargo",
            "rustc",
            "--release",
            "--lib",
            "--features",
            "c-api",
            "--crate-type",
            "cdylib",
        ],
        cwd=source,
        env=env,
        log=log,
    )
    built = source / "target" / "release" / tinyasr_library_filename()
    if not built.is_file():
        raise RuntimeError(f"TinyASR build finished but {built} was not produced")
    destination = tinyasr_default_library_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Install via rename so a (possibly loaded) previous library is replaced, not
    # rewritten in place.
    staged = destination.with_name(f".{destination.name}.tmp")
    shutil.copy2(built, staged)
    os.replace(staged, destination)
    log(f"Installed {destination}")
    return destination


def _library_problem(path: Path) -> str | None:
    """Load ``path`` like the backend does; return why it is unusable, or None."""
    from ptarmigan_flow.stt.tinyasr import TinyASRLibrary

    try:
        TinyASRLibrary.load(path)
    except RuntimeError as exc:
        # Drop the generic repair hint; callers print context-specific guidance.
        return str(exc).replace(tinyasr_library_repair_guidance(), "").strip()
    return None


def ensure_tinyasr_library(*, log: Callable[[str], None] = print) -> Path:
    """Return a loadable library, building the default one if missing or broken."""
    explicit = tinyasr_explicit_library_path()
    if explicit is not None:
        if explicit.is_file():
            problem = _library_problem(explicit)
        else:
            problem = f"{explicit} does not exist"
        if problem is None:
            log(f"library: {explicit} (from {TINYASR_LIB_ENV})")
            return explicit
        raise RuntimeError(
            f"{TINYASR_LIB_ENV} library is not usable: {problem}. "
            f"{tinyasr_library_repair_guidance()}"
        )

    existing = find_tinyasr_library()
    if existing is not None:
        problem = _library_problem(existing)
        if problem is None:
            log(f"library: {existing} (already built)")
            return existing
        log(f"library: {existing} is not usable, rebuilding ({problem})")
    built = build_tinyasr_library(log=log)
    problem = _library_problem(built)
    if problem is not None:
        # Leave nothing behind that would make the model look ready to use.
        built.unlink(missing_ok=True)
        raise RuntimeError(f"The TinyASR library was built but is not usable: {problem}")
    return built


def _main(argv: list[str]) -> int:
    command = argv[0] if argv else "setup"
    if command not in {"setup", "status"}:
        print("usage: python -m ptarmigan_flow.stt.tinyasr_artifact [setup [LANG...] | status]")
        return 2
    print(f"TinyASR {tinyasr_repo()}@{tinyasr_ref()} ({TINYASR_LICENSE}); home={tinyasr_home()}")
    if command == "status":
        library = find_tinyasr_library()
        print(f"library: {library or 'missing'}")
        print(f"models: {tinyasr_models_dir()}")
        return 0 if library else 1
    try:
        ensure_tinyasr_library()
        for language in argv[1:] or ["ja"]:
            paths = ensure_tinyasr_models(language)
            print(f"models[{language}]: {paths.asr} + {paths.vad}")
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"machine: {platform.system()} {platform.machine()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
