# PyInstaller injects the build API and SPECPATH when evaluating this file.
# ruff: noqa: F821
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from importlib.util import find_spec
from pathlib import Path

from PyInstaller import isolated
from PyInstaller.utils.hooks import (
    collect_all,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)


def _app_version() -> str:
    env_version = os.environ.get("APP_VERSION")
    if env_version:
        return env_version
    try:
        return _dist_version("ptarmigan-flow")
    except PackageNotFoundError:
        return "0.0.0"


def _target_arch() -> str:
    requested = os.environ.get("PYINSTALLER_TARGET_ARCH")
    if requested:
        if requested not in {"arm64", "x86_64", "universal2"}:
            raise ValueError(f"Unsupported PYINSTALLER_TARGET_ARCH: {requested}")
        return requested
    machine = platform.machine()
    return "arm64" if machine == "arm64" else "x86_64"


block_cipher = None
ROOT = Path(SPECPATH).parents[1]
SRC = ROOT / "src"
# The release venv does not install ptarmigan_flow itself, so expose the source
# tree for collect_submodules (its isolated subprocess inherits sys.path).
sys.path.insert(0, str(SRC))
APP_ICON = ROOT / "assets/icon/PtarmiganFlow.icns"
WEBUI_SOURCE = ROOT / "src/ptarmigan_flow/webui"
RESOURCES_SOURCE = ROOT / "src/ptarmigan_flow/resources"
APP_VERSION = _app_version()
TARGET_ARCH = _target_arch()
BUNDLE_KANARIA = os.environ.get("PTARMIGAN_BUNDLE_KANARIA") == "1"
datas = [
    (str(ROOT / "config.example.toml"), "."),
    (str(WEBUI_SOURCE), "ptarmigan_flow/webui"),
    (str(RESOURCES_SOURCE / "PtarmiganFlow.icns"), "ptarmigan_flow/resources"),
    (str(RESOURCES_SOURCE / "status-bar-icon.png"), "ptarmigan_flow/resources"),
]
binaries = []

# Backends kept out of the app build. The MLX engines are bundled (below) so
# Apple Silicon users can run Moonshine + MLX-Whisper + Granite(MLX) + Voxtral(MLX)
# locally; only the heavy Torch/Transformers fallbacks (used on non-MLX systems)
# and the test helper stay excluded.
OPTIONAL_BACKEND_MODULE_PREFIXES = (
    "ptarmigan_flow.stt.granite_transformers",
    "ptarmigan_flow.stt.voxtral_transformers",
    "ptarmigan_flow.stt._test_support",
)

# torch is pulled into the release venv by mlx-whisper's metadata but no bundled
# backend imports it. transformers, numba and scipy are NOT excluded: mlx-audio's
# Granite model loads its tokenizer through transformers, and mlx_whisper imports
# numba + scipy at package import time.
OPTIONAL_BACKEND_PACKAGE_EXCLUDES = (
    "torch",
    "torchvision",
    "torchaudio",
    "sklearn",
    "pytest",
)

RELEASE_BACKEND_PACKAGES = (
    "moonshine_voice",
    "mlx",
    "mlx_audio",
    "mlx_whisper",
    "voxmlx",
    "mistral_common",
)

X86_64_BACKEND_PACKAGES = ("moonshine_voice",)

MOONSHINE_EXCLUDED_BASENAMES = {
    "libmoonshine.so",
    "beckett.wav",
    "two_cities.wav",
}

MOONSHINE_EXCLUDED_HIDDENIMPORTS = {
    "moonshine_voice.libmoonshine",
}

# Modules that are only reachable via string references (e.g. importlib.resources)
# or are core to the app; the build must fail if submodule collection misses them.
REQUIRED_APP_MODULES = (
    "ptarmigan_flow.resources",
    "ptarmigan_flow.process_memory",
    "ptarmigan_flow.web_bridge",
    "ptarmigan_flow.daemon",
    "ptarmigan_flow.stt.haas",
    "ptarmigan_flow.stt.haas_artifact",
    "ptarmigan_flow.stt.haas_live",
    "ptarmigan_flow.stt.haas_runtime",
    "ptarmigan_flow.stt.speech_cpp_installer",
)

# Third-party modules the app imports at runtime. The release venv installs
# packaging/macos/requirements-release.txt rather than pyproject.toml, so a
# dependency missing there would silently produce an app that cannot open its
# WKWebView window; fail the build instead.
REQUIRED_RUNTIME_MODULES = (
    "objc",
    "AppKit",
    "Foundation",
    "WebKit",
    "Quartz",
    "AVFoundation",
    "ApplicationServices",
    "ServiceManagement",
    "huggingface_hub",
    "tqdm",
)

# arm64 builds must ship the MLX backends (issue #20). They are installed via
# arch-marked lines in requirements-release.txt, so a missing or mis-marked line
# would otherwise silently produce an app with only Moonshine selectable.
REQUIRED_ARM64_RUNTIME_MODULES = (
    "mlx",
    "mlx_audio",
    "mlx_whisper",
    "voxmlx",
    "mistral_common",
    "transformers",
    "numba",
    "scipy",
)


def _keep_release_module(name: str) -> bool:
    return not name.startswith(OPTIONAL_BACKEND_MODULE_PREFIXES)


def _required_runtime_modules(arch: str) -> tuple[str, ...]:
    if arch == "x86_64":
        return REQUIRED_RUNTIME_MODULES
    return REQUIRED_RUNTIME_MODULES + REQUIRED_ARM64_RUNTIME_MODULES


def _release_backend_packages(arch: str) -> tuple[str, ...]:
    if arch == "x86_64":
        return X86_64_BACKEND_PACKAGES
    return RELEASE_BACKEND_PACKAGES


def _drop_unneeded_moonshine_entries(entries):
    return [entry for entry in entries if Path(entry[0]).name not in MOONSHINE_EXCLUDED_BASENAMES]


_missing_runtime_modules = [
    name for name in _required_runtime_modules(TARGET_ARCH) if find_spec(name) is None
]
if _missing_runtime_modules:
    raise SystemExit(
        f"Required runtime modules {_missing_runtime_modules} are not importable "
        f"from the build environment ({sys.executable}); add the corresponding "
        "packages to packaging/macos/requirements-release.txt."
    )

_app_submodules = collect_submodules("ptarmigan_flow")
_missing_app_modules = sorted(set(REQUIRED_APP_MODULES) - set(_app_submodules))
if _missing_app_modules:
    raise SystemExit(
        "collect_submodules('ptarmigan_flow') did not find required modules "
        f"{_missing_app_modules} (found {len(_app_submodules)} submodules); "
        f"check that {SRC} is importable from the build environment."
    )

hiddenimports = [name for name in _app_submodules if _keep_release_module(name)]


@isolated.decorate
def _check_kanaria_runtime():
    from sherpa_onnx import OfflineRecognizer

    if not callable(OfflineRecognizer.from_transducer):
        raise RuntimeError("Missing Sherpa-ONNX transducer API")


if BUNDLE_KANARIA:
    if TARGET_ARCH != "arm64" or platform.machine() != "arm64":
        raise SystemExit("Kanaria bundling requires a native arm64 build.")
    _kanaria_distributions = ("sherpa-onnx", "sherpa-onnx-core")
    try:
        for distribution in _kanaria_distributions:
            if _dist_version(distribution) != "2.0.3":
                raise RuntimeError(f"{distribution} must be version 2.0.3")
        _check_kanaria_runtime()
    except (PackageNotFoundError, RuntimeError) as exc:
        raise SystemExit(
            "Install packaging/macos/requirements-kanaria-arm64.txt into the build "
            f"environment before enabling Kanaria bundling. {exc}"
        ) from exc
    # The extension and its @rpath-linked dylibs come from separate wheels.
    # Keep the dylibs beside the extension and let PyInstaller rewrite/sign them.
    _kanaria_libraries = collect_dynamic_libs("sherpa_onnx")
    if not any(
        Path(source).name == "libonnxruntime.dylib" and dest == "sherpa_onnx/lib"
        for source, dest in _kanaria_libraries
    ):
        raise SystemExit("Missing Sherpa-ONNX libonnxruntime.dylib beside the extension.")
    binaries += _kanaria_libraries
    hiddenimports += ["sherpa_onnx.lib._sherpa_onnx"]
    for distribution in _kanaria_distributions:
        datas += copy_metadata(distribution)

# The app bundles the MLX inference engines so any supported MLX model works
# locally; model weights themselves are downloaded on demand at runtime. Torch /
# Transformers fallbacks remain CLI/Homebrew-only to keep the artifact smaller.
_backend_packages = _release_backend_packages(TARGET_ARCH)
for package in _backend_packages:
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_all(package)
    if package == "moonshine_voice":
        # moonshine-voice macOS wheels (≤0.0.59) ship a Linux ELF named
        # libmoonshine.so due to a packaging bug. Exclude it from datas,
        # binaries, and hidden imports so PyInstaller never attempts Mach-O
        # analysis on it.
        pkg_datas = _drop_unneeded_moonshine_entries(pkg_datas)
        pkg_binaries = _drop_unneeded_moonshine_entries(pkg_binaries)
        pkg_hiddenimports = [
            name for name in pkg_hiddenimports if name not in MOONSHINE_EXCLUDED_HIDDENIMPORTS
        ]
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hiddenimports

a = Analysis(
    [str(ROOT / "src/ptarmigan_flow/macos_app.py")],
    pathex=[str(ROOT), str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        *OPTIONAL_BACKEND_MODULE_PREFIXES,
        *OPTIONAL_BACKEND_PACKAGE_EXCLUDES,
        *(["sherpa_onnx"] if not BUNDLE_KANARIA else []),
    ],
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PtarmiganFlow",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(APP_ICON),
    target_arch=TARGET_ARCH,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PtarmiganFlow",
)
app = BUNDLE(
    coll,
    name="PtarmiganFlow.app",
    icon=str(APP_ICON),
    bundle_identifier="com.ptarmiganflow.app",
    info_plist={
        "CFBundleDisplayName": "PtarmiganFlow",
        "CFBundleIconFile": "PtarmiganFlow.icns",
        "CFBundleName": "PtarmiganFlow",
        "CFBundleShortVersionString": APP_VERSION,
        "CFBundleVersion": APP_VERSION,
        "LSMinimumSystemVersion": "14.0",
        "LSUIElement": True,
        "NSMicrophoneUsageDescription": (
            "PtarmiganFlow records audio only while the hotkey is held."
        ),
        "NSAppleEventsUsageDescription": (
            "PtarmiganFlow sends text to the active app when you release the hotkey."
        ),
    },
)
