import json
import os
import sys
from pathlib import Path
from time import monotonic

from ._process import (
    LocalAgentError,
    corrected_text,
    find_executable,
    isolated_environment,
    json_events,
    json_object,
    managed_plists,
    require_no_local_policy,
    run,
    write_private_json,
)

_AGENT = "ptarmigan-text-correction"
_DENY = {"*": "deny", "external_directory": "deny"}
# The isolation flags and config precedence below are verified for this release.
_SUPPORTED_VERSION = "1.19.0"


def _managed_paths() -> tuple[Path, ...]:
    if sys.platform == "darwin":
        return Path("/Library/Application Support/opencode"), *managed_plists("ai.opencode.managed")
    return (Path("/etc/opencode"),)


def _api_key(provider: str) -> str:
    data_home = Path(os.environ.get("XDG_DATA_HOME", ""))
    if not data_home.is_absolute():
        data_home = Path.home() / ".local" / "share"
    auth = data_home / "opencode" / "auth.json"
    entry = None
    if auth.is_file():
        try:
            entry = json_object(auth.read_text(encoding="utf-8")).get(provider)
        except (FileNotFoundError, LocalAgentError, UnicodeError):
            pass
    if isinstance(entry, dict):
        if entry.get("type") != "api":
            raise LocalAgentError("OpenCode correction supports saved API keys only.")
        key = entry.get("key")
        if isinstance(key, str) and key.strip():
            return key
    raise LocalAgentError("OpenCode needs an API key saved by the CLI for the selected provider.")


def correct(prompt: str, timeout: float, cwd: Path, model: str | None) -> str:
    deadline = monotonic() + timeout
    selected_model = model or ""
    provider, _, model_id = selected_model.partition("/")
    if not provider or not model_id or model_id.startswith("/"):
        raise LocalAgentError("OpenCode requires an explicit provider/model.")
    policy_paths = _managed_paths()
    require_no_local_policy("OpenCode", policy_paths)
    key = _api_key(provider)

    env = isolated_environment(cwd)
    env.update(
        OPENCODE_DB=":memory:",
        OPENCODE_DISABLE_PROJECT_CONFIG="1",
        OPENCODE_DISABLE_CLAUDE_CODE="1",
        OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
        OPENCODE_DISABLE_EXTERNAL_SKILLS="1",
        OPENCODE_DISABLE_MODELS_FETCH="1",
        OPENCODE_DISABLE_AUTOUPDATE="1",
        OPENCODE_DISABLE_AUTOCOMPACT="1",
    )
    executable = str(Path(find_executable("opencode", env.get("PATH", ""))).resolve(strict=True))
    version = run(
        "opencode",
        ["--version"],
        "",
        deadline - monotonic(),
        cwd,
        env=env,
        executable=executable,
    )
    if version.strip() != _SUPPORTED_VERSION:
        raise LocalAgentError(f"OpenCode correction requires CLI version {_SUPPORTED_VERSION}.")
    require_no_local_policy("OpenCode", policy_paths)

    auth_dir = Path(env["XDG_DATA_HOME"]) / "opencode"
    auth_dir.mkdir(mode=0o700, exist_ok=True)
    write_private_json(auth_dir / "auth.json", {provider: {"type": "api", "key": key}})
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(
        {
            "enabled_providers": [provider],
            "permission": _DENY,
            # Agent-specific rules are evaluated after the built-in and global rules.
            "agent": {_AGENT: {"mode": "primary", "permission": _DENY}},
            "share": "disabled",
        }
    )
    args = [
        "run",
        "--pure",
        "--format",
        "json",
        "--agent",
        _AGENT,
        "--title",
        "Text correction",
        "--model",
        selected_model,
    ]
    stdout = run(
        "opencode",
        args,
        prompt,
        deadline - monotonic(),
        cwd,
        env=env,
        executable=executable,
    )
    return _parse(stdout)


def _parse(stdout: str) -> str:
    parts = []
    completed = False
    for event in json_events(stdout):
        event_type = event.get("type")
        if event_type in ("step_start", "reasoning"):
            continue
        if event_type not in ("text", "step_finish") or completed:
            raise LocalAgentError("OpenCode did not complete the correction.")
        part = event.get("part")
        if not isinstance(part, dict):
            raise LocalAgentError("OpenCode returned an invalid event.")
        if event_type == "step_finish":
            if part.get("reason") != "stop":
                raise LocalAgentError("OpenCode did not complete the correction.")
            completed = True
        else:
            text = part.get("text")
            if not isinstance(text, str):
                raise LocalAgentError("OpenCode returned an invalid text event.")
            parts.append(text)
    if not completed:
        raise LocalAgentError("OpenCode did not complete the correction.")
    return corrected_text("\n".join(parts))
