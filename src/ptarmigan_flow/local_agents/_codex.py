import json
import os
from pathlib import Path

from ._process import (
    CORRECTION_SCHEMA,
    LocalAgentError,
    isolated_environment,
    json_events,
    json_object,
    managed_plists,
    require_no_local_policy,
    run,
    structured_correction,
    write_private_json,
)

_AUTH_ENV = ("CODEX_API_KEY", "CODEX_ACCESS_TOKEN")
_DISABLED_FEATURES = (
    "hooks",
    "shell_tool",
    "shell_snapshot",
    "apps",
    "plugins",
    "multi_agent",
    "multi_agent_v2",
    "code_mode",
    "code_mode_only",
    "code_mode_host",
    "view_image",
    "image_generation",
)


def _managed_paths() -> tuple[Path, ...]:
    system = Path("/etc/codex")
    return (
        system / "config.toml",
        system / "managed_config.toml",
        system / "requirements.toml",
        *managed_plists("com.openai.codex"),
    )


def _auth_environment(cwd: Path) -> dict[str, str]:
    source_home = Path(os.environ.get("CODEX_HOME", ""))
    if not source_home.is_absolute():
        source_home = Path.home() / ".codex"
    source = source_home / "auth.json"

    env = isolated_environment(cwd)
    env.update({name: os.environ[name] for name in _AUTH_ENV if os.environ.get(name, "").strip()})
    codex_home = cwd / "codex"
    codex_home.mkdir(mode=0o700)
    env["CODEX_HOME"] = str(codex_home)
    if source.is_file():
        auth = json_object(source.read_text(encoding="utf-8"))
        tokens = auth.get("tokens")
        if isinstance(tokens, dict):
            # A refresh could rotate the real login's token and strand it when this copy is deleted.
            tokens["refresh_token"] = ""
        write_private_json(codex_home / "auth.json", auth)
    elif not any(name in env for name in _AUTH_ENV):
        raise LocalAgentError("Codex correction requires file-based CLI login or a Codex token.")
    return env


def correct(prompt: str, timeout: float, cwd: Path, model: str | None) -> str:
    require_no_local_policy("Codex", _managed_paths())
    env = _auth_environment(cwd)
    schema = cwd / "correction.schema.json"
    schema.write_text(json.dumps(CORRECTION_SCHEMA), encoding="utf-8")
    # shell_tool controls shell registration even when unified_exec is forced on.
    disabled_features = [arg for feature in _DISABLED_FEATURES for arg in ("--disable", feature)]
    args = [
        "-a",
        "never",
        "exec",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        *disabled_features,
        "-c",
        'web_search="disabled"',
        "-c",
        "mcp_servers={}",
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        'cli_auth_credentials_store="file"',
        "--output-schema",
        str(schema),
        "--json",
    ]
    if model is not None:
        args.extend(["--model", model])
    stdout = run("codex", [*args, "-"], prompt, timeout, cwd, env=env)
    return _parse(stdout)


def _parse(stdout: str) -> str:
    final = None
    completed = False
    for event in json_events(stdout):
        event_type = event.get("type")
        if completed:
            raise LocalAgentError("Codex returned events after the completed turn.")
        if event_type == "turn.completed":
            completed = True
        elif event_type in ("item.started", "item.updated", "item.completed"):
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") not in (
                "agent_message",
                "reasoning",
            ):
                raise LocalAgentError("Codex returned an unexpected item.")
            if item.get("type") == "agent_message" and event_type == "item.completed":
                final = item.get("text")
        elif event_type not in ("thread.started", "turn.started"):
            raise LocalAgentError("Codex did not complete the correction.")

    if not completed or not isinstance(final, str):
        raise LocalAgentError("Codex did not complete the correction.")
    return structured_correction(json_object(final))
