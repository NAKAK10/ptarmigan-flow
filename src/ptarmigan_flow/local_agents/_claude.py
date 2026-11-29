import json
import stat
import sys
from pathlib import Path

from ._process import (
    CORRECTION_SCHEMA,
    LocalAgentError,
    allowed_environment,
    json_object,
    managed_plists,
    require_no_local_policy,
    run,
    structured_correction,
)

_SETTINGS = {
    "disableClaudeAiConnectors": True,
    "disableArtifact": True,
    "permissions": {"denyInsteadOfPrompting": True},
}


def _managed_paths() -> tuple[Path, ...]:
    system = (
        Path("/Library/Application Support/ClaudeCode")
        if sys.platform == "darwin"
        else Path("/etc/claude-code")
    )
    return (
        system / "managed-settings.json",
        system / "managed-settings.d",
        system / "managed-mcp.json",
        *managed_plists("com.anthropic.claudecode"),
    )


def _require_no_cached_policy(config_home: Path) -> None:
    cache = config_home / "remote-settings.json"
    try:
        try:
            mode = cache.lstat().st_mode
        except FileNotFoundError:
            return
        if stat.S_ISREG(mode) and json_object(cache.read_text(encoding="utf-8")) == {}:
            return
    except (OSError, UnicodeError, LocalAgentError):
        pass
    raise LocalAgentError("Claude Code remote managed configuration is present or inaccessible.")


def correct(prompt: str, timeout: float, cwd: Path, model: str | None) -> str:
    env = allowed_environment(
        "HOME", "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"
    )
    config_home = Path(env.get("CLAUDE_CONFIG_DIR", ""))
    if not config_home.is_absolute():
        env.pop("CLAUDE_CONFIG_DIR", None)
        config_home = Path.home() / ".claude"
    require_no_local_policy("Claude Code", _managed_paths())
    _require_no_cached_policy(config_home)

    args = [
        "-p",
        "--safe-mode",
        "--setting-sources",
        "",
        "--settings",
        json.dumps(_SETTINGS),
        "--disable-slash-commands",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--no-chrome",
        "--permission-prompts",
        "none",
        "--no-session-persistence",
        "--max-turns",
        "1",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(CORRECTION_SCHEMA),
    ]
    if model is not None:
        args.extend(["--model", model])
    result = json_object(run("claude", args, prompt, timeout, cwd, env=env))
    if (
        result.get("type", "result") != "result"
        or result.get("subtype", "success") != "success"
        or result.get("is_error") is not False
        or result.get("stop_reason") not in (None, "end_turn", "stop_sequence", "tool_use")
        or result.get("terminal_reason") not in (None, "completed")
        or result.get("api_error_status") is not None
        or result.get("permission_denials")
        or result.get("refusal")
        or result.get("local_command")
        or result.get("deferred_tool_use")
    ):
        raise LocalAgentError("Claude did not complete the correction.")
    return structured_correction(result.get("structured_output"))
