import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

from ptarmigan_flow.local_agents import (
    LocalAgentError,
    _claude,
    _codex,
    _opencode,
    _process,
    correct,
)

SYSTEM = "文字起こしを修正する"
TRANSCRIPT = "private transcript → こんちは"
CORRECTED = "こんにちは。\u2028次の行です。\nよろしく。"
PRIVATE = "private diagnostic payload"
OPENCODE_MODEL = "provider/vendor/model:free"
OPENCODE_KEY = "fake-selected-key"
OPENCODE_AUTH = {
    "provider": {
        "type": "api",
        "key": OPENCODE_KEY,
        "url": "https://private.invalid/",
        "metadata": {"baseURL": "https://private.invalid/"},
    },
    "provider/vendor": {"type": "api", "key": "fake-key-for-wrong-split"},
    "openai": {"type": "oauth", "access": "fake-oauth"},
    "https://private.invalid/": {"type": "wellknown", "key": "KEY", "token": "fake-org-token"},
}
CODEX_AUTH = {
    "auth_mode": "chatgpt",
    "tokens": {"access_token": "fake-access-token", "refresh_token": "fake-refresh-token"},
}
PRIVATE_DIRS = (
    "HOME",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_STATE_HOME",
    "TMPDIR",
)
UNRELATED_ENV = (
    "OPENCODE_CONFIG",
    "OPENCODE_CONFIG_DIR",
    "OPENCODE_AUTO_SHARE",
    "OPENCODE_AUTH_CONTENT",
    "OPENCODE_PERMISSION",
    "OPENCODE_MODELS_URL",
    "OPENCODE_TEST_MANAGED_CONFIG_DIR",
    "OPENCODE_EXPERIMENTAL",
    "ANTHROPIC_BASE_URL",
    "OPENAI_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "HTTPS_PROXY",
    "NODE_OPTIONS",
    "BASH_ENV",
    "CODEX_CONFIG",
    "OPENAI_BASE_URL",
)


def _jsonl(*events):
    return "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events)


def _codex_item(text, *, event="item.completed", kind="agent_message"):
    return {"type": event, "item": {"type": kind, "text": text}}


def _opencode_text(text):
    return {"type": "text", "part": {"type": "text", "text": text}}


CODEX_RESULT = _codex_item(json.dumps({"corrected_text": CORRECTED}, ensure_ascii=False))
CODEX_DONE = {"type": "turn.completed", "usage": {}}
OPENCODE_DONE = {"type": "step_finish", "part": {"type": "step-finish", "reason": "stop"}}
CLAUDE_RESULT = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "stop_reason": "tool_use",
    "result": "This field can include commentary.",
    "structured_output": {"corrected_text": CORRECTED},
}


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    home = tmp_path / "home"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "capture.json"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / "claude-config"))
    monkeypatch.setenv("CODEX_HOME", str(home / "codex"))
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_ACCESS_TOKEN", raising=False)
    monkeypatch.setenv("PWD", PRIVATE)
    monkeypatch.setenv("CLAUDECODE", "nested")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "parent")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fake-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")
    for name in (*UNRELATED_ENV, "OPENCODE_DB", "OPENCODE_CONFIG_CONTENT"):
        monkeypatch.setenv(name, PRIVATE)
    _write_json(home / "data/opencode/auth.json", OPENCODE_AUTH)
    (home / "data/opencode/opencode.db").write_text(PRIVATE, encoding="utf-8")
    _write_json(home / "codex/auth.json", CODEX_AUTH)
    for name in ("AGENTS.md", "config.toml", "rules/default.rules", "skills/custom/SKILL.md"):
        path = home / "codex" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(PRIVATE, encoding="utf-8")
    monkeypatch.setattr(_opencode, "_managed_paths", lambda: ())
    monkeypatch.setattr(_codex, "_managed_paths", lambda: ())
    monkeypatch.setattr(_claude, "_managed_paths", lambda: ())

    real_popen = subprocess.Popen
    installed = set()

    def guarded_popen(argv, **kwargs):
        assert Path(argv[0]) in installed
        return real_popen(argv, **kwargs)

    monkeypatch.setattr(_process.subprocess, "Popen", guarded_popen)

    def install(provider, output=b"", *, directory=bin_dir, stderr="", status=0, version="1.19.0"):
        binary = directory / ("claude" if provider == "claude-code" else provider)
        directory.mkdir(parents=True, exist_ok=True)
        binary.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "argv = sys.argv[1:]\n"
            "assert all("
            f"{SYSTEM!r} not in value and {TRANSCRIPT!r} not in value "
            "for value in os.environ.values())\n"
            "env = dict(os.environ)\n"
            "auth = None\n"
            "if 'OPENCODE_DB' in env:\n"
            "    auth = Path(env['XDG_DATA_HOME']) / 'opencode/auth.json'\n"
            "elif 'CODEX_HOME' in env:\n"
            "    auth = Path(env['CODEX_HOME']) / 'auth.json'\n"
            "schema = Path(argv[argv.index('--output-schema') + 1]) "
            "if '--output-schema' in argv else None\n"
            "data = dict(argv=argv, executable=sys.argv[0], env=env, cwd=os.getcwd(), "
            "schema=json.loads(schema.read_bytes()) if schema else None, "
            "auth=json.loads(auth.read_text()) if auth and auth.is_file() else None, "
            "auth_link=auth.is_symlink() if auth else None, "
            "auth_mode=auth.stat().st_mode & 0o777 if auth and auth.is_file() else None, "
            "auth_dir=sorted(p.name for p in auth.parent.iterdir()) "
            "if auth and auth.parent.is_dir() else [], "
            f"dirs={{name: Path(env[name]).stat().st_mode & 0o777 for name in {PRIVATE_DIRS!r}}} "
            "if auth else {}, "
            "stdin=sys.stdin.buffer.read().decode('utf-8'))\n"
            "if argv == ['--version']:\n"
            f"    Path({str(capture.with_name('probe.json'))!r}).write_text(json.dumps(data))\n"
            f"    print({version!r})\n"
            "    sys.exit(0)\n"
            f"Path({str(capture)!r}).write_text(json.dumps(data), encoding='utf-8')\n"
            f"sys.stderr.write({stderr!r})\n"
            f"sys.stdout.buffer.write({output!r})\n"
            f"sys.exit({status})\n",
            encoding="utf-8",
        )
        binary.chmod(0o700)
        installed.add(binary)
        return capture

    return install


@pytest.mark.parametrize(
    ("provider", "model", "stdout", "required_args"),
    [
        (
            "claude-code",
            "sonnet[1m]",
            json.dumps(CLAUDE_RESULT),
            [
                "-p",
                "--safe-mode",
                "--setting-sources",
                "",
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
            ],
        ),
        (
            "codex",
            "gpt-5.4",
            _jsonl(
                {"type": "thread.started"},
                {"type": "turn.started"},
                _codex_item("interim"),
                _codex_item("reasoning", kind="reasoning"),
                CODEX_RESULT,
                _codex_item("partial", event="item.updated"),
                CODEX_DONE,
            ),
            [
                "-a",
                "never",
                "exec",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--ephemeral",
                "--ignore-user-config",
                "--ignore-rules",
                "--disable",
                "hooks",
                "--disable",
                "shell_tool",
                "--disable",
                "shell_snapshot",
                "--disable",
                "apps",
                "--disable",
                "plugins",
                "--disable",
                "multi_agent",
                "--disable",
                "multi_agent_v2",
                "--disable",
                "code_mode",
                "--disable",
                "code_mode_only",
                "--disable",
                "code_mode_host",
                "--disable",
                "view_image",
                "--disable",
                "image_generation",
                "-c",
                'web_search="disabled"',
                "-c",
                "mcp_servers={}",
                "-c",
                "project_doc_max_bytes=0",
                "-c",
                'cli_auth_credentials_store="file"',
                "--json",
            ],
        ),
        (
            "opencode",
            OPENCODE_MODEL,
            _jsonl(
                {"type": "step_start", "part": {"type": "step-start"}},
                _opencode_text("こんにちは。\u2028次の行です。"),
                _opencode_text("よろしく。"),
                OPENCODE_DONE,
            ),
            [
                "run",
                "--pure",
                "--format",
                "json",
                "--agent",
                "ptarmigan-text-correction",
                "--title",
                "Text correction",
            ],
        ),
    ],
)
def test_fake_cli_contract(provider, model, stdout, required_args, tmp_path, fake_cli):
    capture = fake_cli(provider, stdout.encode("utf-8"))
    assert correct(provider, SYSTEM, TRANSCRIPT, timeout=5, model=model) == CORRECTED

    call = json.loads(capture.read_bytes())
    cwd = Path(call["cwd"])
    assert not cwd.exists()
    assert cwd != Path.cwd()
    assert call["stdin"] == f"{SYSTEM}\n\n{TRANSCRIPT}"
    assert SYSTEM not in str(call["argv"]) and TRANSCRIPT not in str(call["argv"])
    env = call["env"]
    assert SYSTEM not in str(env) and TRANSCRIPT not in str(env)
    assert {"PWD", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", *UNRELATED_ENV}.isdisjoint(env)

    args = call["argv"]
    schema = {
        "type": "object",
        "properties": {"corrected_text": {"type": "string"}},
        "required": ["corrected_text"],
        "additionalProperties": False,
    }
    if provider == "claude-code":
        assert env["HOME"] == str(tmp_path / "home")
        assert env["CLAUDE_CONFIG_DIR"] == str(tmp_path / "home" / "claude-config")
        assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "fake-token"
        assert env["ANTHROPIC_API_KEY"] == "fake-anthropic-key"
        index = args.index("--json-schema")
        assert json.loads(args[index + 1]) == schema
        del args[index : index + 2]
        index = args.index("--settings")
        assert json.loads(args[index + 1]) == {
            "disableClaudeAiConnectors": True,
            "disableArtifact": True,
            "permissions": {"denyInsteadOfPrompting": True},
        }
        del args[index : index + 2]
    else:
        assert {"CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"}.isdisjoint(env)
        assert all(Path(env[name]).parent.resolve() == cwd for name in PRIVATE_DIRS)
        assert call["dirs"] == dict.fromkeys(PRIVATE_DIRS, 0o700)
        assert call["auth_mode"] == 0o600
        assert call["auth_link"] is False
        assert call["auth_dir"] == ["auth.json"]

    if provider == "codex":
        index = args.index("--output-schema")
        assert Path(args[index + 1]).parent.resolve() == cwd
        del args[index : index + 2]
        assert call["schema"] == schema
        assert Path(env["CODEX_HOME"]).parent.resolve() == cwd
        assert call["auth"] == {
            "auth_mode": "chatgpt",
            "tokens": {"access_token": "fake-access-token", "refresh_token": ""},
        }
        assert json.loads((tmp_path / "home/codex/auth.json").read_bytes()) == CODEX_AUTH

    if provider == "opencode":
        for flag in (
            "PROJECT_CONFIG",
            "CLAUDE_CODE",
            "DEFAULT_PLUGINS",
            "EXTERNAL_SKILLS",
            "MODELS_FETCH",
            "AUTOUPDATE",
            "AUTOCOMPACT",
        ):
            assert env[f"OPENCODE_DISABLE_{flag}"] == "1"
        assert env["OPENCODE_DB"] == ":memory:"
        assert call["auth"] == {"provider": {"type": "api", "key": OPENCODE_KEY}}
        assert OPENCODE_KEY not in str(args) and OPENCODE_KEY not in str(env)
        assert json.loads((tmp_path / "home/data/opencode/auth.json").read_bytes()) == OPENCODE_AUTH
        permission = {"*": "deny", "external_directory": "deny"}
        assert json.loads(env["OPENCODE_CONFIG_CONTENT"]) == {
            "enabled_providers": ["provider"],
            "permission": permission,
            "agent": {"ptarmigan-text-correction": {"mode": "primary", "permission": permission}},
            "share": "disabled",
        }
        probe = json.loads(capture.with_name("probe.json").read_bytes())
        assert probe["cwd"] == call["cwd"]
        assert probe["executable"] == call["executable"]
        assert Path(probe["executable"]).is_absolute()
        assert probe["stdin"] == ""
        assert probe["auth"] is None
        assert {"OPENCODE_CONFIG_CONTENT", *UNRELATED_ENV}.isdisjoint(probe["env"])

    expected_prompt_args = ["-"] if provider == "codex" else []
    assert args == [*required_args, "--model", model, *expected_prompt_args]


@pytest.mark.parametrize(
    ("provider", "output"),
    [
        ("claude-code", json.dumps({"is_error": True, "result": PRIVATE})),
        ("claude-code", json.dumps({**CLAUDE_RESULT, "stop_reason": "refusal"})),
        ("claude-code", json.dumps({**CLAUDE_RESULT, "stop_reason": "max_tokens"})),
        (
            "claude-code",
            json.dumps({**CLAUDE_RESULT, "terminal_reason": "api_error"}),
        ),
        ("claude-code", json.dumps({**CLAUDE_RESULT, "subtype": "error_max_turns"})),
        (
            "claude-code",
            json.dumps({**CLAUDE_RESULT, "structured_output": {"corrected_text": "  "}}),
        ),
        ("claude-code", json.dumps({"is_error": False, "result": PRIVATE})),
        ("claude-code", PRIVATE),
        ("claude-code", b"\xff"),
        ("codex", _jsonl(CODEX_RESULT, {"type": "turn.failed", "error": PRIVATE})),
        ("codex", _jsonl(CODEX_RESULT, {"type": "error", "message": PRIVATE})),
        ("codex", _jsonl(CODEX_RESULT, _codex_item(PRIVATE, kind="command_execution"), CODEX_DONE)),
        (
            "codex",
            _jsonl(_codex_item(PRIVATE, event="item.started", kind="mcp_tool_call"), CODEX_DONE),
        ),
        ("codex", _jsonl(CODEX_RESULT)),
        ("codex", _jsonl(CODEX_RESULT, _codex_item(PRIVATE), CODEX_DONE)),
        ("codex", _jsonl(_codex_item('{"corrected_text": ""}'), CODEX_DONE)),
        ("opencode", _jsonl(_opencode_text(PRIVATE), {"type": "error", "error": PRIVATE})),
        ("opencode", _jsonl(_opencode_text(PRIVATE), {"type": "tool_use"}, OPENCODE_DONE)),
        (
            "opencode",
            _jsonl(_opencode_text(PRIVATE), {"type": "step_finish", "part": {"reason": "length"}}),
        ),
        ("opencode", _jsonl(_opencode_text(PRIVATE))),
        ("opencode", _jsonl(OPENCODE_DONE)),
    ],
)
def test_output_failures_are_redacted(provider, output, fake_cli):
    stdout = output.encode("utf-8") if isinstance(output, str) else output
    capture = fake_cli(provider, stdout, stderr=PRIVATE)
    model = OPENCODE_MODEL if provider == "opencode" else None
    with pytest.raises(LocalAgentError) as raised:
        correct(provider, SYSTEM, TRANSCRIPT, timeout=5, model=model)
    assert capture.exists()
    _assert_redacted(raised.value)


@pytest.mark.parametrize("model", [None, "model", "provider/", "provider//model"])
def test_opencode_requires_provider_and_model(model, fake_cli):
    capture = fake_cli("opencode")
    with pytest.raises(LocalAgentError, match="explicit provider/model"):
        correct("opencode", SYSTEM, TRANSCRIPT, timeout=5, model=model)
    assert not capture.exists()
    assert not capture.with_name("probe.json").exists()


@pytest.mark.parametrize(
    "entry",
    [None, {"type": "api", "key": " "}, {"type": "oauth"}, {"type": "wellknown", "token": PRIVATE}],
)
def test_opencode_rejects_missing_or_unsupported_provider_auth(entry, fake_cli, tmp_path):
    auth = {**OPENCODE_AUTH, "provider": entry}
    _write_json(tmp_path / "home/data/opencode/auth.json", auth)
    capture = fake_cli("opencode")
    with pytest.raises(LocalAgentError, match="API key") as raised:
        correct("opencode", SYSTEM, TRANSCRIPT, timeout=5, model=OPENCODE_MODEL)
    _assert_redacted(raised.value)
    assert not capture.exists()
    assert not capture.with_name("probe.json").exists()


def test_opencode_reads_native_default_store(fake_cli, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", "relative-do-not-use")
    _write_json(tmp_path / "home/.local/share/opencode/auth.json", OPENCODE_AUTH)
    capture = fake_cli("opencode", _jsonl(_opencode_text(CORRECTED), OPENCODE_DONE).encode())
    assert correct("opencode", SYSTEM, TRANSCRIPT, timeout=5, model=OPENCODE_MODEL) == CORRECTED
    assert json.loads(capture.read_bytes())["auth"]["provider"]["key"] == OPENCODE_KEY


def test_opencode_rejects_unverified_version_without_sending_prompt(fake_cli):
    capture = fake_cli("opencode", version="2.0.0")
    with pytest.raises(LocalAgentError, match="requires CLI version"):
        correct("opencode", SYSTEM, TRANSCRIPT, timeout=5, model=OPENCODE_MODEL)
    assert not capture.exists()
    probe = json.loads(capture.with_name("probe.json").read_bytes())
    assert probe["stdin"] == ""
    assert probe["auth"] is None
    assert not Path(probe["cwd"]).exists()


def test_opencode_version_probe_uses_correction_timeout_budget(fake_cli, monkeypatch):
    capture = fake_cli("opencode")
    timestamps = iter([10.0, 10.2, 15.0])
    monkeypatch.setattr(_opencode, "monotonic", lambda: next(timestamps))
    with pytest.raises(LocalAgentError, match="timed out"):
        correct("opencode", SYSTEM, TRANSCRIPT, timeout=5, model=OPENCODE_MODEL)
    assert not capture.exists()
    assert capture.with_name("probe.json").exists()


@pytest.mark.parametrize("provider", ["opencode", "codex", "claude-code"])
def test_local_managed_policy_blocks_every_cli_invocation(
    provider, fake_cli, monkeypatch, tmp_path
):
    policy = tmp_path / "managed-policy"
    # A dangling policy symlink is still present and could become active at launch.
    policy.symlink_to(tmp_path / "missing")
    if provider == "opencode":
        monkeypatch.setattr(_opencode, "_managed_paths", lambda: (policy,))
    elif provider == "codex":
        monkeypatch.setattr(_codex, "_managed_paths", lambda: (policy,))
    else:
        (tmp_path / "home/claude-config").mkdir()
        (tmp_path / "home/claude-config/remote-settings.json").symlink_to(policy)
    capture = fake_cli(provider)
    model = OPENCODE_MODEL if provider == "opencode" else None
    with pytest.raises(LocalAgentError, match="managed configuration"):
        correct(provider, SYSTEM, TRANSCRIPT, timeout=5, model=model)
    assert not capture.exists()
    assert not capture.with_name("probe.json").exists()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_opencode_checks_documented_managed_paths(platform, monkeypatch):
    monkeypatch.setattr(_opencode.sys, "platform", platform)
    if platform == "linux":
        assert _opencode._managed_paths() == (Path("/etc/opencode"),)
    else:
        managed = Path("/Library/Managed Preferences")
        system, user_plist, machine_plist = _opencode._managed_paths()
        assert system == Path("/Library/Application Support/opencode")
        assert user_plist.parent.parent == managed
        assert user_plist.name == machine_plist.name == "ai.opencode.managed.plist"
        assert machine_plist.parent == managed


def test_codex_can_bootstrap_from_explicit_token_without_saved_auth(
    fake_cli, monkeypatch, tmp_path
):
    (tmp_path / "home/codex/auth.json").unlink()
    monkeypatch.setenv("CODEX_API_KEY", "fake-explicit-key")
    capture = fake_cli("codex", _jsonl(CODEX_RESULT, CODEX_DONE).encode())
    assert correct("codex", SYSTEM, TRANSCRIPT, timeout=5) == CORRECTED
    call = json.loads(capture.read_bytes())
    assert call["env"]["CODEX_API_KEY"] == "fake-explicit-key"
    assert call["auth"] is None
    assert call["auth_dir"] == []
    assert "--model" not in call["argv"]


@pytest.mark.parametrize("cache", [{}, {"hooks": {}}])
def test_claude_checks_for_nonempty_cached_policy(cache, fake_cli, tmp_path):
    _write_json(tmp_path / "home/claude-config/remote-settings.json", cache)
    capture = fake_cli("claude-code", json.dumps(CLAUDE_RESULT).encode())
    if cache:
        with pytest.raises(LocalAgentError, match="managed configuration"):
            correct("claude-code", SYSTEM, TRANSCRIPT, timeout=5)
        assert not capture.exists()
    else:
        assert correct("claude-code", SYSTEM, TRANSCRIPT, timeout=5) == CORRECTED
        assert "--model" not in json.loads(capture.read_bytes())["argv"]


def test_nonzero_exit_discards_output(fake_cli, capsys):
    fake_cli("claude-code", PRIVATE.encode("utf-8"), stderr=PRIVATE, status=1)
    with pytest.raises(LocalAgentError, match="exited unsuccessfully") as raised:
        correct("claude-code", SYSTEM, TRANSCRIPT, timeout=5)
    _assert_redacted(raised.value)
    assert capsys.readouterr() == ("", "")


def test_timeout_kills_process_group_and_cleans_cwd(fake_cli, monkeypatch, tmp_path):
    monkeypatch.setattr(_process.shutil, "which", lambda *args, **kwargs: "/bin/claude")

    class TimedOutProcess:
        pid = 123

        def __init__(self, argv, **kwargs):
            self.argv = argv
            self.cwd = kwargs["cwd"]
            assert self.cwd.is_dir()
            assert kwargs["start_new_session"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            assert killed == [(self.pid, signal.SIGKILL)]
            (tmp_path / "cwd").write_text(str(self.cwd), encoding="utf-8")

        def communicate(self, data, *, timeout):
            assert timeout == 0.5
            assert TRANSCRIPT.encode("utf-8") in data
            raise subprocess.TimeoutExpired(self.argv, timeout, output=PRIVATE, stderr=PRIVATE)

    killed = []
    monkeypatch.setattr(_process.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(_process.subprocess, "Popen", TimedOutProcess)
    with pytest.raises(LocalAgentError, match="timed out") as raised:
        correct("claude-code", SYSTEM, TRANSCRIPT, timeout=0.5)
    _assert_redacted(raised.value)
    assert not Path((tmp_path / "cwd").read_text(encoding="utf-8")).exists()


def test_gui_lookup_ignores_relative_path_and_uses_home_fallback(fake_cli, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", ":.:bin:../../bin:~/bin")
    fake_cli("claude-code", b"unexpected", directory=tmp_path / "bin")
    capture = fake_cli(
        "claude-code",
        b'{"is_error":false,"structured_output":{"corrected_text":"ok"}}',
        directory=tmp_path / "home" / ".local" / "bin",
    )
    assert correct("claude-code", SYSTEM, TRANSCRIPT, timeout=5) == "ok"
    path = json.loads(capture.read_bytes())["env"]["PATH"].split(os.pathsep)
    assert all(Path(directory).is_absolute() for directory in path)
    assert "/opt/homebrew/bin" in path


@pytest.mark.parametrize("executable", [None, "./claude"])
def test_missing_or_relative_executable(fake_cli, monkeypatch, executable):
    monkeypatch.setattr(_process.shutil, "which", lambda *args, **kwargs: executable)
    with pytest.raises(LocalAgentError, match="not found"):
        correct("claude-code", SYSTEM, TRANSCRIPT, timeout=5)


@pytest.mark.parametrize(
    ("provider", "timeout", "model"),
    [
        (PRIVATE, 5, None),
        ("claude", 5, None),
        ("codex", 0, None),
        ("claude-code", -1, None),
        ("claude-code", float("inf"), None),
        ("opencode", float("nan"), None),
        ("codex", 5, "--config"),
        ("opencode", 5, "x\n--auto"),
        ("claude-code", 5, "x\0secret"),
        ("claude-code", 5, ""),
    ],
)
def test_bad_arguments_fail_before_launch(provider, timeout, model, monkeypatch):
    def unexpected_lookup(*args, **kwargs):
        pytest.fail("CLI lookup after invalid arguments")

    monkeypatch.setattr(_process.shutil, "which", unexpected_lookup)
    with pytest.raises(LocalAgentError) as raised:
        correct(provider, SYSTEM, TRANSCRIPT, timeout=timeout, model=model)
    _assert_redacted(raised.value)


def _assert_redacted(error):
    assert error.__cause__ is None
    assert error.__context__ is None
    formatted = "".join(traceback.format_exception_only(error))
    for secret in (SYSTEM, TRANSCRIPT, PRIVATE):
        assert secret not in formatted
