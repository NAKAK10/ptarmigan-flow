import json
import os
import pwd
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

CORRECTION_SCHEMA = {
    "type": "object",
    "properties": {"corrected_text": {"type": "string"}},
    "required": ["corrected_text"],
    "additionalProperties": False,
}


class LocalAgentError(RuntimeError):
    """A local correction failure with a payload-free diagnostic."""


def _search_path(path: str) -> str:
    home = Path.home()
    directories = (
        *path.split(os.pathsep),
        str(home / ".local" / "bin"),
        str(home / ".opencode" / "bin"),
        str(home / "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
    )
    return os.pathsep.join(dict.fromkeys(entry for entry in directories if os.path.isabs(entry)))


def allowed_environment(*names: str) -> dict[str, str]:
    return {
        name: os.environ[name]
        for name in ("PATH", "LANG", "LC_ALL", "LC_CTYPE", *names)
        if name in os.environ
    }


def isolated_environment(cwd: Path) -> dict[str, str]:
    env = allowed_environment()
    for name, directory in {
        "HOME": "home",
        "XDG_CONFIG_HOME": "config",
        "XDG_DATA_HOME": "data",
        "XDG_CACHE_HOME": "cache",
        "XDG_STATE_HOME": "state",
        "TMPDIR": "tmp",
    }.items():
        path = cwd / directory
        path.mkdir(mode=0o700)
        env[name] = str(path)
    return env


def managed_plists(domain: str) -> tuple[Path, ...]:
    if sys.platform != "darwin":
        return ()
    try:
        username = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        username = "user"
    directory = Path("/Library/Managed Preferences")
    return directory / username / f"{domain}.plist", directory / f"{domain}.plist"


def require_no_local_policy(cli: str, paths: tuple[Path, ...]) -> None:
    for path in paths:
        try:
            path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            pass  # Availability cannot be established, so fail closed.
        raise LocalAgentError(f"{cli} local managed configuration is present or inaccessible.")


def write_private_json(path: Path, value: dict) -> None:
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8"
    ) as target:
        os.fchmod(target.fileno(), 0o600)
        json.dump(value, target)


def find_executable(binary: str, path: str) -> str:
    executable = shutil.which(binary, path=_search_path(path))
    if not executable or not os.path.isabs(executable):
        raise LocalAgentError(f"{binary} executable was not found.")
    return executable


def run(
    binary: str,
    args: list[str],
    prompt: str,
    timeout: float,
    cwd: Path,
    *,
    env: dict[str, str],
    executable: str | None = None,
) -> str:
    if timeout <= 0:
        raise LocalAgentError("Local agent timed out.")
    env = env.copy()
    if executable is None:
        executable = find_executable(binary, env.get("PATH", ""))
    env["PATH"] = _search_path(env.get("PATH", ""))

    with subprocess.Popen(
        [executable, *args],
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as process:
        try:
            stdout, _ = process.communicate(prompt.encode("utf-8"), timeout=timeout)
        except (subprocess.TimeoutExpired, OSError, ValueError, OverflowError):
            # An installed CLI can be a launcher that starts the real executable.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise
    if process.returncode != 0:
        raise LocalAgentError(f"{binary} exited unsuccessfully.")
    return stdout.decode("utf-8")


def json_object(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        pass
    else:
        if isinstance(value, dict):
            return value
    raise LocalAgentError("Local agent returned invalid JSON.")


def json_events(stdout: str) -> Iterator[dict]:
    for line in stdout.split("\n"):
        if line.strip():
            yield json_object(line)


def corrected_text(value: object) -> str:
    if isinstance(value, str) and value.strip():
        return value
    raise LocalAgentError("Local agent returned no corrected text.")


def structured_correction(value: object) -> str:
    if not isinstance(value, dict) or value.keys() != {"corrected_text"}:
        raise LocalAgentError("Local agent returned an invalid structured correction.")
    return corrected_text(value["corrected_text"])
