"""Opt-in text correction through locally installed agent CLIs."""

import math
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _claude, _codex, _opencode
from ._process import LocalAgentError

__all__ = ["LocalAgentError", "correct"]

_PROVIDERS = {
    "claude-code": _claude.correct,
    "codex": _codex.correct,
    "opencode": _opencode.correct,
}
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+\[\]-]*")


def correct(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
    model: str | None = None,
) -> str:
    """Run the selected CLI using its existing sign-in and return corrected text."""
    if not isinstance(provider, str) or provider not in _PROVIDERS:
        raise LocalAgentError("Unsupported local agent provider.")
    if model is not None and (not isinstance(model, str) or not _MODEL_NAME.fullmatch(model)):
        raise LocalAgentError("Invalid local agent model name.")
    if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
        raise LocalAgentError("Local agent prompts must be text.")
    if not isinstance(timeout, (int, float)) or not 0 < timeout < math.inf:
        raise LocalAgentError("Local agent timeout must be positive and finite.")

    prompt = f"{system_prompt}\n\n{user_prompt}"
    try:
        with TemporaryDirectory(prefix="pflow-agent-") as directory:
            return _PROVIDERS[provider](prompt, timeout, Path(directory), model)
    except subprocess.TimeoutExpired:
        message = "Local agent timed out."
    except UnicodeError:
        message = "Local agent could not exchange UTF-8 text."
    except LocalAgentError:
        raise
    except (OSError, ValueError, OverflowError, RuntimeError):
        message = "Local agent could not run."
    raise LocalAgentError(message)
