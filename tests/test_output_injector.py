import subprocess

import pyperclip
import pytest

from ptarmigan_flow.output_injector import OutputInjector

_REAL_QUARTZ_SHORTCUT = OutputInjector._send_shortcut_via_quartz


@pytest.fixture(autouse=True)
def _no_real_quartz_shortcut(monkeypatch):
    # Never post a real Cmd+V from tests; individual tests override this.
    monkeypatch.setattr(
        OutputInjector, "_send_shortcut_via_quartz", staticmethod(lambda _key, _mods: False)
    )


def test_parse_shortcut() -> None:
    key, modifiers = OutputInjector._parse_shortcut("cmd+shift+v")

    assert key == "v"
    assert modifiers == ["command down", "shift down"]


def test_inject_direct_typing_does_not_touch_clipboard(monkeypatch) -> None:
    calls: dict[str, object] = {"copy": None, "command": None}

    def _fake_copy(text: str) -> None:
        calls["copy"] = text

    def _fake_run(command, check: bool):
        calls["command"] = list(command)
        assert check is True
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pyperclip, "copy", _fake_copy)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(OutputInjector, "_send_text_via_quartz", staticmethod(lambda _text: True))

    injector = OutputInjector(mode="direct_typing", paste_shortcut="cmd+v")
    assert injector.inject("hello") is True
    assert calls["copy"] is None
    assert calls["command"] is None


def test_inject_direct_typing_falls_back_to_applescript(monkeypatch) -> None:
    calls: dict[str, object] = {"copy": None, "command": None}

    def _fake_copy(text: str) -> None:
        calls["copy"] = text

    def _fake_run(command, check: bool):
        calls["command"] = list(command)
        assert check is True
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pyperclip, "copy", _fake_copy)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(OutputInjector, "_send_text_via_quartz", staticmethod(lambda _text: False))

    injector = OutputInjector(mode="direct_typing", paste_shortcut="cmd+v")
    assert injector.inject("hello") is True
    assert calls["copy"] is None
    assert calls["command"] == [
        "osascript",
        "-e",
        'tell application "System Events" to keystroke "hello"',
    ]


def test_inject_clipboard_paste_uses_clipboard(monkeypatch) -> None:
    calls: dict[str, object] = {"copy": None, "command": None}

    def _fake_copy(text: str) -> None:
        calls["copy"] = text

    def _fake_run(command, check: bool):
        calls["command"] = list(command)
        assert check is True
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pyperclip, "copy", _fake_copy)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    injector = OutputInjector(mode="clipboard_paste", paste_shortcut="cmd+v")
    assert injector.inject("hello") is True
    assert calls["copy"] == "hello"
    assert calls["command"] == [
        "osascript",
        "-e",
        'tell application "System Events" to keystroke "v" using {command down}',
    ]


def test_inject_unsupported_mode_raises() -> None:
    injector = OutputInjector(mode="unknown", paste_shortcut="cmd+v")
    with pytest.raises(ValueError, match="Unsupported output mode"):
        injector.inject("hello")


def test_inject_clipboard_paste_does_not_stage_terminal_handoff_files(tmp_path, monkeypatch) -> None:
    calls: dict[str, object] = {"copy": None, "command": None}

    def _fake_copy(text: str) -> None:
        calls["copy"] = text

    def _fake_run(command, check: bool):
        calls["command"] = list(command)
        assert check is True
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setenv("PTARMIGAN_FLOW_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(pyperclip, "copy", _fake_copy)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    injector = OutputInjector(mode="clipboard_paste", paste_shortcut="cmd+v")
    assert injector.inject("hello") is True

    assert calls["copy"] == "hello"
    assert calls["command"] == [
        "osascript",
        "-e",
        'tell application "System Events" to keystroke "v" using {command down}',
    ]
    assert not (tmp_path / "last-transcript.txt").exists()
    assert not (tmp_path / "last-transcript.pending.json").exists()


def test_inject_direct_typing_does_not_stage_terminal_handoff_files(tmp_path, monkeypatch) -> None:
    calls: dict[str, object] = {"copy": None, "command": None}

    def _fake_copy(text: str) -> None:
        calls["copy"] = text

    def _fake_run(command, check: bool):
        calls["command"] = list(command)
        assert check is True
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setenv("PTARMIGAN_FLOW_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(pyperclip, "copy", _fake_copy)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(OutputInjector, "_send_text_via_quartz", staticmethod(lambda _text: True))

    injector = OutputInjector(mode="direct_typing", paste_shortcut="cmd+v")
    assert injector.inject("hello") is True

    assert calls["copy"] is None
    assert calls["command"] is None
    assert not (tmp_path / "last-transcript.txt").exists()
    assert not (tmp_path / "last-transcript.pending.json").exists()


@pytest.mark.parametrize("text", ["一行目\n\n二行目", "line one\r\nline two"])
def test_inject_direct_typing_pastes_multiline_text_instead_of_pressing_return(
    monkeypatch, text: str
) -> None:
    calls: dict[str, object] = {"copy": None, "command": None}

    def _fake_copy(value: str) -> None:
        calls["copy"] = value

    def _fake_run(command, check: bool):
        calls["command"] = list(command)
        assert check is True
        return subprocess.CompletedProcess(command, 0)

    def _unexpected_typing(_text: str) -> bool:
        pytest.fail("multi-line text must not be typed key by key")

    monkeypatch.setattr(pyperclip, "copy", _fake_copy)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(OutputInjector, "_send_text_via_quartz", staticmethod(_unexpected_typing))

    injector = OutputInjector(mode="direct_typing", paste_shortcut="cmd+v")
    assert injector.inject(text) is True
    assert calls["copy"] == text
    assert calls["command"] == [
        "osascript",
        "-e",
        'tell application "System Events" to keystroke "v" using {command down}',
    ]
    assert "key code 36" not in str(calls["command"])


def test_clipboard_paste_prefers_quartz_shortcut_over_osascript(monkeypatch) -> None:
    sent: list[tuple[str, list[str]]] = []

    def _fake_quartz(key: str, modifiers: list[str]) -> bool:
        sent.append((key, modifiers))
        return True

    def _fail_run(*_args, **_kwargs):
        pytest.fail("osascript must not run when the Quartz shortcut succeeds")

    monkeypatch.setattr(pyperclip, "copy", lambda _text: None)
    monkeypatch.setattr(subprocess, "run", _fail_run)
    monkeypatch.setattr(OutputInjector, "_send_shortcut_via_quartz", staticmethod(_fake_quartz))

    injector = OutputInjector(mode="clipboard_paste", paste_shortcut="cmd+v")
    assert injector.inject("一行目\n二行目") is True
    assert sent == [("v", ["command down"])]


def test_quartz_shortcut_falls_back_for_keys_without_a_key_code() -> None:
    # Unmapped keys return before touching Quartz, so AppleScript handles them.
    assert _REAL_QUARTZ_SHORTCUT("é", ["command down"]) is False
