from __future__ import annotations

import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

import ptarmigan_flow.recording_start_sound as sound_module
from ptarmigan_flow.recording_start_sound import RecordingStartSound

_AFPLAY_COMMAND = ["/usr/bin/afplay", "-v", "0.65", "/System/Library/Sounds/Tink.aiff"]


class _FakePlayer:
    """Like AVAudioPlayer without a run loop: silent after the end until stop()."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.position = 0.0
        self.playing = False
        self.ended = False
        self.play_result = True

    def setVolume_(self, volume: float) -> None:
        self.calls.append(f"volume {volume}")

    def setCurrentTime_(self, position: float) -> None:
        self.calls.append(f"seek {position}")
        self.position = position

    def prepareToPlay(self) -> bool:
        self.calls.append("prepare")
        return True

    def play(self) -> bool:
        self.calls.append(f"play from {self.position}")
        self.playing = self.play_result and not self.ended
        return self.play_result

    def stop(self) -> None:
        self.calls.append("stop")
        self.playing = False
        self.ended = False

    def isPlaying(self) -> bool:
        return self.playing

    def duration(self) -> float:
        return 0.5

    def advance(self, position: float) -> None:
        self.position = position

    def finish(self) -> None:
        self.position = 0.5
        self.playing = False
        self.ended = True


@pytest.fixture(autouse=True)
def afplay(monkeypatch) -> list[list[str]]:
    commands: list[list[str]] = []

    def fake_run(command, **kwargs):
        assert kwargs["timeout"] == 2.0
        commands.append(command)

    monkeypatch.setattr(sound_module.subprocess, "run", fake_run)
    return commands


@pytest.fixture
def player(monkeypatch) -> _FakePlayer:
    fake = _FakePlayer()
    allocated = SimpleNamespace(initWithContentsOfURL_error_=lambda _url, _error: (fake, None))
    monkeypatch.setitem(
        sys.modules,
        "AVFoundation",
        SimpleNamespace(AVAudioPlayer=SimpleNamespace(alloc=lambda: allocated)),
    )
    monkeypatch.setitem(
        sys.modules,
        "Foundation",
        SimpleNamespace(NSURL=SimpleNamespace(fileURLWithPath_=lambda path: path)),
    )
    monkeypatch.setattr(sound_module.time, "sleep", lambda _seconds: fake.finish())
    return fake


def test_load_prepares_the_player_once(player) -> None:
    sound = RecordingStartSound(0.65)

    sound.load()
    sound.load()

    assert player.calls == ["volume 0.65", "stop", "seek 0.0", "prepare"]


def test_play_starts_the_prepared_player_and_prepares_the_next_one(player, afplay) -> None:
    sound = RecordingStartSound(0.65)
    sound.load()
    player.calls.clear()

    sound.play()
    sound.play()

    assert player.calls == ["play from 0.0", "stop", "seek 0.0", "prepare"] * 2
    assert afplay == []


@pytest.mark.parametrize("ended", [False, True])
def test_play_restarts_from_the_beginning_before_it_is_prepared_again(
    player, afplay, ended
) -> None:
    sound = RecordingStartSound(0.65)
    sound.load()
    assert sound._play_now() == 1
    player.finish() if ended else player.advance(0.2)
    player.calls.clear()

    assert sound._play_now() == 2

    assert player.calls == ["stop", "seek 0.0", "play from 0.0"]
    assert player.isPlaying()
    assert afplay == []


def test_preparing_does_not_cut_off_a_newer_sound(monkeypatch, player) -> None:
    sound = RecordingStartSound(0.65)
    sound.load()

    def press_again(_seconds: float) -> None:
        player.calls.clear()
        assert sound._play_now() == 2

    monkeypatch.setattr(sound_module.time, "sleep", press_again)

    sound.play()

    assert player.calls == ["stop", "seek 0.0", "play from 0.0"]
    assert player.isPlaying()


def test_falls_back_to_afplay_when_loading_fails(monkeypatch, afplay) -> None:
    monkeypatch.setitem(sys.modules, "AVFoundation", None)
    sound = RecordingStartSound(0.65)

    sound.load()
    sound.play()

    assert afplay == [_AFPLAY_COMMAND]


@pytest.mark.parametrize("failure", ["refused", "silent", "raises"])
def test_falls_back_to_afplay_when_the_player_does_not_start(
    monkeypatch, player, afplay, failure
) -> None:
    sound = RecordingStartSound(0.65)
    sound.load()
    if failure == "refused":
        player.play_result = False
    elif failure == "silent":
        player.ended = True
    else:

        def raise_error() -> bool:
            raise RuntimeError("boom")

        monkeypatch.setattr(player, "play", raise_error)

    sound.play()

    assert afplay == [_AFPLAY_COMMAND]


def test_falls_back_to_afplay_when_the_player_is_stuck(monkeypatch, player, afplay) -> None:
    monkeypatch.setattr(sound_module, "_PLAYER_LOCK_TIMEOUT_SECONDS", 0.0)
    sound = RecordingStartSound(0.65)
    sound.load()

    with sound._lock:
        sound.play()

    assert afplay == [_AFPLAY_COMMAND]


def test_afplay_and_thread_failures_are_swallowed(monkeypatch) -> None:
    def fail_run(command, **_kwargs):
        raise subprocess.TimeoutExpired(command, 2.0)

    def fail_start(_thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(sound_module.subprocess, "run", fail_run)
    sound = RecordingStartSound(0.65)
    sound.play()

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    sound.load_in_background()
    sound.play_in_background()


def test_background_playback_does_not_block_the_caller(monkeypatch) -> None:
    sound = RecordingStartSound(0.65)
    release = threading.Event()
    played_on: list[threading.Thread] = []
    done = threading.Event()

    def blocking_play() -> None:
        release.wait(5.0)
        played_on.append(threading.current_thread())
        done.set()

    monkeypatch.setattr(sound, "play", blocking_play)

    sound.play_in_background()
    assert played_on == []
    release.set()

    assert done.wait(5.0)
    assert played_on[0] is not threading.current_thread()
    assert played_on[0].daemon
