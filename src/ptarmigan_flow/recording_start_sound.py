"""Low-latency playback of the recording start sound on macOS."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from typing import Any

LOGGER = logging.getLogger(__name__)
_SOUND_PATH = "/System/Library/Sounds/Tink.aiff"
_PLAYER_LOCK_TIMEOUT_SECONDS = 1.0
# Output latency keeps the player busy a little longer than the sound itself.
_REARM_MARGIN_SECONDS = 1.0


def _load_player(volume: float) -> Any:
    # Imported here so that other platforms never touch AVFoundation.
    from AVFoundation import AVAudioPlayer
    from Foundation import NSURL

    player, error = AVAudioPlayer.alloc().initWithContentsOfURL_error_(
        NSURL.fileURLWithPath_(_SOUND_PATH), None
    )
    if player is None:
        raise RuntimeError(f"Could not load {_SOUND_PATH}: {error}")
    player.setVolume_(volume)
    return player


def _play_with_afplay(volume: float) -> None:
    try:
        subprocess.run(
            ["/usr/bin/afplay", "-v", str(volume), _SOUND_PATH],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        LOGGER.debug("Could not play the recording start sound", exc_info=True)


class RecordingStartSound:
    """Keep the start sound loaded so it plays without launching a process.

    ``load`` and ``play`` block; the ``*_in_background`` variants do not, and
    none of them raise.
    """

    def __init__(self, volume: float) -> None:
        self._volume = volume
        self._lock = threading.Lock()
        self._player: Any = None
        self._armed = False
        self._play_id = 0

    def load_in_background(self) -> None:
        self._start_thread(self.load, "recording-start-sound-load")

    def play_in_background(self) -> None:
        self._start_thread(self.play, "recording-start-sound")

    @staticmethod
    def _start_thread(target: Any, name: str) -> None:
        try:
            threading.Thread(target=target, name=name, daemon=True).start()
        except RuntimeError:
            LOGGER.debug("Could not start the %s thread", name, exc_info=True)

    def load(self) -> None:
        with self._lock:
            if self._player is not None:
                return
            try:
                self._player = _load_player(self._volume)
                self._arm_locked()
            except Exception:
                LOGGER.debug("Could not preload the recording start sound", exc_info=True)

    def play(self) -> None:
        """Play from the beginning, then get ready for the next press."""
        play_id = self._play_now()
        if play_id is None:
            _play_with_afplay(self._volume)
            return
        self._rearm_after_playback(play_id)

    def _play_now(self) -> int | None:
        # A stuck CoreAudio call must not make every later press wait forever.
        if not self._lock.acquire(timeout=_PLAYER_LOCK_TIMEOUT_SECONDS):
            return None
        try:
            player = self._player
            if player is None:
                return None
            self._play_id += 1
            if not self._armed:
                self._rewind_locked()
            self._armed = False
            if not player.play() or not player.isPlaying():
                LOGGER.debug("AVAudioPlayer did not start the recording start sound")
                return None
            return self._play_id
        except Exception:
            LOGGER.debug("AVAudioPlayer failed to play the start sound", exc_info=True)
            return None
        finally:
            self._lock.release()

    def _rearm_after_playback(self, play_id: int) -> None:
        try:
            time.sleep(self._player.duration() + _REARM_MARGIN_SECONDS)
            with self._lock:
                # A newer press owns the player now; do not cut its sound off.
                if play_id == self._play_id and not self._player.isPlaying():
                    self._arm_locked()
        except Exception:
            LOGGER.debug("Could not prepare the next recording start sound", exc_info=True)

    def _rewind_locked(self) -> None:
        # Without a run loop on the loading thread, a player that reached the end
        # never finishes cleaning up: play() then returns True but stays silent.
        # stop() clears that state, so it must come before rewinding.
        self._player.stop()
        self._player.setCurrentTime_(0.0)

    def _arm_locked(self) -> None:
        self._rewind_locked()
        self._armed = bool(self._player.prepareToPlay())
