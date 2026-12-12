"""Text output injection into focused macOS app."""

from __future__ import annotations

import logging
import shlex
import subprocess
import time

import pyperclip

LOGGER = logging.getLogger(__name__)


APPLE_MODIFIERS = {
    "cmd": "command down",
    "command": "command down",
    "ctrl": "control down",
    "control": "control down",
    "alt": "option down",
    "option": "option down",
    "shift": "shift down",
}

# macOS virtual key codes (key positions, same on US and JIS keyboards).
_MAC_KEY_CODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29, "o": 31,
    "u": 32, "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
}  # fmt: skip


class OutputInjector:
    """Inject transcription text into currently focused app."""

    def __init__(self, mode: str, paste_shortcut: str) -> None:
        self.mode = mode
        self.paste_shortcut = paste_shortcut

    @staticmethod
    def _parse_shortcut(shortcut: str) -> tuple[str, list[str]]:
        parts = [token.strip().lower() for token in shortcut.split("+") if token.strip()]
        if not parts:
            raise ValueError("Shortcut cannot be empty")

        key = parts[-1]
        modifiers: list[str] = []
        for token in parts[:-1]:
            if token not in APPLE_MODIFIERS:
                raise ValueError(f"Unsupported shortcut modifier: {token}")
            modifiers.append(APPLE_MODIFIERS[token])

        if len(key) != 1:
            raise ValueError("Paste shortcut key must be a single character")
        return key, modifiers

    @staticmethod
    def _send_shortcut_via_quartz(key: str, modifiers: list[str]) -> bool:
        key_code = _MAC_KEY_CODES.get(key)
        if key_code is None:
            return False
        try:
            from Quartz import (
                CGEventCreateKeyboardEvent,
                CGEventPost,
                CGEventSetFlags,
                kCGEventFlagMaskAlternate,
                kCGEventFlagMaskCommand,
                kCGEventFlagMaskControl,
                kCGEventFlagMaskShift,
                kCGHIDEventTap,
            )
        except Exception:
            return False

        flag_by_modifier = {
            "command down": kCGEventFlagMaskCommand,
            "control down": kCGEventFlagMaskControl,
            "option down": kCGEventFlagMaskAlternate,
            "shift down": kCGEventFlagMaskShift,
        }
        flags = 0
        for modifier in modifiers:
            flags |= flag_by_modifier[modifier]
        try:
            key_down = CGEventCreateKeyboardEvent(None, key_code, True)
            key_up = CGEventCreateKeyboardEvent(None, key_code, False)
            CGEventSetFlags(key_down, flags)
            CGEventSetFlags(key_up, flags)
            CGEventPost(kCGHIDEventTap, key_down)
            CGEventPost(kCGHIDEventTap, key_up)
            return True
        except Exception:
            LOGGER.debug("Quartz paste shortcut failed; fallback to AppleScript", exc_info=True)
            return False

    def _send_shortcut(self) -> None:
        key, modifiers = self._parse_shortcut(self.paste_shortcut)
        # Posting the key event directly takes milliseconds; launching osascript
        # takes 0.2-1s per paste (several seconds on the first one).
        if self._send_shortcut_via_quartz(key, modifiers):
            return
        modifiers_script = ", ".join(modifiers)

        if modifiers_script:
            script = (
                f'tell application "System Events" '
                f'to keystroke "{key}" using {{{modifiers_script}}}'
            )
        else:
            script = f'tell application "System Events" to keystroke "{key}"'

        LOGGER.debug("Executing AppleScript: %s", shlex.quote(script))
        subprocess.run(["osascript", "-e", script], check=True)

    @staticmethod
    def _escape_applescript_text(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', '\\"')

    @staticmethod
    def _send_text_via_quartz(text: str) -> bool:
        try:
            from Quartz import (
                CGEventCreateKeyboardEvent,
                CGEventKeyboardSetUnicodeString,
                CGEventPost,
                kCGHIDEventTap,
            )
        except Exception:
            return False

        try:
            chunk_size = 32
            for offset in range(0, len(text), chunk_size):
                chunk = text[offset : offset + chunk_size]
                if not chunk:
                    continue
                key_down = CGEventCreateKeyboardEvent(None, 0, True)
                key_up = CGEventCreateKeyboardEvent(None, 0, False)
                CGEventKeyboardSetUnicodeString(key_down, len(chunk), chunk)
                CGEventKeyboardSetUnicodeString(key_up, len(chunk), chunk)
                CGEventPost(kCGHIDEventTap, key_down)
                CGEventPost(kCGHIDEventTap, key_up)
                time.sleep(0.001)
            return True
        except Exception:
            LOGGER.debug("Quartz direct typing failed; fallback to AppleScript", exc_info=True)
            return False

    def _send_text_direct(self, text: str) -> None:
        if self._send_text_via_quartz(text):
            return

        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = normalized.split("\n")
        scripts: list[str] = []
        for index, line in enumerate(lines):
            if line:
                escaped = self._escape_applescript_text(line)
                scripts.append(f'tell application "System Events" to keystroke "{escaped}"')
            if index < len(lines) - 1:
                scripts.append('tell application "System Events" to key code 36')

        if not scripts:
            return
        command = ["osascript"]
        for script in scripts:
            LOGGER.debug("Executing AppleScript: %s", shlex.quote(script))
            command.extend(["-e", script])
        subprocess.run(command, check=True)

    def inject(self, text: str) -> bool:
        """Inject text into active app via configured output mode."""
        if not text.strip():
            LOGGER.debug("Skipping empty transcription output")
            return False

        # Typed line breaks press Return, which sends the message in chat apps.
        # Paste multi-line text so the breaks stay inside the input field.
        if self.mode == "clipboard_paste" or (
            self.mode == "direct_typing" and ("\n" in text or "\r" in text)
        ):
            pyperclip.copy(text)
            self._send_shortcut()
            LOGGER.info("Transcription pasted into active app")
            return True
        if self.mode == "direct_typing":
            self._send_text_direct(text)
            LOGGER.info("Transcription typed into active app")
            return True
        raise ValueError(f"Unsupported output mode: {self.mode}")
