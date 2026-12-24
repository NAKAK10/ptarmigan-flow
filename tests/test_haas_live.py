"""Exercise the live speech.cpp protocol with synthetic local executables."""

from __future__ import annotations

import json
import os
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ptarmigan_flow.stt.haas import HaasBackendSettings, HaasSTTBackend
from ptarmigan_flow.stt.haas_artifact import HAAS_MODEL_ARTIFACT
from ptarmigan_flow.stt.haas_live import HaasLiveError, HaasLiveSession
from ptarmigan_flow.stt.haas_runtime import SpeechCppCancelledError

_SCRIPT_HEADER = """\
import json
import os
import sys
import time
from pathlib import Path

def event(kind, **fields):
    print(json.dumps({"type": kind, **fields}, ensure_ascii=False), flush=True)

def delta(text, item="first"):
    event("conversation.item.input_audio_transcription.delta",
          item_id=item, content_index=0, delta=text)

def complete(text, item="first", stop="complete"):
    event("conversation.item.input_audio_transcription.completed",
          item_id=item, content_index=0, transcript=text, stop=stop)
"""


@pytest.fixture
def fake_speech(tmp_path):
    def create(body):
        executable = tmp_path / "speech with spaces"
        executable.write_text(
            f"#!{sys.executable}\n" + _SCRIPT_HEADER + textwrap.dedent(body),
            encoding="utf-8",
        )
        executable.chmod(0o755)
        return executable

    return create


@pytest.fixture
def live_session(fake_speech, tmp_path):
    sessions = []

    def start(script, **kwargs):
        session = HaasLiveSession(
            fake_speech(script), tmp_path / "model.gguf", "auto", "ja", 16000, **kwargs
        )
        sessions.append(session)
        session.start()
        return session

    yield start
    for session in sessions:
        session.cancel()


def _until(check, *, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.005)
    pytest.fail("Synthetic speech process did not respond")


def _assert_reaped(pid):
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def test_argv_env_no_shell_and_partial_utf8(tmp_path, fake_speech, monkeypatch):
    invocation = tmp_path / "invocation"
    marker = tmp_path / "shell-ran"
    model = tmp_path / f"model; touch '{marker}'; #.gguf"
    monkeypatch.setenv("LIVE_INVOCATION", str(invocation))
    executable = fake_speech(
        """
        assert sys.stdin.buffer.read(2) == b"aa"
        line = json.dumps({
            "type": "conversation.item.input_audio_transcription.delta",
            "item_id": "first", "content_index": 0, "delta": "日",
        }, ensure_ascii=False).encode()
        split = line.index("日".encode()) + 1
        os.write(1, line[:split])
        Path(os.environ["LIVE_INVOCATION"]).write_text(json.dumps([
            sys.argv[1:], os.environ["SPEECH_NO_UPDATE_CHECK"], os.environ["NO_COLOR"],
            os.getsid(0) == os.getpid(),
        ]))
        assert sys.stdin.buffer.read(2) == b"bb"
        os.write(1, line[split:] + bytes([10]))
        assert sys.stdin.buffer.read() == b"cc"
        complete("日本")
        """
    )
    session = HaasLiveSession(executable, model, "cpu", "auto", 12000, 42.5)
    try:
        session.start()
        pid = session._process.pid
        session.push_pcm(b"aa")
        _until(invocation.exists)
        assert session.poll() == []
        session.push_pcm(b"bb")
        assert _until(session.poll) == ["日"]
        assert session.finish(b"cc", 3) == "日本"
        _assert_reaped(pid)
    finally:
        session.close()
    assert json.loads(invocation.read_text()) == [
        [
            "asr",
            str(model),
            "-",
            "--format",
            "json",
            "--vad",
            "silero-vad",
            "--rate",
            "12000",
            "--device",
            "cpu",
            "--language",
            "auto",
            "--transcript-mode",
            "intended",
            "--chunk-size-ms",
            "160",
            "--right-context-ms",
            "400",
            "--max-speech-duration-s",
            "42.5",
        ],
        "1",
        "1",
        True,
    ]
    assert not marker.exists()


def test_live_rejects_invalid_transcript_mode(tmp_path):
    with pytest.raises(ValueError, match="transcript_mode must be one of: intended, verbatim"):
        HaasLiveSession(
            tmp_path / "speech", tmp_path / "model", "auto", "ja", 16000,
            transcript_mode="clean",
        )


def test_item_order_completed_replacement_and_unknown_events(live_session):
    session = live_session(
        """
        event("unknown", item_id="irrelevant")
        event("input_audio_buffer.speech_started", item_id="first", audio_start_ms=0)
        delta("second", "second")
        delta("old")
        event("input_audio_buffer.speech_stopped", item_id="first", audio_end_ms=100)
        event("input_audio_buffer.committed", item_id="first", previous_item_id=None)
        complete("first")
        complete("last", "second")
        sys.stdin.buffer.read()
        """
    )
    updates = []

    def collect():
        updates.extend(session.poll())
        return len(updates) == 4

    _until(collect)
    assert updates == ["second", "old second", "first second", "first last"]
    assert session.finish(b"", 3) == "first last"


def test_japanese_items_join_without_space_in_partial_and_final_transcripts(live_session):
    session = live_session(
        """
        delta("こんに")
        complete("こんにちは。")
        delta("今日は", "second")
        delta("いい天気", "second")
        complete("今日はいい天気ですね。", "second")
        sys.stdin.buffer.read()
        """
    )
    updates = []

    def collect():
        updates.extend(session.poll())
        return len(updates) == 5

    _until(collect)
    assert updates == [
        "こんに",
        "こんにちは。",
        "こんにちは。今日は",
        "こんにちは。今日はいい天気",
        "こんにちは。今日はいい天気ですね。",
    ]
    assert session.finish(b"", 3) == "こんにちは。今日はいい天気ですね。"


@pytest.mark.parametrize(
    "left, right, expected",
    [
        ("A1", "2B", "A1 2B"),
        ("日本", "book", "日本book"),
        ("book", "かな", "bookかな"),
        ("café", "noir", "cafénoir"),
        ("hello!", "world", "hello!world"),
        ("hello", ", world", "hello, world"),
        ("hello ", "world", "hello world"),
        ("hello", "\tworld", "hello\tworld"),
    ],
)
def test_item_join_requires_ascii_alphanumeric_boundaries(live_session, left, right, expected):
    session = live_session(
        f"""
        sys.stdin.buffer.read()
        complete({left!r})
        complete({right!r}, "second")
        """
    )
    assert session.finish(b"", 3) == expected


def test_tick_is_nonblocking_and_finish_flushes_pending_pcm(live_session):
    session = live_session(
        """
        time.sleep(0.6)
        audio = sys.stdin.buffer.read()
        assert audio == b"a" * 400000 + b"tail"
        complete("ok")
        """
    )
    start = time.monotonic()
    session.push_pcm(b"a" * 400000)
    assert session.poll() == []
    assert time.monotonic() - start < 0.25
    assert session.finish(b"tail", 3) == "ok"


def test_no_speech_is_an_empty_success(live_session):
    session = live_session("sys.stdin.buffer.read()")
    assert session.finish(b"\x00\x00", 3) == ""


@pytest.mark.parametrize(
    "script, message",
    [
        ("pass", "stdout closed before finish"),
        ("os.close(1); time.sleep(30)", "stdout closed before finish"),
        ("print('private transcript')", "Invalid speech.cpp live JSON event"),
        ("os.write(1, bytes([255, 10]))", "Invalid speech.cpp live JSON event"),
        ("os.write(1, b'x' * (1024 * 1024 + 1))", "response size limit"),
        ("event('error', message='private transcript')", "live transcription failed"),
        (
            "event('conversation.item.input_audio_transcription.failed', item_id='first')",
            "live transcription failed",
        ),
        ("complete('private transcript', stop='limit')", "transcription was incomplete"),
        (
            "event('conversation.item.input_audio_transcription.delta', item_id='first', "
            "content_index=True, delta='private transcript')",
            "Invalid speech.cpp live JSON event",
        ),
    ],
)
def test_tick_failures_kill_and_reap(live_session, script, message):
    session = live_session(script)
    pid = session._process.pid
    with pytest.raises(HaasLiveError, match=message) as exc_info:
        _until(session.poll)
    assert "private transcript" not in str(exc_info.value)
    _assert_reaped(pid)


@pytest.mark.parametrize(
    "script, message",
    [
        ("delta('partial')", "incomplete"),
        ("event('input_audio_buffer.committed', item_id='next')", "incomplete"),
        ("os.write(1, b'{')", "Invalid speech.cpp live JSON event"),
        ("sys.exit(7)", "exited with status 7"),
    ],
)
def test_finish_failures_kill_and_reap(live_session, script, message):
    session = live_session("sys.stdin.buffer.read()\n" + script)
    pid = session._process.pid
    with pytest.raises(HaasLiveError, match=message):
        session.finish(b"", 3)
    _assert_reaped(pid)


def test_timeout_includes_bounded_stderr_tail_and_reaps(live_session, tmp_path, monkeypatch):
    marker = tmp_path / "ready"
    monkeypatch.setenv("LIVE_MARKER", str(marker))
    session = live_session(
        """
        sys.stderr.write("x" * 300000 + "diagnostic")
        sys.stderr.flush()
        Path(os.environ["LIVE_MARKER"]).touch()
        time.sleep(30)
        """
    )
    pid = session._process.pid

    def ready():
        session.poll()
        return marker.exists()

    _until(ready)
    with pytest.raises(HaasLiveError, match="timed out.*diagnostic") as exc_info:
        session.finish(bytes(300000), 0.1)
    assert len(str(exc_info.value)) < 2100
    _assert_reaped(pid)


def test_cancel_interrupts_blocked_finish(live_session, tmp_path, monkeypatch):
    marker = tmp_path / "eof"
    monkeypatch.setenv("LIVE_MARKER", str(marker))
    session = live_session(
        """
        sys.stdin.buffer.read()
        Path(os.environ["LIVE_MARKER"]).touch()
        time.sleep(30)
        """
    )
    pid = session._process.pid
    errors = []
    finished = threading.Event()

    def finish():
        try:
            session.finish(b"", 20)
        except HaasLiveError as exc:
            errors.append(exc)
        finally:
            finished.set()

    thread = threading.Thread(target=finish, daemon=True)
    thread.start()
    _until(marker.exists)
    session.cancel()
    assert finished.wait(1)
    assert len(errors) == 1 and "cancelled" in str(errors[0])
    session.close()
    _assert_reaped(pid)


@pytest.fixture
def backend_fixture(fake_speech, tmp_path, monkeypatch):
    backends = []
    monkeypatch.delenv("PFLOW_HAAS_WORKER_IDLE_SECONDS", raising=False)
    monkeypatch.setattr(type(HAAS_MODEL_ARTIFACT), "verify_file", lambda *_: None)
    pcm_path = tmp_path / "audio.pcm"
    launches = tmp_path / "launches"
    monkeypatch.setenv("LIVE_PCM", str(pcm_path))
    monkeypatch.setenv("LIVE_LAUNCHES", str(launches))

    def create(live_script, **settings):
        script = """
            args = sys.argv[1:]
            if args == ["--version"]:
                print("speech.cpp 0.20.0, C API 4.0")
                sys.exit()
            if "-" not in args:
                print(json.dumps({"file": args[-1], "text": "  最 終  ", "stop": "complete"}))
                sys.exit()
            with Path(os.environ["LIVE_LAUNCHES"]).open("a") as launches:
                launches.write(str(os.getpid()) + chr(10))
            """
        executable = fake_speech(textwrap.dedent(script) + textwrap.dedent(live_script))
        monkeypatch.setenv("PTARMIGAN_FLOW_SPEECH_CPP_PATH", str(executable))
        processed = []
        processor = SimpleNamespace(apply=lambda text: processed.append(text) or f"post:{text}")
        backend = HaasSTTBackend(
            HaasBackendSettings(trailing_silence_seconds=0.25, **settings),
            model_path=tmp_path / "fake.gguf",
            post_processor=processor,
        )
        backends.append(backend)
        return backend, processed, pcm_path, launches

    yield create
    for backend in backends:
        backend.close()


def test_backend_incremental_snapshots_and_final_tail(backend_fixture):
    backend, processed, pcm_path, launches = backend_fixture(
        """
        assert args[args.index("--transcript-mode") + 1] == "verbatim"
        first = sys.stdin.buffer.read(2)
        delta("  日")
        second = sys.stdin.buffer.read(2)
        delta(" ")
        delta("本 ")
        Path(os.environ["LIVE_PCM"]).write_bytes(first + second + sys.stdin.buffer.read())
        complete("  日 本 語  ")
        """,
        transcript_mode="VERBATIM",
    )
    assert backend.supports_realtime_input()
    audio = np.array([[2.0, 0.5], [-2.0, -0.5], [0.25, 0.75]])
    assert _until(lambda: list(backend.transcribe_stream(audio[:1], 16000))) == ["日"]
    assert _until(lambda: list(backend.transcribe_stream(audio[:2], 16000))) == ["日本"]
    assert processed == []
    assert backend.transcribe(audio, 16000) == "post:日本語"
    assert processed == ["日本語"]
    pcm = np.array([32767, -32767, 16383], dtype="<i2").tobytes()
    assert pcm_path.read_bytes() == pcm + bytes(8000)
    _assert_reaped(int(launches.read_text()))


def test_backend_failed_live_start_warns_once_and_falls_back(backend_fixture, caplog):
    backend, processed, _, launches = backend_fixture("sys.exit(7)")
    audio = np.ones(32)
    warning = "Haas live transcription unavailable"

    def failed():
        assert list(backend.transcribe_stream(audio, 16000)) == []
        return warning in caplog.text

    _until(failed)
    assert list(backend.transcribe_stream(audio, 16000)) == []
    assert caplog.text.count(warning) == 1
    _assert_reaped(int(launches.read_text()))
    assert backend.transcribe(audio, 16000) == "post:最終"
    assert processed == ["最終"]


def test_backend_finish_failure_falls_back(backend_fixture):
    backend, processed, _, launches = backend_fixture(
        """
        sys.stdin.buffer.read()
        complete("discard", stop="limit")
        """
    )
    audio = np.ones(32)
    assert list(backend.transcribe_stream(audio, 16000)) == []
    assert backend.transcribe(audio, 16000) == "post:最終"
    assert processed == ["最終"]
    _assert_reaped(int(launches.read_text()))


@pytest.mark.parametrize("second_length, second_rate", [(1, 16000), (3, 12000)])
def test_backend_snapshot_shrink_or_rate_change_resets_live(
    backend_fixture, second_length, second_rate
):
    backend, _, pcm_path, launches = backend_fixture(
        """
        audio = sys.stdin.buffer.read()
        Path(os.environ["LIVE_PCM"]).write_bytes(audio)
        complete("fresh")
        """
    )
    assert list(backend.transcribe_stream(np.ones(3), 16000)) == []
    _until(lambda: launches.exists() and launches.read_text())
    assert list(backend.transcribe_stream(np.ones(second_length), second_rate)) == []
    assert backend.transcribe(np.ones(second_length), second_rate) == "post:fresh"
    assert pcm_path.read_bytes() == b"\xff\x7f" * second_length + bytes(second_rate // 2)
    first, second = map(int, launches.read_text().splitlines())
    _assert_reaped(first)
    _assert_reaped(second)


@pytest.mark.parametrize("sample_rate", [4000, 0, float("nan"), True])
def test_backend_skips_unusable_live_rate(backend_fixture, sample_rate):
    backend, _, _, launches = backend_fixture("raise AssertionError('unexpected live process')")
    assert list(backend.transcribe_stream(np.ones(3), sample_rate)) == []
    assert not backend.warm_state().ready
    assert not launches.exists()


@pytest.mark.parametrize("stop_method", ["close", "cancel_pending_transcription"])
def test_backend_cancellation_unblocks_live_finalization(backend_fixture, stop_method):
    backend, processed, pcm_path, launches = backend_fixture(
        """
        sys.stdin.buffer.read()
        Path(os.environ["LIVE_PCM"]).touch()
        time.sleep(30)
        """
    )
    audio = np.ones(3)
    assert list(backend.transcribe_stream(audio, 16000)) == []
    errors = []

    def finish():
        try:
            backend.transcribe(audio, 16000)
        except SpeechCppCancelledError as exc:
            errors.append(exc)

    thread = threading.Thread(target=finish, daemon=True)
    thread.start()
    _until(pcm_path.exists)
    getattr(backend, stop_method)()
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert len(errors) == 1
    assert processed == []
    _assert_reaped(int(launches.read_text()))
    if stop_method == "cancel_pending_transcription":
        assert backend.transcribe(audio, 16000) == "post:最終"
