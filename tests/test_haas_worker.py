from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import select
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ptarmigan_flow._timing import UtteranceTiming, active_utterance
from ptarmigan_flow.stt import haas, haas_runtime
from ptarmigan_flow.stt.haas import HaasBackendSettings, HaasSTTBackend
from ptarmigan_flow.stt.haas_runtime import SpeechCppCancelledError
from ptarmigan_flow.stt.haas_worker import WORKER_IDLE_ENV, WorkerError, WorkerStream

_FIXTURE_SPEECH = """
import json
import os
import signal
import sys
from pathlib import Path

def emit(message):
    print(json.dumps(message), flush=True)

def record(message):
    with open(os.environ["PFLOW_TEST_WIRE"], "a") as log:
        print(json.dumps(message), file=log)

args = sys.argv[1:]
if args == ["--version"]:
    print("speech.cpp 0.20.0, C API 4.8")
    sys.exit(0)
if args[0] == "asr":
    assert args[args.index("--transcript-mode") + 1] in {"intended", "verbatim"}
    emit({"file": args[-1], "text": " 日 本 語 hello ", "stop": "complete"})
    sys.exit(0)

assert args[0] == "worker"
device, language = args[3], args[5]
scenario = Path(os.environ["PFLOW_TEST_SCENARIO"])
mode = scenario.read_text()
ready = {
    "type": "ready",
    "protocol": 3 if mode == "old_protocol" else 4,
    "version": "0.20.1" if mode == "wrong_version" else "0.20.0",
    "defaults": {"language": "en" if mode == "wrong_language" else language},
    "model": {
        "name": "Haas-ja-v1.5",
        "task": "recognition",
        "sample_rate": 16000,
        "weight_type": "F16" if mode == "wrong_model" else "Q8_0",
        "device": "CPU" if mode == "wrong_device" or device == "cpu" else "Metal",
    },
}
if mode == "silent":
    print('{"type":"ready"', end="", flush=True)
    signal.pause()
emit(ready)
if mode == "no_read":
    signal.pause()
for line in sys.stdin:
    message = json.loads(line)
    record(message)
    if message["type"] != "transcribe":
        continue
    assert message["transcript_mode"] in {"intended", "verbatim"}
    mode = scenario.read_text()
    response = {
        "type": "end",
        "id": "wrong-id" if mode == "wrong_id" else message["id"],
        "text": "" if mode == "empty" else " 日 本 語 hello ",
        "stop": "limit" if mode == "partial" else "complete",
    }
    if mode == "stall":
        print('{"type":"end"', end="", flush=True)
        signal.pause()
    if mode == "oversize":
        print("x" * (1024 * 1024), flush=True)
    if mode == "duplicate":
        print(json.dumps(response) + "\\n" + json.dumps(response), flush=True)
        continue
    if mode == "invalid":
        print("private malformed response", flush=True)
        continue
    if mode == "invalid_text":
        response["text"] = chr(0xd800)
    if mode == "eof":
        sys.exit(0)
    if mode == "progress":
        emit({"type": "progress", "id": message["id"], "done": 1})
    emit(response)
"""


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    script = tmp_path / "speech fixture.py"
    script.write_text(_FIXTURE_SPEECH)
    scenario = tmp_path / "scenario"
    scenario.write_text("ok")
    wire = tmp_path / "wire.jsonl"
    model = tmp_path / "private model.gguf"
    model.write_bytes(b"synthetic model")
    artifact = replace(
        haas.HAAS_MODEL_ARTIFACT,
        size_bytes=model.stat().st_size,
        sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(haas, "HAAS_MODEL_ARTIFACT", artifact)
    monkeypatch.setattr(haas_runtime, "find_speech_executable", lambda: script)
    monkeypatch.setenv(WORKER_IDLE_ENV, "30")
    monkeypatch.setenv("PFLOW_TEST_SCENARIO", str(scenario))
    monkeypatch.setenv("PFLOW_TEST_WIRE", str(wire))
    argv_calls = []
    children = []
    backends = []
    popen = subprocess.Popen

    def start(argv, **kwargs):
        assert argv[0] == str(script)
        assert kwargs["env"]["SPEECH_NO_UPDATE_CHECK"] == "1"
        argv_calls.append(argv[1:])
        child = popen([sys.executable, *argv], **kwargs)
        if argv[1] == "worker":
            children.append(child)
        return child

    def backend(*, post_processor=None, **settings):
        instance = HaasSTTBackend(
            HaasBackendSettings(**settings), model_path=model, post_processor=post_processor
        )
        backends.append(instance)
        return instance

    def messages():
        return [json.loads(line) for line in wire.read_text().splitlines()] if wire.exists() else []

    monkeypatch.setattr(haas_runtime.subprocess, "Popen", start)
    try:
        yield SimpleNamespace(
            backend=backend,
            calls=argv_calls,
            children=children,
            model=model,
            messages=messages,
            scenario=scenario,
        )
    finally:
        for instance in backends:
            instance.close()
        assert all(child.returncode is not None for child in children)


@pytest.fixture
def manual_timer(monkeypatch):
    timers = []
    clock = SimpleNamespace(offset=0.0)

    class Timer:
        def __init__(self, delay, callback):
            self.delay = delay
            self.callback = callback
            self.cancelled = False
            self.daemon = False

        def start(self):
            timers.append(self)

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(
        haas_runtime, "threading", SimpleNamespace(Lock=threading.Lock, Timer=Timer)
    )
    monkeypatch.setattr(
        haas_runtime, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + clock.offset)
    )
    return timers, clock


@pytest.mark.parametrize("setting", [None, "0", "121", "-1", "30.0", "30;command", "9" * 1000])
def test_default_or_invalid_setting_preserves_legacy(fixture, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv(WORKER_IDLE_ENV)
    else:
        monkeypatch.setenv(WORKER_IDLE_ENV, setting)
    backend = fixture.backend()
    for _ in range(2):
        assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    assert [argv[0] for argv in fixture.calls] == ["--version", "asr", "asr", "asr"]
    assert not fixture.children


@pytest.mark.parametrize("mode", ["intended", "verbatim"])
def test_worker_is_lazy_and_uses_configured_recognition_options(fixture, mode):
    seen = []
    processor = SimpleNamespace(apply=lambda text: seen.append(text) or f"post:{text}")
    backend = fixture.backend(
        device="mps", language="auto", transcript_mode=mode, post_processor=processor
    )
    assert backend.transcribe(np.zeros(0), 16000) == ""
    assert fixture.calls == []
    backend.preflight_model()
    assert [argv[0] for argv in fixture.calls] == ["--version", "asr"]

    fixture.scenario.write_text("progress")
    audio = np.tile(np.array([[2.0, 0.5], [-2.0, -0.5], [0.25, 0.75]]), (6000, 1))
    assert backend.transcribe(audio, 16000) == "post:日本語 hello"
    assert seen == ["日本語 hello"]
    assert fixture.calls[-1] == [
        "worker",
        str(fixture.model),
        "--device",
        "auto",
        "--language",
        "auto",
        "--no-warmup",
    ]
    chunks = fixture.messages()[:-1]
    assert len(chunks) >= 2
    assert [chunk["seq"] for chunk in chunks] == list(range(len(chunks)))
    assert {chunk["type"] for chunk in chunks} == {"chunk"}
    request_id = chunks[0]["id"]
    assert all(chunk["id"] == request_id for chunk in chunks)
    assert fixture.messages()[-1] == {
        "type": "transcribe",
        "id": request_id,
        "sample_rate": 16000,
        "transcript_mode": mode,
    }
    payload = b"".join(base64.b64decode(chunk["pcm"], validate=True) for chunk in chunks)
    expected = np.tile(np.array([32767, -32767, 16383], dtype="<i2"), 6000)
    assert payload == expected.tobytes() + bytes(16000 * 2)

    fixture.scenario.write_text("empty")
    assert backend.transcribe(audio, 16000) == ""
    assert seen == ["日本語 hello"]


def test_worker_reuse_eviction_race_and_lifecycle_logs(
    fixture,
    manual_timer,
    monkeypatch,
    caplog,
):
    timers, clock = manual_timer
    monkeypatch.setenv(WORKER_IDLE_ENV, "120")
    backend = fixture.backend()
    caplog.set_level(logging.DEBUG, logger=haas_runtime.__name__)
    timing = UtteranceTiming(released_at=time.monotonic())
    token = active_utterance.set(timing)
    try:
        assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    finally:
        active_utterance.reset(token)
    first_timer = timers[0]
    assert 119 < first_timer.delay <= 120 and first_timer.daemon

    entered = threading.Event()
    release = threading.Event()
    transcribe = WorkerStream.transcribe

    def hold_in_flight(self, *args, **kwargs):
        entered.set()
        assert release.wait(3)
        return transcribe(self, *args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor() as pool:
        patch.setattr(WorkerStream, "transcribe", hold_in_flight)
        warm = pool.submit(backend.transcribe, np.zeros(16), 16000)
        try:
            assert entered.wait(3)
            assert first_timer.cancelled
            first_timer.callback()  # An expired callback raced acquisition for the warm request.
            assert fixture.children[0].returncode is None
            assert len(timers) == 1
        finally:
            release.set()
        assert warm.result(timeout=3) == "日本語 hello"
    assert len(fixture.children) == 1
    ids = [request["id"] for request in fixture.messages() if request["type"] == "transcribe"]
    assert len(set(ids)) == 2

    clock.offset += 121
    timers[1].callback()
    assert fixture.children[0].returncode is not None
    assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    assert len(fixture.children) == 2
    backend.close()
    assert fixture.children[1].returncode is not None
    timers[2].callback()

    messages = [record.getMessage() for record in caplog.records]
    assert f"haas_worker_timing task_id={timing.task_id} worker=cold outcome=ok" in messages[0]
    assert "request_ms=" in messages[0] and "startup_ms=-" not in messages[0]
    assert "worker=warm outcome=ok startup_ms=- request_ms=" in messages[1]
    assert [message for message in messages if message.startswith("haas_worker_lifecycle")] == [
        "haas_worker_lifecycle event=reaped reason=idle_timeout",
        "haas_worker_lifecycle event=reaped reason=shutdown",
    ]
    assert str(fixture.model) not in caplog.text and "日本語" not in caplog.text
    assert "pcm" not in caplog.text


def test_worker_checks_deadline_even_when_timer_callback_has_not_run(fixture, manual_timer):
    timers, clock = manual_timer
    backend = fixture.backend()
    backend.transcribe(np.zeros(16), 16000)
    clock.offset += 31
    backend.transcribe(np.zeros(16), 16000)
    assert len(fixture.children) == 2
    assert fixture.children[0].returncode is not None
    timers[0].callback()
    assert fixture.children[1].returncode is None


@pytest.mark.parametrize(
    "mode", ["old_protocol", "wrong_version", "wrong_model", "wrong_language", "wrong_device"]
)
def test_incompatible_handshake_falls_back_once_before_sending_audio(fixture, mode):
    fixture.scenario.write_text(mode)
    backend = fixture.backend(device="gpu")
    for _ in range(2):
        assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    assert fixture.messages() == []
    assert [argv[0] for argv in fixture.calls] == ["--version", "asr", "worker", "asr", "asr"]
    assert fixture.children[0].returncode is not None
    assert all(argv[argv.index("--device") + 1] == "gpu" for argv in fixture.calls[1:])


def test_startup_timeout_reaps_and_uses_only_remaining_budget_for_fallback(fixture, monkeypatch):
    fixture.scenario.write_text("silent")
    backend = fixture.backend()
    backend.preflight_model()
    run = backend._runtime.run
    budgets = []

    def record(*args, timeout_seconds, **kwargs):
        budgets.append(timeout_seconds)
        return run(*args, timeout_seconds=timeout_seconds, **kwargs)

    monkeypatch.setattr(haas_runtime, "_WORKER_STARTUP_TIMEOUT_SECONDS", 0.15)
    monkeypatch.setattr(backend._runtime, "run", record)
    assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    assert len(fixture.children) == 1
    assert fixture.children[0].returncode is not None
    assert fixture.messages() == []
    assert len(budgets) == 2 and all(0 < budget < 20 for budget in budgets)


@pytest.mark.parametrize(
    "mode",
    ["invalid", "invalid_text", "wrong_id", "partial", "oversize", "duplicate", "eof"],
)
def test_protocol_or_stream_failure_reaps_before_any_next_request(fixture, caplog, mode):
    fixture.scenario.write_text(mode)
    backend = fixture.backend()
    caplog.set_level(logging.DEBUG, logger=haas_runtime.__name__)
    reason = {"eof": "stream_closed", "partial": "incomplete"}.get(mode, "protocol_failure")
    with pytest.raises(WorkerError) as error:
        backend.transcribe(np.zeros(16), 16000)
    assert error.value.reason == reason
    assert fixture.children[0].returncode is not None
    assert "private malformed response" not in str(error.value) + caplog.text
    assert [argv[0] for argv in fixture.calls] == ["--version", "asr", "worker"]
    assert f"event=reaped reason={reason}" in caplog.text

    fixture.scenario.write_text("ok")
    assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    if reason == "protocol_failure":
        assert len(fixture.children) == 1 and fixture.calls[-1][0] == "asr"
    else:
        assert len(fixture.children) == 2


def test_idle_stream_eof_is_replaced_before_next_audio(fixture):
    backend = fixture.backend()
    backend.transcribe(np.zeros(16), 16000)
    child = fixture.children[0]
    os.kill(child.pid, signal.SIGKILL)
    connection = backend._runtime._worker_socket
    assert select.select([connection], [], [], 3)[0]
    assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    assert len(fixture.children) == 2 and child.returncode is not None


def test_failed_reap_keeps_ownership_and_hides_subprocess_details(fixture, monkeypatch, caplog):
    backend = fixture.backend()
    backend.transcribe(np.zeros(16), 16000)
    child = fixture.children[0]
    caplog.set_level(logging.DEBUG, logger=haas_runtime.__name__)

    def reap_fails(_process):
        raise RuntimeError(f"could not reap argument {fixture.model}")

    with monkeypatch.context() as patch:
        patch.setattr(backend._runtime, "_kill_and_reap", reap_fails)
        with pytest.raises(RuntimeError, match="Could not terminate and reap") as error:
            backend.cancel_pending_transcription()
        assert error.value.__suppress_context__ and str(fixture.model) not in str(error.value)
        assert backend._runtime._process is child
        with pytest.raises(RuntimeError, match="Could not terminate and reap"):
            backend.transcribe(np.zeros(16), 16000)
        assert len(fixture.children) == 1
    assert "event=reap_failed reason=cancelled" in caplog.text
    backend.close()
    assert child.returncode is not None


def test_legacy_rate_reaps_resident_worker_before_launch(fixture):
    backend = fixture.backend()
    backend.transcribe(np.zeros(16), 16000)
    backend.transcribe(np.zeros(16), 44100)
    assert fixture.children[0].returncode is not None
    assert fixture.calls[-1][0] == "asr"
    assert len(fixture.messages()) == 2


def test_request_timeout_includes_reading_incomplete_response(fixture, monkeypatch, caplog):
    backend = fixture.backend()
    backend.transcribe(np.zeros(16), 16000)
    fixture.scenario.write_text("stall")
    caplog.set_level(logging.DEBUG, logger=haas_runtime.__name__)
    transcribe = WorkerStream.transcribe

    def short_budget(self, pcm, *, deadline, **options):
        return transcribe(self, pcm, deadline=time.monotonic() + 0.15, **options)

    monkeypatch.setattr(WorkerStream, "transcribe", short_budget)
    with pytest.raises(WorkerError, match="timed out"):
        backend.transcribe(np.zeros(16), 16000)
    assert fixture.children[0].returncode is not None
    assert "event=reaped reason=timeout" in caplog.text
    assert "worker=warm outcome=timeout" in caplog.text
    assert [argv[0] for argv in fixture.calls] == ["--version", "asr", "worker"]


def test_request_timeout_includes_blocked_upload(fixture, monkeypatch):
    fixture.scenario.write_text("no_read")
    backend = fixture.backend()
    transcribe = WorkerStream.transcribe

    def short_budget(self, pcm, *, deadline, **options):
        return transcribe(self, pcm, deadline=time.monotonic() + 0.15, **options)

    monkeypatch.setattr(WorkerStream, "transcribe", short_budget)
    with pytest.raises(WorkerError, match="timed out"):
        backend.transcribe(np.zeros(16000 * 30), 16000)
    assert fixture.children[0].returncode is not None
    assert [argv[0] for argv in fixture.calls] == ["--version", "asr", "worker"]
    assert fixture.messages() == []


def test_cancel_during_handshake_prevents_fallback_and_can_retry(fixture, monkeypatch):
    fixture.scenario.write_text("silent")
    backend = fixture.backend()
    entered = threading.Event()
    handshake = WorkerStream.handshake

    def notify(self, **kwargs):
        entered.set()
        return handshake(self, **kwargs)

    monkeypatch.setattr(WorkerStream, "handshake", notify)
    with ThreadPoolExecutor() as pool:
        result = pool.submit(backend.transcribe, np.zeros(16), 16000)
        assert entered.wait(3)
        backend.cancel_pending_transcription()
        with pytest.raises(SpeechCppCancelledError):
            result.result(timeout=3)
    assert fixture.children[0].returncode is not None
    assert [argv[0] for argv in fixture.calls] == ["--version", "asr", "worker"]
    assert fixture.messages() == []

    fixture.scenario.write_text("ok")
    assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
    assert len(fixture.children) == 2


@pytest.mark.parametrize("close", [False, True])
def test_cancel_or_close_wakes_active_request_and_reaps(fixture, monkeypatch, close):
    fixture.scenario.write_text("stall")
    backend = fixture.backend()
    entered = threading.Event()
    send = WorkerStream._send

    def notify(self, message, deadline):
        send(self, message, deadline)
        if message["type"] == "transcribe":
            entered.set()

    monkeypatch.setattr(WorkerStream, "_send", notify)
    with ThreadPoolExecutor() as pool:
        result = pool.submit(backend.transcribe, np.zeros(16), 16000)
        assert entered.wait(3)
        if close:
            backend.close()
        else:
            backend.cancel_pending_transcription()
        with pytest.raises(SpeechCppCancelledError):
            result.result(timeout=3)
    assert fixture.children[0].returncode is not None
    if close:
        with pytest.raises(SpeechCppCancelledError):
            backend.transcribe(np.zeros(16), 16000)
    else:
        fixture.scenario.write_text("ok")
        assert backend.transcribe(np.zeros(16), 16000) == "日本語 hello"
