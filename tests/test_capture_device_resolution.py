"""Regression tests for audio capture device resolution.

Root cause covered here: device indices are only stable within a single
PortAudio/PyAudio enumeration session.  The UI enumerated devices with one
``PyAudio()`` instance (then terminated it) and opened the stream by raw index
in a fresh ``PyAudio()`` instance.  If the enumeration order differed (or the
requested index was not an input device), ``start_audio_capture`` silently
fell back to the *first* loopback device — so the UI showed the correct
device while capture listened to a different (silent) endpoint.  During batch
analysis the 5-second capture-level check then aborted with
"Capture device is silent".

These tests use a fake PyAudio backend (no real audio hardware needed).
"""

import pathlib
import sys
import threading

import pytest

_repo_root = pathlib.Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from playlist_arranger.audio import capture as _cap
from playlist_arranger.ui import state as _state
from playlist_arranger.ui.pages import playlist_source as _ps


# ── Fake PyAudio backend ──────────────────────────────────────────────────────

class _FakeStream:
    def __init__(self, opened_kwargs):
        self.opened_kwargs = opened_kwargs
        self._active = False
        self.closed = False

    def start_stream(self):
        self._active = True

    def stop_stream(self):
        self._active = False

    def close(self):
        self.closed = True

    def is_active(self):
        return self._active and not self.closed


class _FakePyAudio:
    """Mimics pyaudiowpatch.PyAudio with a configurable device table."""

    devices = []
    instances = []

    def __init__(self):
        self.opened = []
        self.terminated = False
        type(self).instances.append(self)

    def get_device_count(self):
        return len(type(self).devices)

    def get_device_info_by_index(self, index):
        if index < 0 or index >= len(type(self).devices):
            raise OSError("Invalid device index")
        return dict(type(self).devices[index])

    def open(self, **kwargs):
        if kwargs.get("input_device_index") is None:
            raise AssertionError("test must always pass input_device_index")
        stream = _FakeStream(kwargs)
        self.opened.append(kwargs)
        type(self).opened_kwargs = kwargs
        return stream

    def terminate(self):
        self.terminated = True


class _FakePaMod:
    PyAudio = _FakePyAudio
    paInt16 = 8
    paContinue = 0


@pytest.fixture(autouse=True)
def _fake_audio_backend(monkeypatch):
    """Isolate capture module globals + fake PyAudio for every test."""
    _FakePyAudio.devices = [
        {"index": 0, "name": "Wrong Output [Loopback]", "maxInputChannels": 2,
         "maxOutputChannels": 0, "defaultSampleRate": 48000, "isLoopbackDevice": True},
        {"index": 1, "name": "Microphone (USB)", "maxInputChannels": 1,
         "maxOutputChannels": 0, "defaultSampleRate": 44100, "isLoopbackDevice": False},
        {"index": 2, "name": "Headset [Loopback]", "maxInputChannels": 2,
         "maxOutputChannels": 0, "defaultSampleRate": 48000, "isLoopbackDevice": True},
    ]
    _FakePyAudio.instances = []
    _FakePyAudio.opened_kwargs = None

    monkeypatch.setattr(_cap, "_pa_mod", _FakePaMod)
    monkeypatch.setattr(_cap, "audio_deque", _cap.collections.deque(maxlen=1000))
    monkeypatch.setattr(_cap, "audio_lock", threading.Lock())
    monkeypatch.setattr(_cap, "actual_channels", 2)
    monkeypatch.setattr(_cap, "actual_sr", 44100)
    monkeypatch.setattr(_cap, "current_device_index", None)
    monkeypatch.setattr(_cap, "current_device_name", None)
    monkeypatch.setattr(_state, "audio_capture_device_index", None, raising=False)
    monkeypatch.setattr(_state, "audio_capture_device_name", None, raising=False)
    monkeypatch.setattr(_state, "stream", None, raising=False)
    monkeypatch.setattr(_state, "pa", None, raising=False)
    yield


# ── start_audio_capture: name is authoritative ───────────────────────────────

def test_start_audio_capture_prefers_device_name_over_stale_index():
    """A stale index pointing at the wrong device must not beat the name."""
    pa, stream, name = _cap.start_audio_capture(0, device_name="Headset [Loopback]")

    assert stream is not None
    assert _FakePyAudio.opened_kwargs["input_device_index"] == 2
    assert _cap.current_device_index == 2
    assert _cap.current_device_name == "Headset [Loopback]"
    assert "Headset" in name


def test_start_audio_capture_unknown_name_refuses_to_open_another_device():
    """If the named device is gone, never silently open a different loopback."""
    pa, stream, name = _cap.start_audio_capture(0, device_name="Gone [Loopback]")

    assert stream is None
    assert _FakePyAudio.opened_kwargs is None
    assert _cap.current_device_index is None
    assert _cap.current_device_name is None


def test_start_audio_capture_invalid_index_does_not_open_first_loopback():
    """An out-of-range/invalid index must fail instead of picking the first loopback."""
    pa, stream, name = _cap.start_audio_capture(99)

    assert stream is None
    assert _FakePyAudio.opened_kwargs is None


def test_start_audio_capture_index_only_still_works():
    """Legacy index-only callers keep working when the index is valid."""
    pa, stream, name = _cap.start_audio_capture(2)

    assert stream is not None
    assert _FakePyAudio.opened_kwargs["input_device_index"] == 2
    assert _cap.current_device_index == 2
    assert _cap.current_device_name == "Headset [Loopback]"


def test_start_audio_capture_non_input_index_is_rejected():
    """An index that resolves to a non-input device does not fall back silently."""
    _FakePyAudio.devices.append(
        {"index": 3, "name": "Speakers", "maxInputChannels": 0,
         "maxOutputChannels": 2, "defaultSampleRate": 48000, "isLoopbackDevice": False}
    )
    pa, stream, name = _cap.start_audio_capture(3)

    assert stream is None
    assert _FakePyAudio.opened_kwargs is None


# ── Batch preflight: stream must match the selected device and be alive ──────

def test_ensure_batch_capture_stream_reopens_on_selected_device(monkeypatch):
    """If the open stream is on a different device than selected, reopen by name."""
    opened_stream = _FakeStream({"input_device_index": 0})
    opened_stream.start_stream()
    calls = []

    def fake_start(index=None, device_name=None):
        calls.append((index, device_name))
        s = _FakeStream({"input_device_index": 2})
        s.start_stream()
        _cap.current_device_index = 2
        _cap.current_device_name = "Headset [Loopback]"
        return "pa-new", s, "Headset [Loopback]"

    stopped = []
    monkeypatch.setattr(_cap, "current_device_index", 0)
    monkeypatch.setattr(_cap, "current_device_name", "Wrong Output [Loopback]")
    monkeypatch.setattr(_cap, "start_audio_capture", fake_start)
    monkeypatch.setattr(_cap, "stop_capture", lambda pa, st: stopped.append(st))
    _state.stream = opened_stream
    _state.pa = "pa-old"
    _state.audio_capture_device_index = 2
    _state.audio_capture_device_name = "Headset [Loopback]"

    assert _ps._ensure_batch_capture_stream() is True
    assert stopped == [opened_stream]
    assert calls == [(2, "Headset [Loopback]")]
    assert _state.audio_capture_device_index == 2
    assert _state.audio_capture_device_name == "Headset [Loopback]"
    assert _state.stream is not opened_stream


def test_ensure_batch_capture_stream_keeps_matching_active_stream(monkeypatch):
    """An active stream already on the selected device is left untouched."""
    stream = _FakeStream({"input_device_index": 2})
    stream.start_stream()
    monkeypatch.setattr(_cap, "current_device_index", 2)
    monkeypatch.setattr(_cap, "current_device_name", "Headset [Loopback]")
    called = []
    monkeypatch.setattr(_cap, "start_audio_capture",
                        lambda *a, **k: called.append((a, k)) or (None, None, "x"))
    _state.stream = stream
    _state.audio_capture_device_index = 2
    _state.audio_capture_device_name = "Headset [Loopback]"

    assert _ps._ensure_batch_capture_stream() is True
    assert called == []
    assert _state.stream is stream


def test_ensure_batch_capture_stream_reopens_inactive_stream(monkeypatch):
    """A stopped/inactive capture stream is reopened before the batch starts."""
    stream = _FakeStream({"input_device_index": 2})  # never started → inactive
    calls = []

    def fake_start(index=None, device_name=None):
        calls.append((index, device_name))
        s = _FakeStream({"input_device_index": 2})
        s.start_stream()
        _cap.current_device_index = 2
        _cap.current_device_name = "Headset [Loopback]"
        return "pa-new", s, "Headset [Loopback]"

    monkeypatch.setattr(_cap, "current_device_index", 2)
    monkeypatch.setattr(_cap, "current_device_name", "Headset [Loopback]")
    monkeypatch.setattr(_cap, "start_audio_capture", fake_start)
    monkeypatch.setattr(_cap, "stop_capture", lambda pa, st: None)
    _state.stream = stream
    _state.pa = "pa-old"
    _state.audio_capture_device_index = 2
    _state.audio_capture_device_name = "Headset [Loopback]"

    assert _ps._ensure_batch_capture_stream() is True
    assert calls == [(2, "Headset [Loopback]")]
    assert _state.stream is not stream


def test_ensure_batch_capture_stream_false_without_selection(monkeypatch):
    """No selected device and no stream → False (batch preflight refuses)."""
    assert _ps._ensure_batch_capture_stream() is False
