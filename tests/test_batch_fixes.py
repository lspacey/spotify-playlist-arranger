"""Regression tests for the batch-analysis fixes (items 1-5).

Covers:
  1. Per-batch attempted-set (no A->B->A->B replay loop, failed tracks keep a
     visible "failed: <reason>" status).
  2. False "track ended" detection (pause vs. natural end, 2-poll confirmation,
     pause timeout, stale snapshots).
  3. Spotify autoplay at the end of a track must not stop the batch.
  4. Capture-device / silent-buffer handling (preflight, name-before-index
     resolution, RMS check, detect-capture-device helper, discard reasons).
  5. Logging (change-only batch poll line, single target-device log line).

No real network, database, or audio hardware is touched.
"""

import collections
import inspect
import logging
import pathlib
import sys
import threading
import time

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

_repo_root = pathlib.Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from playlist_arranger.analysis import batch_analyzer as _ba
from playlist_arranger.analysis import live_buffer as _lb
from playlist_arranger.sources import spotify_source as _ss
from playlist_arranger.ui import analysis_queue as _aq
from playlist_arranger.ui import state as _state
from playlist_arranger.ui.pages import playlist_source as _ps

_LOG_NAME = "playlist_arranger.ui.pages.playlist_source"


# ── Fixtures / helpers ────────────────────────────────────────────────────────

def _fake_save_track_worker(track_info, playlist_name, playlist_uri, y_full,
                            y_start_snap=None, status_cb=None, sr_override=None):
    """Never touch the real database/embeddings from the analyze worker."""
    pass


def _track(tid, dur=300000):
    return {"id": tid, "name": f"Track {tid}", "artist": "Artist", "album": "Album",
            "duration_ms": dur}


def _reset_batch_state():
    with _ba._batch_lock:
        _ba._batch_processing = False
        _ba._batch_current_track_id = None
        _ba._batch_current_track_duration_ms = 0
        _ba._batch_track_start_time = 0.0
        _ba._batch_expected_track_id = None
        _ba._batch_play_issued_at = 0.0
        _ba._batch_confirmed_at = 0.0
        _ba._batch_watchdog_fired_by_track_id = None
        _ba._batch_attempted_ids.clear()
        _ba._batch_failed_ids.clear()
        _ba._batch_low_signal_streak = 0
    _state.analysis_queue[:] = []
    _state.analysis_current_track_id = None
    _state.analysis_failed_reasons.clear()
    _state.sp = None
    _state.spotify_device_id = None
    _state.audio_capture_device_index = None
    _state.stream = None
    _ss._CONFIRMED_ACTIVE_DEVICE.update({"sp": None, "device_id": None, "ts": 0.0})
    with _ps._ui_pending_lock:
        _ps._ui_pending_queue.clear()


@pytest.fixture(autouse=True)
def _isolated_batch_env():
    """Reset all batch/queue state around every test in this module."""
    _reset_batch_state()
    saved_persist = _state.save_analysis_queue
    _state.save_analysis_queue = lambda: None
    _ps._live_ctx._save_track_worker_fn = _fake_save_track_worker
    try:
        yield
    finally:
        _state.save_analysis_queue = saved_persist
        _reset_batch_state()


def _pending_items():
    with _ps._ui_pending_lock:
        return list(_ps._ui_pending_queue)


def _start_batch_run(tracks):
    """Put *tracks* in the queue and mark a batch as running (no playback)."""
    _state.analysis_queue[:] = list(tracks)
    _state.sp = object()
    _state.spotify_device_id = "dev1"
    with _ba._batch_lock:
        _ba._batch_processing = True


class _PlayRecorder:
    """Patch ``play_track_on_device`` and record the URIs it was asked to play."""

    def __init__(self):
        self.calls = []

    def __call__(self, sp, uri, device_id=None, confirm=True):
        self.calls.append((uri, device_id))
        return "play", {}

    @property
    def uris(self):
        return [uri for uri, _ in self.calls]


def _confirm_current_track():
    """Simulate the poll thread confirming the current batch track is playing."""
    with _ba._batch_lock:
        _ba._batch_expected_track_id = None
        _ba._batch_play_issued_at = 0.0
        _ba._batch_confirmed_at = time.time()


def _complete(track_id):
    """Simulate a finished analysis (worker removes the track from the queue)."""
    _ps._on_analysis_complete({"id": track_id, "name": f"Track {track_id}"})


class _MockCapture:
    actual_sr = 22050
    actual_channels = 1
    audio_deque = None
    audio_lock = threading.Lock()


def _new_live_ctx():
    """A LiveAnalyzeContext wired to a mock capture module and a no-op worker."""
    return _lb.LiveAnalyzeContext(
        mode_lock=threading.Lock(),
        is_analyze_mode=lambda: True,
        capture_module=_MockCapture,
        save_track_worker_fn=_fake_save_track_worker,
    )


def _buffer(track_id="t", amplitude=0.1, duration_ms=300000, seconds=1.0):
    buf = _lb.AnalyzeBuffer(
        track_id=track_id,
        track_info={"id": track_id, "name": f"Track {track_id}", "duration_ms": duration_ms},
        sample_rate=22050,
    )
    n = int(22050 * seconds)
    buf.chunks = [np.full(n, amplitude, dtype=np.float32)]
    buf.samples_count = n
    return buf


# ══ Item 1: attempted-set — no replay loop, failed tracks stay visible ═══════

def test_batch_does_not_replay_an_attempted_but_unanalyzed_track():
    """A track that failed analysis stays in the queue but is never replayed."""
    _start_batch_run([_track("A"), _track("B")])
    play = _PlayRecorder()
    with patch("playlist_arranger.sources.spotify_source.play_track_on_device", side_effect=play):
        _ba._batch_advance_to_next()          # plays A
        assert _ba._batch_current_track_id == "A"
        _confirm_current_track()
        # A's buffer was discarded → A stays in the queue ("failed") ...
        _ps._on_buffer_discarded({"id": "A", "name": "Track A"}, reason="low_signal")
        assert [t["id"] for t in _state.analysis_queue] == ["A", "B"]
        # ... but the sequencer must move on to B, not back to A.
        _ba._batch_advance_to_next("A")

    assert play.uris == ["spotify:track:A", "spotify:track:B"]
    assert _ba._batch_current_track_id == "B"
    assert _ba._batch_processing is True


def test_batch_finishes_without_replay_and_reports_summary():
    """Acceptance: 2 tracks, each played once, analysed + removed → 'complete'."""
    _start_batch_run([_track("A"), _track("B")])
    play = _PlayRecorder()
    with patch("playlist_arranger.sources.spotify_source.play_track_on_device", side_effect=play):
        _ba._batch_advance_to_next()          # A
        _confirm_current_track()
        _complete("A")                        # A analysed → removed from the queue
        _ba._batch_advance_to_next("A")       # B
        _confirm_current_track()
        _complete("B")
        _ba._batch_advance_to_next("B")       # nothing left → finish

    assert play.uris == ["spotify:track:A", "spotify:track:B"]  # each played exactly once
    assert _ba._batch_processing is False
    assert _ba._batch_current_track_id is None

    completes = [i for i in _pending_items() if i.get("type") == "batch_complete"]
    assert len(completes) == 1
    assert completes[0]["succeeded"] == 2
    assert completes[0]["failed"] == 0


def test_batch_summary_counts_failed_tracks():
    """Failed tracks are not replayed and are counted in the completion summary."""
    _start_batch_run([_track("A"), _track("B")])
    play = _PlayRecorder()
    with patch("playlist_arranger.sources.spotify_source.play_track_on_device", side_effect=play):
        _ba._batch_advance_to_next()          # A
        _confirm_current_track()
        _ps._on_buffer_discarded({"id": "A", "name": "Track A"}, reason="low_signal")
        _ba._batch_advance_to_next("A")       # B
        _confirm_current_track()
        _complete("B")                        # B analysed and removed
        _ba._batch_advance_to_next("B")

    completes = [i for i in _pending_items() if i.get("type") == "batch_complete"]
    assert completes and completes[-1]["succeeded"] == 1 and completes[-1]["failed"] == 1
    # The failed track is still in the queue, the successful one is gone.
    assert [t["id"] for t in _state.analysis_queue] == ["A"]


def test_failed_track_shows_failed_reason_in_queue_status():
    """A failed batch track keeps a visible ``failed: <reason>`` queue status."""
    _start_batch_run([_track("A")])
    with patch("playlist_arranger.sources.spotify_source.play_track_on_device",
               side_effect=_PlayRecorder()):
        _ba._batch_advance_to_next()

    for reason in ("low_signal", "insufficient_coverage", "empty_buffer"):
        _state.clear_analysis_failed()
        _ps._on_buffer_discarded({"id": "A", "name": "Track A"}, reason=reason)
        assert _state.get_analysis_failed_reason("A") == reason
        assert _aq.queue_row_status({"id": "A"}) == f"failed: {reason}"
    # The track was never removed from the queue.
    assert [t["id"] for t in _state.analysis_queue] == ["A"]


def test_successful_analysis_clears_failed_reason():
    _start_batch_run([_track("A")])
    _state.mark_analysis_failed("A", "low_signal")
    _ps._on_buffer_submitted({"id": "A", "name": "Track A"})
    assert _state.get_analysis_failed_reason("A") is None
    _complete("A")
    assert _state.get_analysis_failed_reason("A") is None


def test_stop_batch_analysis_resets_attempted_ids():
    _start_batch_run([_track("A")])
    _ba._batch_attempted_ids.update({"A", "B"})
    _ba._batch_failed_ids["A"] = "low_signal"
    _ba._stop_batch_analysis()
    assert _ba._batch_attempted_ids == set()
    assert _ba._batch_failed_ids == {}


def test_on_start_batch_resets_attempted_ids(monkeypatch):
    """Starting a batch clears the previous run's attempted ids / failure marks."""
    _state.analysis_queue[:] = [_track("A")]
    _ba._batch_attempted_ids.add("stale-track")
    _ba._batch_failed_ids["stale-track"] = "low_signal"
    _state.mark_analysis_failed("stale-track", "low_signal")

    class MockSP:
        @staticmethod
        def current_playback():
            return None

        @staticmethod
        def devices():
            return {"devices": [{"id": "dev1", "name": "Dev", "is_restricted": False}]}

    monkeypatch.setattr(_state, "sp", MockSP())
    monkeypatch.setattr(_state, "spotify_device_id", "dev1")
    monkeypatch.setattr(_state, "audio_capture_device_index", 0)
    monkeypatch.setattr(_state, "stream", object())
    monkeypatch.setattr(_ps, "_start_listening", lambda: None)
    monkeypatch.setattr(_ps, "_start_analyzing", lambda: True)
    monkeypatch.setattr(_ps, "_start_capture_signal_check", lambda *a, **kw: None)

    with patch("playlist_arranger.sources.spotify_source.play_track_on_device",
               side_effect=_PlayRecorder()):
        _ps._on_start_batch()

    assert "stale-track" not in _ba._batch_attempted_ids
    assert _ba._batch_attempted_ids == {"A"}
    assert _ba._batch_failed_ids == {}
    assert _state.analysis_failed_reasons == {}


# ══ Item 2: false "track ended" detection ═══════════════════════════════════

def test_classify_batch_end_pause_is_not_an_end():
    """A stop shortly after confirmation is a pause, never a natural end."""
    st = _ba.new_end_state()
    st["last_progress_ms"] = 4000
    st["last_progress_at"] = 100.0
    out = _ba.classify_batch_end(
        st, now=105.0, item_id="A", current_track_id="A",
        duration_ms=200000, confirmed_at=103.0,
    )
    assert out == "pause"
    assert st["paused_since"] == 105.0


def test_classify_batch_end_before_near_end_is_pause():
    """10s+ after confirmation but far from the end → still a pause."""
    st = _ba.new_end_state()
    st["last_progress_ms"] = 60000
    st["last_progress_at"] = 100.0
    out = _ba.classify_batch_end(
        st, now=101.0, item_id="A", current_track_id="A",
        duration_ms=200000, confirmed_at=50.0,
    )
    assert out == "pause"


def test_classify_batch_end_requires_two_consecutive_polls():
    """Near the end: one poll is not enough, the second confirms the end."""
    st = _ba.new_end_state()
    st["last_progress_ms"] = 194000
    st["last_progress_at"] = 100.0
    first = _ba.classify_batch_end(
        st, now=101.0, item_id="A", current_track_id="A",
        duration_ms=200000, confirmed_at=50.0,
    )
    assert first == "pending_end"
    second = _ba.classify_batch_end(
        st, now=102.0, item_id="A", current_track_id="A",
        duration_ms=200000, confirmed_at=50.0,
    )
    assert second == "ended"


def test_classify_batch_end_uses_extrapolated_progress():
    """The locally extrapolated clock (not the raw snapshot) decides 'near end'."""
    st = _ba.new_end_state()
    st["last_progress_ms"] = 190000   # 10s before the end when observed
    st["last_progress_at"] = 100.0
    # 6s later the extrapolated progress is 196000 → near end (within 5s).
    assert _ba.classify_batch_end(
        st, now=106.0, item_id="A", current_track_id="A",
        duration_ms=200000, confirmed_at=50.0,
    ) == "pending_end"
    assert _ba.extrapolate_progress_ms(190000, 6.0, 200000) == 196000


def test_classify_batch_end_pause_timeout_stops_the_batch():
    st = _ba.new_end_state()
    st["last_progress_ms"] = 60000
    st["last_progress_at"] = 100.0
    assert _ba.classify_batch_end(
        st, now=101.0, item_id="A", current_track_id="A",
        duration_ms=200000, confirmed_at=50.0,
    ) == "pause"
    assert _ba.classify_batch_end(
        st, now=101.0 + _ba.BATCH_PAUSE_TIMEOUT_S + 1.0, item_id="A",
        current_track_id="A", duration_ms=200000, confirmed_at=50.0,
    ) == "pause_timeout"


def test_classify_batch_end_ignores_stale_snapshot():
    """A snapshot still showing another item right after a play command is stale."""
    st = _ba.new_end_state()
    out = _ba.classify_batch_end(
        st, now=102.0, item_id="PREVIOUS", current_track_id="NEW",
        duration_ms=200000, play_issued_at=100.0, confirmed_at=100.5,
    )
    assert out == "stale"
    # ... and once the 5s window has passed it is no longer treated as stale.
    assert _ba.is_stale_snapshot(now=106.0, play_issued_at=100.0,
                                 observed_item_id="PREVIOUS", current_track_id="NEW") is False


def test_classify_batch_end_waits_for_start_confirmation():
    """Never advance while playback of the track hasn't been confirmed yet."""
    st = _ba.new_end_state()
    assert _ba.classify_batch_end(
        st, now=200000.0, item_id="A", current_track_id="A",
        duration_ms=200000, confirmed_at=0.0,
    ) == "waiting"


def test_classify_batch_end_foreign_item_at_the_end_is_an_end():
    st = _ba.new_end_state()
    st["last_progress_ms"] = 196000
    st["last_progress_at"] = 100.0
    assert _ba.classify_batch_end(
        st, now=101.0, item_id="AUTOPLAY", current_track_id="A",
        duration_ms=200000, confirmed_at=50.0,
    ) == "ended"


def test_extrapolate_progress_ms_caps_at_duration():
    assert _ba.extrapolate_progress_ms(1000, 2.0, 200000) == 3000
    assert _ba.extrapolate_progress_ms(199000, 10.0, 200000) == 200000
    assert _ba.extrapolate_progress_ms(None, 5.0, 200000) == 0


# ══ Item 3: Spotify autoplay at track end must not stop the batch ═══════════

def test_classify_track_change_confirmed_stale_interference():
    assert _ba.classify_batch_track_change(
        expected_track_id="B", new_track_id="B", current_track_id="A", duration_ms=1000,
    ) == "confirmed"
    # Same old item id within 5s of the play command → stale snapshot.
    assert _ba.classify_batch_track_change(
        expected_track_id="B", new_track_id="A", current_track_id="A", duration_ms=1000,
        now=102.0, play_issued_at=100.0,
    ) == "stale"
    # A different item id well after the play command → real interference.
    assert _ba.classify_batch_track_change(
        expected_track_id="B", new_track_id="X", current_track_id="A", duration_ms=1000,
        now=120.0, play_issued_at=100.0,
    ) == "interference"


def test_classify_track_change_autoplay_after_natural_end():
    """A different item id near the end of the batch track = natural end + autoplay."""
    action = _ba.classify_batch_track_change(
        expected_track_id=None, new_track_id="AUTOPLAY", current_track_id="A",
        duration_ms=200000, last_progress_ms=195500, last_progress_at=100.0, now=101.0,
    )
    assert action == "autoplay_end"


def test_classify_track_change_external_change_early():
    """A different item id well before the end is a user action → stop the batch."""
    action = _ba.classify_batch_track_change(
        expected_track_id=None, new_track_id="OTHER", current_track_id="A",
        duration_ms=200000, last_progress_ms=60000, last_progress_at=100.0, now=101.0,
    )
    assert action == "external"


def test_classify_track_change_same_track_after_pause():
    """Resuming the current batch track after a pause must not stop the batch."""
    assert _ba.classify_batch_track_change(
        expected_track_id=None, new_track_id="A", current_track_id="A",
        duration_ms=200000, last_progress_ms=60000, last_progress_at=100.0, now=200.0,
    ) == "same_track"


def test_is_batch_end_window_polls_fast_in_the_last_seconds():
    assert _ba.is_batch_end_window(192500, 200000) is True    # 7.5s left
    assert _ba.is_batch_end_window(180000, 200000) is False   # 20s left
    assert _ba.is_batch_end_window(None, 200000) is False
    assert _ba.is_batch_end_window(1000, 0) is False


def test_is_near_track_end_windows():
    assert _ba.is_near_track_end(195000, 200000) is True       # default 5s window
    assert _ba.is_near_track_end(194000, 200000) is False
    assert _ba.is_near_track_end(195500, 200000, window_ms=_ba.BATCH_AUTOPLAY_NEAR_END_MS) is True
    assert _ba.is_near_track_end(193000, 200000, window_ms=_ba.BATCH_AUTOPLAY_NEAR_END_MS) is False


def test_autoplay_end_flushes_buffer_and_advances(monkeypatch):
    """On a natural end the buffer is flushed and the next track is started immediately."""
    calls = []
    monkeypatch.setattr(_ps._live_ctx, "set_playing", lambda playing: calls.append(("playing", playing)))
    monkeypatch.setattr(_ps._live_ctx, "sync_analyze_buffer",
                        lambda info: calls.append(("sync", info)))
    monkeypatch.setattr(_ps, "_batch_advance_to_next",
                        lambda tid=None: calls.append(("advance", tid)))

    _ps._handle_batch_natural_end_and_advance("A")

    assert calls == [("playing", False), ("sync", None), ("advance", "A")]


def test_autoplay_track_audio_is_not_collected():
    """Samples arriving while capture is paused never reach the analysis buffer."""
    ctx = _new_live_ctx()
    buf = _lb.AnalyzeBuffer(
        track_id="A", track_info={"id": "A", "name": "A", "duration_ms": 200000},
        sample_rate=22050,
    )
    ctx._analyze_buf = buf
    ctx.set_playing(False)   # what _handle_batch_natural_end_and_advance() does
    ctx.collect_samples(np.ones(1000, dtype=np.float32))
    assert buf.samples_count == 0
    assert buf.chunks == []


def test_poll_thread_skips_buffer_sync_for_autoplay_track():
    """The poll loop must not open an analysis buffer for Spotify's autoplay track."""
    src = inspect.getsource(_ps._card_listen_thread)
    assert "skip_buffer_sync = False" in src
    assert "if not skip_buffer_sync:" in src
    assert "_handle_batch_natural_end_and_advance(ctid_now)" in src


def test_poll_thread_natural_end_then_autoplay_completes_batch(monkeypatch):
    """End-to-end poll loop: A ends naturally → B starts → autoplay ends the batch.

    A single paused snapshot must not advance the batch (that used to cut tracks
    off after ~2 s and produced the A->B->A->B loop); two consecutive near-end
    polls do.  Spotify autoplay after B must complete the batch instead of
    stopping it as an "external change".
    """
    dur = 20000

    def snap(tid, progress, playing=True, duration=dur):
        return {
            "is_playing": playing, "progress_ms": progress, "timestamp": 1,
            "currently_playing_type": "track", "device": {"id": "dev1"},
            "item": {"id": tid, "name": f"Track {tid}", "duration_ms": duration,
                     "artists": [{"name": "Artist"}], "album": {"name": "Album"}},
            "context": {"uri": "spotify:playlist:pl1"},
        }

    script = [
        snap("A", 2000),                    # A confirmed playing
        snap("A", 9000),
        snap("A", 19600),                   # near the end
        snap("A", 19900, playing=False),    # paused poll 1 → not enough
        snap("A", 19900, playing=False),    # paused poll 2 → natural end → play B
        snap("B", 100),                     # B confirmed playing
        snap("B", 19600),                   # near the end of B
        snap("X", 300, duration=180000),    # Spotify autoplay → advance (queue empty)
    ]
    clock = [1000.0]

    class FakeSP:
        def __init__(self):
            self.i = 0

        def current_playback(self):
            clock[0] += 5.0
            if self.i >= len(script):
                _ps._listen_stop.set()
                return None
            s = script[self.i]
            self.i += 1
            return s

        def devices(self):
            return {"devices": [{"id": "dev1", "name": "Dev", "is_restricted": False}]}

        def pause_playback(self, device_id=None):
            pass

    plays = []

    def fake_play(sp, uri, device_id=None, confirm=True):
        plays.append(uri)
        return "play", {}

    _state.analysis_queue[:] = [_track("A", dur), _track("B", dur)]
    _state.sp = FakeSP()
    _state.spotify_device_id = "dev1"
    with _ba._batch_lock:
        _ba._batch_processing = True
        _ba._batch_current_track_id = "A"
        _ba._batch_expected_track_id = "A"
        _ba._batch_current_track_duration_ms = dur
        _ba._batch_play_issued_at = clock[0]
        _ba._batch_confirmed_at = 0.0
        _ba._batch_attempted_ids.add("A")

    monkeypatch.setattr(_ps, "_listen_mode", 1)
    monkeypatch.setattr(_ps, "_analyze_mode", 1)
    monkeypatch.setattr(_ps._live_ctx, "_save_track_worker_fn",
                        lambda **kw: None)
    monkeypatch.setattr(_ps, "_listen_stop", threading.Event())
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.setattr("time.time", lambda: clock[0])

    with patch("playlist_arranger.sources.spotify_source.play_track_on_device",
               side_effect=fake_play):
        t = threading.Thread(target=_ps._card_listen_thread, daemon=True)
        t.start()
        t.join(timeout=10)

    assert not t.is_alive(), "poll thread did not finish"
    # Each queue track played exactly once — no A->B->A replay.
    assert plays == ["spotify:track:B"]
    assert sorted(_ba._batch_attempted_ids) == ["A", "B"]
    assert _ba._batch_processing is False
    completes = [i for i in _pending_items() if i.get("type") == "batch_complete"]
    assert len(completes) == 1
    # No "stopped" notifications: the autoplay was recognised as a natural end.
    types = [i.get("type") for i in _pending_items()]
    assert "batch_stopped_external" not in types
    assert "batch_stopped_interference" not in types


# ══ Item 4: capture device / silent buffer handling ═════════════════════════

def test_flush_reports_low_signal_reason():
    ctx = _new_live_ctx()
    seen = []
    ctx.on_buffer_discarded_cb = lambda ti, reason=None: seen.append(reason)
    buf = _buffer(amplitude=10 ** (-52.0 / 20.0))   # below LOW_SIGNAL_RMS_DB_THRESHOLD
    with ctx.mode_lock:
        assert ctx._flush_analyze_buffer(buf, 0.95) is False
    assert seen == ["low_signal"]


def test_flush_reports_insufficient_coverage_reason():
    ctx = _new_live_ctx()
    seen = []
    ctx.on_buffer_discarded_cb = lambda ti, reason=None: seen.append(reason)
    buf = _buffer(amplitude=0.1)
    with ctx.mode_lock:
        assert ctx._flush_analyze_buffer(buf, 0.10) is False   # < MIN_COVERAGE_PCT
    assert seen == ["insufficient_coverage"]


def test_flush_reports_empty_buffer_reason():
    ctx = _new_live_ctx()
    seen = []
    ctx.on_buffer_discarded_cb = lambda ti, reason=None: seen.append(reason)
    buf = _lb.AnalyzeBuffer(
        track_id="t", track_info={"id": "t", "name": "T", "duration_ms": 1000},
        sample_rate=22050,
    )
    with ctx.mode_lock:
        assert ctx._flush_analyze_buffer(buf, 0.95) is False
    assert seen == ["empty_buffer"]


def test_flush_supports_single_argument_discard_callback():
    """Legacy 1-arg callbacks keep working (no TypeError)."""
    ctx = _new_live_ctx()
    seen = []
    ctx.on_buffer_discarded_cb = lambda ti: seen.append(ti["id"])
    buf = _buffer(amplitude=10 ** (-52.0 / 20.0), track_id="legacy")
    with ctx.mode_lock:
        assert ctx._flush_analyze_buffer(buf, 0.95) is False
    assert seen == ["legacy"]


def test_two_consecutive_low_signal_failures_stop_the_batch():
    _start_batch_run([_track("A"), _track("B")])
    assert _ba.note_batch_track_failed("A", "low_signal") is False
    assert _ba.note_batch_track_failed("B", "low_signal") is True
    assert _ba._batch_failed_ids == {"A": "low_signal", "B": "low_signal"}
    assert [i.get("type") for i in _pending_items()] == ["batch_stop_low_signal"]


def test_low_signal_streak_resets_after_a_successful_analysis():
    _start_batch_run([_track("A"), _track("B")])
    assert _ba.note_batch_track_failed("A", "low_signal") is False
    _ba.note_batch_track_analyzed()
    assert _ba.note_batch_track_failed("B", "low_signal") is False
    assert _pending_items() == []


def test_non_low_signal_failure_does_not_accumulate():
    _start_batch_run([_track("A"), _track("B"), _track("C")])
    for tid in ("A", "B", "C"):
        assert _ba.note_batch_track_failed(tid, "insufficient_coverage") is False
    assert _pending_items() == []


def test_on_start_batch_refuses_without_capture_device(monkeypatch):
    _state.analysis_queue[:] = [_track("A")]
    _state.sp = object()
    _state.spotify_device_id = "dev1"
    _state.audio_capture_device_index = None
    _state.stream = None
    notifies = []
    monkeypatch.setattr(_ps.ui, "notify", lambda msg, type=None: notifies.append(msg))

    _ps._on_start_batch()

    assert _ba._batch_processing is False
    assert any("No audio capture device is open" in m for m in notifies)
    assert [t["id"] for t in _state.analysis_queue] == ["A"]


def test_resolve_saved_capture_device_prefers_name_over_index():
    devices = [{"index": 1, "name": "Loop A"}, {"index": 2, "name": "Loop B"}]
    assert _ps._resolve_saved_capture_device_index(devices, "Loop B", 1) == ("2", None)


def test_resolve_saved_capture_device_falls_back_to_index():
    devices = [{"index": 1, "name": "Loop A"}]
    assert _ps._resolve_saved_capture_device_index(devices, "Gone", 1) == ("1", None)


def test_resolve_saved_capture_device_warns_only_when_both_fail():
    devices = [{"index": 1, "name": "Loop A"}]
    idx, warning = _ps._resolve_saved_capture_device_index(devices, "Gone", 99)
    assert idx is None
    assert warning and "not found" in warning
    assert _ps._resolve_saved_capture_device_index(devices, None, None) == (None, None)


def test_measure_capture_rms_db(monkeypatch):
    class Cap:
        actual_channels = 1
        audio_deque = collections.deque([0.5] * 1000)
        audio_lock = threading.Lock()

    monkeypatch.setattr(_ps, "_cap", Cap)
    rms_db = _ps._measure_capture_rms_db(0.0)
    assert rms_db == pytest.approx(20.0 * np.log10(0.5), abs=0.1)
    assert len(Cap.audio_deque) == 0   # deque drained while measuring


def test_measure_capture_rms_db_returns_none_without_samples(monkeypatch):
    class Cap:
        actual_channels = 1
        audio_deque = collections.deque()
        audio_lock = threading.Lock()

    monkeypatch.setattr(_ps, "_cap", Cap)
    assert _ps._measure_capture_rms_db(0.0) is None


def test_check_batch_capture_signal_stops_on_silence(monkeypatch):
    with _ba._batch_lock:
        _ba._batch_processing = True
    monkeypatch.setattr(_ps, "_measure_capture_rms_db", lambda duration_s=5.0: -70.0)
    # No loopback carries a signal → auto-detect finds nothing → stop.
    monkeypatch.setattr(_ps, "_detect_capture_device", lambda *a, **kw: None)
    assert _ps._check_batch_capture_signal(0) is False
    assert [i.get("type") for i in _pending_items()] == ["batch_stop_silent_capture"]


def test_check_batch_capture_signal_accepts_audible_capture(monkeypatch):
    with _ba._batch_lock:
        _ba._batch_processing = True
    monkeypatch.setattr(_ps, "_measure_capture_rms_db", lambda duration_s=5.0: -20.0)
    assert _ps._check_batch_capture_signal(0) is True
    assert _pending_items() == []


def test_drain_silent_capture_stops_batch_and_notifies(monkeypatch):
    with _ba._batch_lock:
        _ba._batch_processing = True
    notifies = []
    monkeypatch.setattr(_ps.ui, "notify", lambda msg, type=None: notifies.append(msg))

    _ps._drain_pending_ui_item({"type": "batch_stop_silent_capture"})

    assert _ba._batch_processing is False
    assert any("Capture device is silent" in m for m in notifies)
    assert any("loopback of the output device" in m for m in notifies)


def test_drain_pause_timeout_stops_batch_and_notifies(monkeypatch):
    with _ba._batch_lock:
        _ba._batch_processing = True
    notifies = []
    monkeypatch.setattr(_ps.ui, "notify", lambda msg, type=None: notifies.append(msg))

    _ps._drain_pending_ui_item({"type": "batch_stop_pause_timeout"})

    assert _ba._batch_processing is False
    assert any("paused" in m for m in notifies)


def test_detect_capture_device_picks_the_loudest_loopback(monkeypatch, caplog):
    devices = [
        {"index": 3, "name": "Loop Quiet", "loopback": True},
        {"index": 5, "name": "Loop Loud", "loopback": True},
        {"index": 7, "name": "Microphone", "loopback": False},
    ]
    rms_seq = [-62.0, -18.5]
    monkeypatch.setattr("playlist_arranger.audio.capture.list_loopback_devices",
                        lambda: devices)
    monkeypatch.setattr("playlist_arranger.audio.capture.start_audio_capture",
                        lambda idx, device_name=None: (("pa", idx), object(), f"dev{idx}"))
    monkeypatch.setattr("playlist_arranger.audio.capture.stop_capture", lambda pa, st: None)
    monkeypatch.setattr(_ps, "_measure_capture_rms_db",
                        lambda duration_s=1.5, poll_interval=0.25: rms_seq.pop(0))

    with caplog.at_level(logging.INFO, logger=_LOG_NAME):
        best = _ps._detect_capture_device(dwell_s=0.0)

    assert best == (5, "Loop Loud", -18.5)
    assert "rms_db=-62.0" in caplog.text
    assert "rms_db=-18.5" in caplog.text
    assert rms_seq == []   # the non-loopback microphone was never probed


# ══ Item 5: logging ════════════════════════════════════════════════════════

def test_batch_poll_logs_only_when_state_changes(caplog):
    with caplog.at_level(logging.INFO, logger=_LOG_NAME):
        key = _ps._log_batch_poll_change(None, tid="A", is_playing=True,
                                         device_id="dev1", progress_ms=1000)
        # Same item / is_playing / device → no new line (progress alone is not logged).
        _ps._log_batch_poll_change(key, tid="A", is_playing=True,
                                   device_id="dev1", progress_ms=2000)
        key = _ps._log_batch_poll_change(key, tid="A", is_playing=False,
                                         device_id="dev1", progress_ms=3000)
        key = _ps._log_batch_poll_change(key, tid="A", is_playing=True,
                                         device_id="dev2", progress_ms=4000)

    lines = [r.getMessage() for r in caplog.records if "poll (batch)" in r.getMessage()]
    assert len(lines) == 3
    assert key == ("A", True, "dev2")


def test_card_listen_thread_has_no_per_poll_debug_line():
    src = inspect.getsource(_ps._card_listen_thread)
    assert 'poll (batch): ' not in src          # the old per-poll debug format
    assert "_log_batch_poll_change" in src      # replaced by the change-only line
    assert 'Track started: %s' in src           # existing per-track line kept


def _device(id_, name="Dev", is_active=True, is_restricted=False):
    return {"id": id_, "name": name, "type": "Computer", "is_active": is_active,
            "is_restricted": is_restricted, "volume_percent": 50}


def test_play_track_logs_only_the_target_device(caplog):
    fake_sp = MagicMock()
    devices = [_device("dev1", "Target"), _device("dev2", "OtherTwo"),
               _device("dev3", "OtherThree")]
    with patch.object(_ss, "_get_device_list", return_value=devices), \
         patch.object(_ss, "_player_request", return_value=(204, None, "")), \
         patch.object(_ss, "confirm_playback",
                      return_value=(True, {"device_id": "dev1", "track_id": "abc"})):
        with caplog.at_level(logging.INFO, logger="playlist_arranger.sources.spotify_source"):
            path, _snap = _ss.play_track_on_device(fake_sp, "spotify:track:abc", device_id="dev1")

    assert path == "play"
    text = caplog.text
    assert "'Target'" in text
    # No per-device dump for the other devices any more.
    assert "OtherTwo" not in text
    assert "OtherThree" not in text


def test_play_track_warns_with_available_names_when_target_missing(caplog):
    fake_sp = MagicMock()
    with patch.object(_ss, "_get_device_list", return_value=[_device("dev2", "OtherTwo")]), \
         patch.object(_ss, "_player_request") as m_player:
        with caplog.at_level(logging.WARNING, logger="playlist_arranger.sources.spotify_source"):
            with pytest.raises(RuntimeError, match="not in the device list"):
                _ss.play_track_on_device(fake_sp, "spotify:track:abc", device_id="dev1")

    assert "OtherTwo" in caplog.text            # available device names logged
    assert m_player.call_count == 0


def test_play_track_skips_device_list_when_device_is_known_active():
    fake_sp = MagicMock()
    _ss._remember_active_device(fake_sp, "dev1")
    with patch.object(_ss, "_get_device_list") as m_devices, \
         patch.object(_ss, "_player_request", return_value=(204, None, "")), \
         patch.object(_ss, "confirm_playback",
                      return_value=(True, {"device_id": "dev1", "track_id": "abc"})):
        path, _snap = _ss.play_track_on_device(fake_sp, "spotify:track:abc", device_id="dev1")

    assert path == "play"
    assert m_devices.call_count == 0            # no unnecessary devices() call


def test_play_track_rechecks_device_list_after_failed_play():
    """A known-active device that stops confirming triggers a device-list re-check."""
    fake_sp = MagicMock()
    _ss._remember_active_device(fake_sp, "dev1")
    with patch.object(_ss, "_get_device_list", return_value=[_device("dev1")]) as m_devices, \
         patch.object(_ss, "_player_request", return_value=(204, None, "")), \
         patch.object(_ss, "confirm_playback", return_value=(False, None)), \
         patch.object(_ss.time, "sleep"):
        with pytest.raises(RuntimeError):
            _ss.play_track_on_device(fake_sp, "spotify:track:abc", device_id="dev1")

    assert m_devices.call_count >= 1
