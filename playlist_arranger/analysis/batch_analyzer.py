"""Batch analysis sequencer: state globals and sequencing logic.

Extracted from playlist_source.py -- pure move, no behavior changes.

Dependency injection: call configure() once from playlist_source.py at module load time
to set callbacks for functions that live in playlist_source (avoiding circular imports).
"""

import threading
import time
import logging

from playlist_arranger.ui.state import analysis_queue_lock as _queue_lock
from playlist_arranger.ui import state as _state

logger = logging.getLogger(__name__)

# --- Batch analysis state globals -----------------------------------------------

_batch_lock = threading.RLock()              # protects ALL _batch_* globals below (reentrant: _batch_advance_to_next -> _stop_batch_analysis/_rebuild_queue_ui)
_batch_processing = False               # True when batch analysis is running
_batch_current_track_id: str | None = None  # track ID currently being played in batch
_batch_current_track_duration_ms = 0     # expected duration of current batch track
_batch_track_start_time = 0.0            # time.time() when batch started current track
_batch_expected_track_id: str | None = None  # track ID we told Spotify to play (interference detection)
_batch_play_issued_at: float = 0.0       # time.time() when the play command was issued (0.0 = not pending)
_batch_confirmed_at: float = 0.0         # time.time() when the expected track was confirmed PLAYING (0.0 = not yet)
_batch_watchdog_fired_by_track_id: str | None = None  # prevents duplicate watchdog fires
_batch_btn = None                        # reference to the Start/Stop Batch Analysis button

# Per-batch bookkeeping (reset by _stop_batch_analysis() and _on_start_batch()):
#   _batch_attempted_ids -- every track id whose playback was issued in this run.
#       Such a track is NEVER replayed: a track that fails analysis stays in the
#       queue (so the UI can show "failed: <reason>") but is skipped by the
#       sequencer, which prevents the A->B->A->B loop.
#   _batch_failed_ids   -- track id -> failure reason ("low_signal",
#       "insufficient_coverage", "empty_buffer") for the failed-track status.
_batch_attempted_ids: set[str] = set()
_batch_failed_ids: dict[str, str] = {}
_batch_low_signal_streak = 0             # consecutive low_signal discards in this run
# NOTE: No frozen snapshot -- batch sequencer operates on the LIVE
# state.analysis_queue directly. Tracks added mid-batch are discovered
# when _batch_advance_to_next() re-checks the queue.

# --- Dependency injection: callbacks set by playlist_source --------------------

_stop_analyzing_fn = None
_stop_listening_fn = None
_safe_pause_playback_fn = None
_rebuild_queue_ui_fn = None
_ui_pending_lock = None
_ui_pending_queue = None


def configure(
    stop_analyzing_fn=None,
    stop_listening_fn=None,
    safe_pause_playback_fn=None,
    rebuild_queue_ui_fn=None,
    ui_pending_lock=None,
    ui_pending_queue=None,
):
    """Set callbacks that batch_analyzer needs from playlist_source (avoids circular import)."""
    global _stop_analyzing_fn, _stop_listening_fn, _safe_pause_playback_fn
    global _rebuild_queue_ui_fn, _ui_pending_lock, _ui_pending_queue
    _stop_analyzing_fn = stop_analyzing_fn
    _stop_listening_fn = stop_listening_fn
    _safe_pause_playback_fn = safe_pause_playback_fn
    _rebuild_queue_ui_fn = rebuild_queue_ui_fn
    _ui_pending_lock = ui_pending_lock
    _ui_pending_queue = ui_pending_queue


def push_pending_ui(item: dict):
    """Append *item* to the main-thread UI drain queue (safe from any thread).

    No-op when the queue was never wired (e.g. headless unit tests that import
    this module without ``playlist_source``).
    """
    if _ui_pending_lock is None or _ui_pending_queue is None:
        logger.debug("push_pending_ui: no UI queue wired — dropping %s", item.get("type"))
        return
    with _ui_pending_lock:
        _ui_pending_queue.append(item)


# --- Natural-end / pause detection -------------------------------------------
# A batch track may only be declared finished when the evidence is unambiguous;
# a transient paused/stale GET /me/player response right after a play command
# must never advance the sequencer (this used to cut tracks off after ~2 s).

BATCH_END_MIN_PLAY_S = 10.0        # a track cannot end naturally this soon after confirmation
BATCH_END_NEAR_END_MS = 5000       # "near the end" window for the stopped-poll path
BATCH_AUTOPLAY_NEAR_END_MS = 6000  # window used to recognise Spotify autoplay after the end
BATCH_END_CONFIRM_POLLS = 2         # consecutive near-end polls required before declaring the end
BATCH_PAUSE_TIMEOUT_S = 60.0       # bounded pause before the batch is stopped
BATCH_STALE_SNAPSHOT_S = 5.0       # ignore foreign item ids this soon after a play command
BATCH_PROMPT_END_POLL_WINDOW_MS = 8000  # poll fast during the last seconds of a batch track
BATCH_LOW_SIGNAL_STOP_AFTER = 2    # consecutive low_signal discards before the batch stops


def new_end_state() -> dict:
    """Return a fresh per-track end-detection state dict (mutated in place)."""
    return {
        "last_progress_ms": None,   # last progress_ms observed while the track was playing
        "last_progress_at": 0.0,    # local time.time() of that observation (extrapolation clock)
        "near_end_polls": 0,        # consecutive stopped polls while near the end
        "paused_since": None,       # time.time() of the first paused poll (pause timeout)
    }


def extrapolate_progress_ms(last_progress_ms, elapsed_s, duration_ms) -> int:
    """Extrapolate ``progress_ms`` from a locally maintained clock.

    ``last_progress_ms`` + ``elapsed_s`` seconds since it was observed, capped
    at ``duration_ms`` (so a stale snapshot can never claim a track is longer
    than it is).
    """
    if last_progress_ms is None:
        return 0
    progress = int(last_progress_ms + max(0.0, elapsed_s) * 1000.0)
    if duration_ms:
        progress = min(progress, int(duration_ms))
    return progress


def is_near_track_end(progress_ms, duration_ms, window_ms: int = BATCH_END_NEAR_END_MS) -> bool:
    """True when *progress_ms* is within *window_ms* of the track's end."""
    if not duration_ms or progress_ms is None:
        return False
    return progress_ms >= (duration_ms - window_ms)


def is_batch_end_window(progress_ms, duration_ms) -> bool:
    """True while a batch track is in its final seconds (→ poll with POLL_FAST)."""
    return is_near_track_end(progress_ms, duration_ms, window_ms=BATCH_PROMPT_END_POLL_WINDOW_MS)


def is_stale_snapshot(*, now, play_issued_at, observed_item_id, current_track_id) -> bool:
    """True when a snapshot is a leftover of the PREVIOUS track.

    Directly after a play command Spotify may still report the track that was
    playing before for a fraction of a second.  Anything that still shows a
    foreign item id within ``BATCH_STALE_SNAPSHOT_S`` is ignored.
    """
    if not play_issued_at or not observed_item_id or not current_track_id:
        return False
    if observed_item_id == current_track_id:
        return False
    return (now - play_issued_at) < BATCH_STALE_SNAPSHOT_S


def classify_batch_end(state: dict, *, now, item_id, current_track_id, duration_ms,
                       play_issued_at: float = 0.0, confirmed_at: float = 0.0) -> str:
    """Classify a poll where Spotify reports "not playing" for the batch track.

    ``state`` is the mutable dict returned by :func:`new_end_state`; it is
    updated in place on every call.

    Returns one of:
        "stale"         — snapshot belongs to the previous track (ignore)
        "waiting"       — playback never confirmed yet (start-timeout owns this)
        "pause"         — paused (or stopped) well before the end: do NOT advance
        "pending_end"   — near the end, but the end is not confirmed yet
        "ended"         — natural end confirmed (advance the batch)
        "pause_timeout" — paused longer than BATCH_PAUSE_TIMEOUT_S (stop the batch)
    """
    # 1. Stale snapshot: still showing another item right after the play command.
    if is_stale_snapshot(now=now, play_issued_at=play_issued_at,
                         observed_item_id=item_id, current_track_id=current_track_id):
        return "stale"

    # 2. Playback was never confirmed — the start-confirmation timeout owns this.
    if not confirmed_at:
        return "waiting"

    progress_ms = extrapolate_progress_ms(
        state.get("last_progress_ms"),
        now - (state.get("last_progress_at") or now),
        duration_ms,
    )
    near_end = is_near_track_end(progress_ms, duration_ms)

    # 3. A different item id right at the end = Spotify autoplay after the end.
    if near_end and item_id and current_track_id and item_id != current_track_id:
        state["near_end_polls"] = state.get("near_end_polls", 0) + 1
        state["paused_since"] = None
        return "ended"

    # 4. Anything before the near-end point is a pause, never an end.
    if (now - confirmed_at) < BATCH_END_MIN_PLAY_S or not near_end:
        state["near_end_polls"] = 0
        if state.get("paused_since") is None:
            state["paused_since"] = now
            logger.info(
                "Batch: playback paused %.0fs into the track (progress=%.0fms/%.0fms) — waiting",
                now - confirmed_at, progress_ms, duration_ms or 0,
            )
        if (now - state["paused_since"]) >= BATCH_PAUSE_TIMEOUT_S:
            return "pause_timeout"
        return "pause"

    # 5. Near the end — require BATCH_END_CONFIRM_POLLS consecutive observations.
    state["paused_since"] = None
    state["near_end_polls"] = state.get("near_end_polls", 0) + 1
    if state["near_end_polls"] >= BATCH_END_CONFIRM_POLLS:
        return "ended"
    logger.debug(
        "Batch: near the end (progress=%.0fms/%.0fms) — awaiting confirmation (%d/%d)",
        progress_ms, duration_ms, state["near_end_polls"], BATCH_END_CONFIRM_POLLS,
    )
    return "pending_end"


def classify_batch_track_change(*, expected_track_id, new_track_id, current_track_id,
                                duration_ms, last_progress_ms=None, last_progress_at=0.0,
                                now=None, play_issued_at: float = 0.0) -> str:
    """Classify an item-id change observed while a batch is running.

    Returns one of:
        "confirmed"    — the track we asked Spotify to play is now playing
        "stale"        — leftover snapshot of the previous track (ignore)
        "interference" — some other track took over early (user clicked) → stop batch
        "same_track"   — the current batch track resumed (e.g. after a pause)
        "autoplay_end" — the batch track ended and Spotify autoplayed → keep going
        "external"     — user/other client changed playback early → stop batch
    """
    now = time.time() if now is None else now

    if expected_track_id is not None:
        if new_track_id == expected_track_id:
            return "confirmed"
        if is_stale_snapshot(now=now, play_issued_at=play_issued_at,
                             observed_item_id=new_track_id,
                             current_track_id=expected_track_id):
            return "stale"
        return "interference"

    # The batch track was confirmed before (expected is None from here on).
    if current_track_id and new_track_id == current_track_id:
        return "same_track"

    progress_ms = extrapolate_progress_ms(
        last_progress_ms, now - (last_progress_at or now), duration_ms,
    )
    if is_near_track_end(progress_ms, duration_ms, window_ms=BATCH_AUTOPLAY_NEAR_END_MS):
        return "autoplay_end"
    return "external"


def note_batch_track_failed(track_id: str, reason: str) -> bool:
    """Record that *track_id* could not be analysed in this batch run.

    The track stays in the queue (visible "failed: <reason>" status) and is
    never replayed.  After ``BATCH_LOW_SIGNAL_STOP_AFTER`` consecutive
    ``low_signal`` failures the whole batch is stopped — playing the rest of
    the queue through a silent capture device is pointless.

    Returns True when the batch was asked to stop.
    """
    global _batch_low_signal_streak

    if not track_id:
        return False
    with _batch_lock:
        if not _batch_processing:
            return False
        _batch_failed_ids[track_id] = reason
        if reason == "low_signal":
            _batch_low_signal_streak += 1
        else:
            _batch_low_signal_streak = 0
        streak = _batch_low_signal_streak

    if streak < BATCH_LOW_SIGNAL_STOP_AFTER:
        return False

    logger.warning(
        "Batch: %d consecutive low-signal buffers (last track %s) — stopping batch analysis",
        streak, track_id[:8] if track_id else "?",
    )
    push_pending_ui({"type": "batch_stop_low_signal"})
    return True


def note_batch_track_analyzed():
    """Reset the consecutive low-signal streak (called when a buffer is submitted)."""
    global _batch_low_signal_streak
    with _batch_lock:
        _batch_low_signal_streak = 0


def _batch_run_summary() -> tuple[int, int]:
    """Return ``(succeeded, failed)`` counts for the current batch run.

    "Succeeded" = attempted and no longer in the queue (the worker removed it
    after saving).  "Failed" = attempted but still in the queue, whether or not
    a concrete reason was recorded.

    CALLER MUST hold ``_batch_lock`` (called from the finish path).
    """
    attempted = set(_batch_attempted_ids)
    with _queue_lock:
        remaining = {t.get("id") for t in _state.analysis_queue if t.get("id")}
    failed_ids = set(_batch_failed_ids) | (attempted & remaining)
    return len(attempted - failed_ids), len(attempted & failed_ids)


def _finish_batch(reason: str):
    """Finish the batch run: reset sequencer state, queue a ``batch_complete`` item.

    CALLER MUST hold ``_batch_lock``.
    """
    global _batch_processing, _batch_current_track_id, _batch_expected_track_id
    global _batch_play_issued_at, _batch_confirmed_at, _batch_watchdog_fired_by_track_id

    succeeded, failed = _batch_run_summary()
    _batch_processing = False
    _batch_current_track_id = None
    _batch_expected_track_id = None
    _batch_play_issued_at = 0.0
    _batch_confirmed_at = 0.0
    _batch_watchdog_fired_by_track_id = None
    logger.info(
        "Batch: %s — batch analysis complete (%d succeeded, %d failed)",
        reason, succeeded, failed,
    )
    # Push to pending queue -- _update_np_ui() drain runs on main thread and
    # calls _stop_batch_analysis() safely (never ui.timer from bg thread).
    push_pending_ui({
        "type": "batch_complete",
        "succeeded": succeeded,
        "failed": failed,
    })


# --- Batch sequencer logic -----------------------------------------------------

def _stop_batch_analysis():
    """Stop batch mode, pause playback, stop listen+analyze. Idempotent.

    Safe to call from any thread at any time -- all sub-operations are idempotent.
    Sets _batch_processing=False only if it was True (prevents double button reset
    when called from user click AND drain simultaneously)."""
    global _batch_processing, _batch_current_track_id, _batch_expected_track_id
    global _batch_play_issued_at, _batch_confirmed_at, _batch_watchdog_fired_by_track_id, _batch_btn
    global _batch_low_signal_streak

    was_processing = False
    with _batch_lock:
        if _batch_processing:
            was_processing = True
            _batch_processing = False
        _batch_current_track_id = None
        _batch_expected_track_id = None
        _batch_play_issued_at = 0.0
        _batch_confirmed_at = 0.0
        _batch_watchdog_fired_by_track_id = None
        # Per-batch bookkeeping starts fresh with the next batch run.
        _batch_attempted_ids.clear()
        _batch_failed_ids.clear()
        _batch_low_signal_streak = 0

    if _safe_pause_playback_fn:
        _safe_pause_playback_fn()

    if _stop_analyzing_fn:
        _stop_analyzing_fn()
    if _stop_listening_fn:
        _stop_listening_fn()
    _state.analysis_current_track_id = None

    if _batch_btn is not None and was_processing:
        _batch_btn.set_text("Start Batch Analysis")
        _batch_btn.props('color=green')

    logger.info("Batch analysis stopped")
    if _rebuild_queue_ui_fn:
        _rebuild_queue_ui_fn()


def _batch_advance_to_next(expected_track_id: str | None = None):
    """Advance batch sequencer to the NEXT track in the LIVE analysis queue.

    Operates on state.analysis_queue directly (not a frozen snapshot).
    Tracks added to the queue mid-batch become eligible for processing
    in the SAME batch run. _on_analysis_complete() removes completed
    tracks from the queue, so state.analysis_queue[0] naturally points
    to the next unprocessed track after each completion.

    Triggered by the polling thread (_card_listen_thread) when it detects
    that the current batch track has stopped playing (natural end via
    Spotify stopping playback after a single-track queue)."""
    global _batch_processing, _batch_current_track_id, _batch_current_track_duration_ms
    global _batch_track_start_time, _batch_expected_track_id, _batch_play_issued_at
    global _batch_confirmed_at, _batch_watchdog_fired_by_track_id

    with _batch_lock:
        if not _batch_processing:
            return
        if expected_track_id is not None and expected_track_id != _batch_current_track_id:
            logger.debug("_batch_advance_to_next: stale signal (expected=%s, current=%s) -- ignored",
                         expected_track_id[:8] if expected_track_id else "?",
                         _batch_current_track_id[:8] if _batch_current_track_id else "?")
            return

        # Snapshot the live queue under lock (avoids concurrent mutation races).
        with _queue_lock:
            queue_snapshot = list(_state.analysis_queue)

        # Check if the live queue is empty -- batch complete
        if not queue_snapshot:
            _finish_batch("analysis queue is empty")
            return

        # Find the next track that was NOT attempted in this batch run.
        # Attempted-but-unanalyzed tracks stay in the queue (so the UI can show
        # "failed: <reason>") but are never replayed -- replaying them is what
        # caused the endless A->B->A->B loop.
        next_track = None
        for t in queue_snapshot:
            tid = t.get("id", "")
            if not tid:
                continue
            if tid in _batch_attempted_ids:
                continue
            next_track = t
            break

        if next_track is None:
            failed = len(_batch_failed_ids)
            _finish_batch(
                f"no unattempted tracks left in the live queue ({failed} failed track(s) kept "
                "in the queue)"
            )
            return

        tid = next_track.get("id", "")
        if not tid:
            logger.warning("Batch: queue entry has no ID -- skipping")
            _batch_advance_to_next()
            return

        _batch_current_track_id = tid
        _batch_expected_track_id = tid
        _batch_play_issued_at = time.time()
        _batch_confirmed_at = 0.0
        # Playback of this track is being issued → never replay it in this run.
        _batch_attempted_ids.add(tid)

        if _state.sp and _state.spotify_device_id:
            try:
                from playlist_arranger.sources.spotify_source import play_track_on_device

                uri = f"spotify:track:{tid}"
                path, snapshot = play_track_on_device(_state.sp, uri, _state.spotify_device_id)
                logger.info(
                    "Batch: started playback of '%s' (id=%s, %d tracks remaining, path=%s, snapshot=%r)",
                    next_track.get("name", "?")[:40], tid[:8] if tid else "?",
                    len(queue_snapshot), path, snapshot,
                )
            except Exception as e:
                from playlist_arranger.sources.spotify_source import (
                    spotify_error_details,
                    classify_spotify_error,
                )

                status, reason, msg = spotify_error_details(e)
                category = classify_spotify_error(status, msg, reason=reason)
                logger.error(
                    "Batch: playback failed for '%s' (id=%s) — status=%s, reason=%s, msg=%s. "
                    "Stopping batch analysis.",
                    next_track.get("name", "?")[:40], tid[:8] if tid else "?",
                    status, reason, msg,
                )

                notify_msgs = {
                    "premium_required": "Spotify Premium is required to drive playback — batch analysis stopped.",
                    "device_restricted": "The selected Spotify device rejects remote playback — choose another device and restart batch analysis.",
                    "forbidden": "Spotify returned 403 for the playback request — batch analysis stopped. See log for details.",
                    "not_found": "Spotify playback device not found — batch analysis stopped. Select a device and restart manually.",
                    "network_error": "Spotify connection lost — batch analysis stopped. Reconnect and restart manually.",
                }
                notify_msg = notify_msgs.get(
                    category,
                    "Batch analysis stopped due to playback error. Check logs and restart manually.",
                )
                with _ui_pending_lock:
                    _ui_pending_queue.append({
                        "type": "notify",
                        "msg": notify_msg,
                        "color": "negative",
                    })
                _stop_batch_analysis()
                return

        # Playback command accepted and confirmed — start the per-track clock now.
        _batch_current_track_duration_ms = next_track.get("duration_ms", 0)
        _batch_track_start_time = time.time()
        _batch_watchdog_fired_by_track_id = None

    # Queue UI refresh for main asyncio drain (don't touch UI from background thread)
    with _ui_pending_lock:
        _ui_pending_queue.append({"type": "batch_advance_ui_sync"})


def batch_check_start_timeout() -> bool:
    """Give up if Spotify accepted the play command but never started playing.

    Returns True when the batch was stopped due to a start-confirmation timeout,
    False otherwise.  Safe to call from the polling thread; all UI mutation goes
    through the pending-queue drain.
    """
    from playlist_arranger import config as _cfg

    with _batch_lock:
        if not _batch_processing:
            return False
        if _batch_expected_track_id is None:
            return False
        if _batch_play_issued_at <= 0:
            return False

        elapsed = time.time() - _batch_play_issued_at
        if elapsed <= _cfg.BATCH_START_CONFIRM_TIMEOUT_S:
            return False
        expected = _batch_expected_track_id

    # Cheap best-effort snapshot for the log (never blocks the poll thread long).
    latest_snapshot = None
    try:
        if _state.sp is not None:
            from playlist_arranger.sources.spotify_source import playback_snapshot

            latest_snapshot = playback_snapshot(_state.sp)
    except Exception:
        latest_snapshot = None

    logger.error(
        "Batch: Spotify accepted the play command for track '%s' but never started "
        "playing it after %.1fs — giving up. latest_snapshot=%r",
        expected, elapsed, latest_snapshot,
    )

    with _ui_pending_lock:
        _ui_pending_queue.append({
            "type": "notify",
            "msg": "Spotify accepted the play command but never started playing — batch analysis stopped. Make the Spotify desktop client the active device (press Play in it once) and try again.",
            "color": "negative",
        })

    _stop_batch_analysis()
    return True


__all__ = [
    "_batch_lock",
    "_batch_processing",
    "_batch_current_track_id",
    "_batch_current_track_duration_ms",
    "_batch_track_start_time",
    "_batch_expected_track_id",
    "_batch_play_issued_at",
    "_batch_confirmed_at",
    "_batch_watchdog_fired_by_track_id",
    "_batch_attempted_ids",
    "_batch_failed_ids",
    "_batch_btn",
    "configure",
    "push_pending_ui",
    "_batch_advance_to_next",
    "_stop_batch_analysis",
    "batch_check_start_timeout",
    # Natural-end / pause detection
    "BATCH_END_MIN_PLAY_S",
    "BATCH_END_NEAR_END_MS",
    "BATCH_AUTOPLAY_NEAR_END_MS",
    "BATCH_END_CONFIRM_POLLS",
    "BATCH_PAUSE_TIMEOUT_S",
    "BATCH_STALE_SNAPSHOT_S",
    "BATCH_PROMPT_END_POLL_WINDOW_MS",
    "BATCH_LOW_SIGNAL_STOP_AFTER",
    "new_end_state",
    "extrapolate_progress_ms",
    "is_near_track_end",
    "is_batch_end_window",
    "is_stale_snapshot",
    "classify_batch_end",
    "classify_batch_track_change",
    "note_batch_track_failed",
    "note_batch_track_analyzed",
]