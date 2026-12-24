"""Playlist source selection: Spotify / Local files."""

import collections
import contextlib
import dataclasses
import pathlib
import asyncio
import json
import glob as _glob
import threading
import time
import logging

from nicegui import ui, app

from playlist_arranger.ui import state as _state
from playlist_arranger.cache.store import backup_exists as _backup_exists
from playlist_arranger.database import db as _db
from playlist_arranger.config import (
    load_settings,
    CACHE_DIR_DEFAULT,
    SPOTIFY_TRACE,
    SEEK_BACK_MIN_DELTA_MS,
    FREEZE_STALL_POLLS,
    FREEZE_MIN_STALL_SECONDS,
    LOW_SIGNAL_RMS_DB_THRESHOLD,
)

from playlist_arranger.analysis import batch_analyzer as _ba
from playlist_arranger.analysis.desc_status import get_desc_age_info
from playlist_arranger.analysis import desc_generator as _desc_gen
from playlist_arranger.ui.desc_dialog import show_desc_dialog
from playlist_arranger.ui import audio_viz as _viz
from playlist_arranger.ui import playlist_highlight as _ph
from playlist_arranger.sources import playlist_cache as _pc
from playlist_arranger.ui import desc_status as _ds
from playlist_arranger.ui import local_section as _ls
from playlist_arranger.ui import analysis_queue as _aq
from playlist_arranger.ui import track_table as _tt
# ---- Wire dependency injection (circular-import avoidance) ----
logger = logging.getLogger(__name__)


def _short_id(value, n=8):
    """Return *value* truncated to *n* chars for logs, or full when tracing."""
    if SPOTIFY_TRACE:
        return value
    return value[:n] if value else value

# ─── Description icon click handler (wired per-table via $parent.$emit) ───────

def _on_desc_icon_click(e):
    """Delegate to ``playlist_arranger.ui.track_table.on_desc_icon_click()``."""
    _tt.on_desc_icon_click(e)


# ─── "Now Playing" card mode state ────────────────────────────────────────────
_listen_mode = 0        # 0 = idle, 1 = listening
_analyze_mode = 0       # 0 = idle, 1 = analyzing
_listen_thread = None   # background daemon thread
_listen_stop = threading.Event()
_mode_lock = threading.Lock()

# Track being listened to / analyzed
_current_track = None       # {"id", "name", "artist", "duration_ms", "album"}
_current_track_elapsed = 0  # ms
_current_track_status = ""  # human-readable status line

# Stop-button processing state
_processing_stop = False    # True between stop-click and thread cleanup finish

# NOTE: Batch analysis state globals now live in playlist_arranger.analysis.batch_analyzer.
# Imported as _ba at top of file.  All code below must reference _ba._batch_* — the
# explicit module prefix prevents accidental shadowing by local/global variable scoping.
# No frozen snapshot — batch sequencer operates on the LIVE state.analysis_queue
# directly.  Tracks added mid-batch are discovered when _ba._batch_advance_to_next()
# re-checks the queue.
# Queue-based UI updates from background threads → main asyncio timer drain
_ui_pending_queue = collections.deque()
_ui_pending_lock = threading.Lock()
_ui_context_lock = threading.Lock()          # serialises remaining with _page_client: from deferred bg-thread sites (_notify_playing_track, _on_analysis_complete)
_needs_queue_highlight = False               # flag: set by batch_advance_ui_sync drain, consumed after rebuild
_audio_device_select_ref = None              # Audio Capture Device ui.select (updated on auto-switch)
_audio_device_option_key_by_name = {}        # device name → select option key (for name-based UI updates)


# _ph._sync_now_playing_row_highlight() moved to playlist_arranger/ui/playlist_highlight.py.
# Imported as _ph.  All calls below use _ph._sync_now_playing_row_highlight(...).


# ─── Live analyze context (moved to playlist_arranger/analysis/live_buffer.py) ──
from playlist_arranger.analysis.live_buffer import LiveAnalyzeContext
from playlist_arranger.audio import capture as _cap  # live module ref

# Shared lock — used by both playlist_source.py UI/poll threads and
# LiveAnalyzeContext collect_samples() + sync_analyze_buffer() internally.
_live_ctx = LiveAnalyzeContext(
    mode_lock=_mode_lock,
    is_analyze_mode=lambda: _analyze_mode == 1,
    capture_module=_cap,
)

# Track change callback — set below after _on_track_changed_cb is defined
_on_track_changed_cb = None  # callable(old_track_info, new_track_info) or None
_live_ctx.on_track_changed_cb = _on_track_changed_cb

# Analysis-complete callback — auto-removes track from queue after successful save
def _on_analysis_complete(track_info: dict):
    """Called from analyze worker thread after save_track_worker succeeds.
    Removes ALL occurrences of the tracked track ID from the analysis queue."""
    tid = track_info.get("id", "") if isinstance(track_info, dict) else ""
    if not tid:
        return
    with _state.analysis_queue_lock:
        before = len(_state.analysis_queue)
        _state.analysis_queue[:] = [t for t in _state.analysis_queue if t.get("id") != tid]
        removed = before - len(_state.analysis_queue)
    # Lock released — all following is outside critical section.
    # A successful analysis means any earlier "failed: <reason>" marker is stale.
    _state.clear_analysis_failed(tid)
    if removed == 0:
        # Track already removed by user (batch advance is decoupled — polling
        # thread handles track-changed detection independently).
        return
    _state.save_analysis_queue()
    if _state.analysis_current_track_id == tid:
        _state.analysis_current_track_id = None
    logger.info("Auto-removed %d occurrence(s) of '%s' from analysis queue (after successful analysis)",
                removed, track_info.get("name", "?")[:40])
    # _page_client now accessed via _ph._page_client
    if _ph._page_client is not None and getattr(_ph._page_client, 'has_socket_connection', False):
        try:
            with _ui_context_lock, _ph._page_client:
                _update_queue_label()
                _rebuild_queue_ui()
                ui.notify(f"'{track_info.get('name', '?')[:30]}' removed from queue (analysis complete)",
                          type="positive")
        except RuntimeError:
            logger.debug("_on_analysis_complete: client disconnected mid-callback")
        except Exception:
            logger.exception("Failed to rebuild queue UI from analysis-complete callback")

# Buffer-submitted callback: set processing status ONLY when worker starts
# after coverage check passes (not when playback begins).
def _on_buffer_submitted(track_info: dict):
    tid = track_info.get("id", "") if isinstance(track_info, dict) else ""
    if tid:
        _state.analysis_current_track_id = tid
        _state.clear_analysis_failed(tid)
        # A real, analysable buffer breaks the consecutive low-signal streak.
        _ba.note_batch_track_analyzed()
        logger.debug("Worker started processing: %s", track_info.get("name", "?")[:30])

def _on_buffer_discarded(track_info: dict, reason: str = "insufficient_coverage"):
    """Buffer dropped instead of analysed — mark the batch track as failed.

    *reason* is "low_signal", "insufficient_coverage" or "empty_buffer".  The
    track stays in the queue with a "failed: <reason>" status and the batch
    sequencer skips it (it is never replayed).
    """
    tid = track_info.get("id", "") if isinstance(track_info, dict) else ""
    if tid and _state.analysis_current_track_id == tid:
        _state.analysis_current_track_id = None
    name = track_info.get("name", "?")[:30] if isinstance(track_info, dict) else "?"
    logger.info("Buffer discarded (%s): %s", reason, name)
    if tid and _ba._batch_processing:
        _state.mark_analysis_failed(tid, reason)
        _ba.note_batch_track_failed(tid, reason)

_live_ctx.on_buffer_submitted_cb = _on_buffer_submitted
_live_ctx.on_buffer_discarded_cb = _on_buffer_discarded
_live_ctx.on_analysis_complete_cb = _on_analysis_complete

# ── Description generated callback (worker thread → UI refresh) ─────────────
def _on_desc_generated(track_id: str):
    """Called from desc_generator worker after a description is written to DB.
    Triggers table refresh for both playlist and queue tables, and live-updates
    the description dialog if it's still open for this track."""
    if not track_id:
        return
    logger.debug("Description generated for track_id=%s", track_id[:8] if track_id else "?")
    if _ph._page_client is not None and getattr(_ph._page_client, 'has_socket_connection', False):
        try:
            with _ui_context_lock, _ph._page_client:
                tid_short = track_id[:8] if track_id else "?"

                # 1. Queue table targeted update (only relevant if track is
                #    also in the analysis queue — most playlist-generated
                #    tracks will not be, which is normal and logged at DEBUG).
                _aq.update_queue_row_desc(track_id)

                # 2. Playlist table targeted update — iterate ALL currently-
                #    expanded playlist caches and mutate matching rows in-place.
                playlist_pids = list(_ph._playlist_rows_cache.keys())
                logger.info(
                    "_on_desc_generated(%s): checking %d playlist cache(s): %s",
                    tid_short, len(playlist_pids),
                    [p[:8] for p in playlist_pids],
                )
                for pid, rows_cache in _ph._playlist_rows_cache.items():
                    try:
                        table_ref = _ph._playlist_tables.get(pid)
                        if table_ref is None:
                            logger.debug(
                                "_on_desc_generated(%s): pid=%s has "
                                "rows_cache but no table_ref — skipping",
                                tid_short, pid[:8],
                            )
                            continue
                        updated = False
                        for row in rows_cache:
                            try:
                                if row.get("track_id") == track_id:
                                    old_icon = row.get("desc_icon", "?")
                                    combined = _state.get_track_status_with_desc(
                                        {"id": track_id, "duration_ms": 0}
                                    )
                                    new_icon = combined["desc_icon"]
                                    row["desc_icon"] = new_icon
                                    row["desc_color"] = combined["desc_color"]
                                    row["desc_caption"] = combined["desc_caption"]
                                    row["desc"] = combined["desc"]
                                    logger.info(
                                        "_on_desc_generated(%s): playlist pid=%s "
                                        "row FOUND, desc_icon '%s' → '%s'",
                                        tid_short, pid[:8], old_icon, new_icon,
                                    )
                                    updated = True
                                    break
                            except Exception:
                                logger.debug(
                                    "_on_desc_generated(%s): failed to update "
                                    "desc row in playlist pid=%s",
                                    tid_short, pid[:8],
                                )
                        if updated:
                            try:
                                # NiceGUI's table.update() only re-renders
                                # the DOM template; it does NOT re-serialize
                                # mutated-in-place dict changes to JSON for
                                # the client unless we reassign .rows first.
                                # Setting .rows = list(rows_cache) forces
                                # a fresh JSON serialization of the row data.
                                table_ref._props["rows"] = list(rows_cache)
                                table_ref.update()
                                logger.info(
                                    "_on_desc_generated(%s): playlist pid=%s "
                                    "rows reassigned + table.update() OK",
                                    tid_short, pid[:8],
                                )
                            except Exception:
                                logger.exception(
                                    "_on_desc_generated(%s): playlist pid=%s "
                                    "table.update() FAILED",
                                    tid_short, pid[:8],
                                )
                    except Exception:
                        logger.exception(
                            "_on_desc_generated(%s): outer exception while "
                            "refreshing playlist pid=%s",
                            tid_short, pid[:8],
                        )
                if not playlist_pids:
                    logger.info(
                        "_on_desc_generated(%s): no playlist caches — "
                        "track will update correctly when user next opens "
                        "the playlist (fresh DB read at build time).",
                        tid_short,
                    )

                # ── Live-update: push new description into open dialog ────
                _push_desc_to_open_dialog(track_id)

                ui.notify("Description generated and saved", type="positive")
        except Exception:
            logger.exception("_on_desc_generated callback failed for %s", track_id[:8] if track_id else "?")


def _push_desc_to_open_dialog(track_id: str):
    """If the desc dialog for *track_id* is currently open, push its new
    description text from the DB into the live textarea element.

    Guards against stale/closed dialogs: only acts when
    ``desc_dialog._current_open_track_id == track_id`` and the stored
    textarea reference is still valid (non-None, has a ``.value`` attribute).
    """
    try:
        from playlist_arranger.ui import desc_dialog as _dd
    except ImportError:
        return

    if _dd._current_open_track_id != track_id:
        return  # dialog is closed or showing a DIFFERENT track — don't overwrite

    textarea = getattr(_dd, "_current_textarea", None)
    if textarea is None:
        return  # dialog was closed between check and access

    # Read fresh description from DB
    entry = _db.get_track(track_id)
    desc_text = entry.get("desc_text") if isinstance(entry, dict) else None
    if not desc_text:
        return  # nothing to push

    # Update the textarea value (NiceGUI reactive binding)
    try:
        textarea.value = desc_text
        logger.debug("Pushed new description into open dialog for track_id=%s",
                     track_id[:8] if track_id else "?")
    except Exception:
        logger.exception("Failed to push description into open dialog for %s",
                         track_id[:8] if track_id else "?")

    # ── Also update the "Generated: ..." timestamp label ────────────────
    generated_label = getattr(_dd, "_current_generated_label", None)
    if generated_label is not None:
        desc_generated_at = entry.get("desc_generated_at") if isinstance(entry, dict) else None
        if desc_generated_at and isinstance(desc_generated_at, str) and desc_generated_at.strip():
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(desc_generated_at)
                if dt.tzinfo is None:
                    generated_str = dt.strftime("%Y-%m-%d %H:%M")
                else:
                    generated_str = dt.astimezone().strftime("%Y-%m-%d %H:%M")
            except (ValueError, TypeError):
                generated_str = desc_generated_at
        else:
            generated_str = "Never generated"
        try:
            generated_label.set_text(f"Generated: {generated_str}")
        except Exception:
            logger.exception("Failed to update generated-at label for %s",
                             track_id[:8] if track_id else "?")

_desc_gen.set_on_desc_generated(_on_desc_generated)
# Batch advance is NOT coupled to buffer submission/discard callbacks.
# Instead, batch advance is triggered by the polling thread (_card_listen_thread)
# when it detects that the current batch track has stopped playing (natural end).
# The worker (_on_analysis_complete) handles queue removal and status updates independently.

# ─── Idempotent listen/analyze helpers ───────────────────────────────────────
def _start_listening():
    """Start the listen polling thread. Idempotent."""
    global _listen_mode, _listen_thread, _listen_stop
    with _mode_lock:
        if _listen_mode == 1:
            return
        _listen_mode = 1
        _listen_stop.clear()
        _listen_thread = threading.Thread(target=_card_listen_thread, daemon=True)
        _listen_thread.start()
        logger.info("Now Playing: listening started")


def _stop_listening():
    """Stop the listen polling thread. Idempotent."""
    global _listen_mode, _listen_stop, _processing_stop, _analyze_mode
    was_analyzing = False
    with _mode_lock:
        if _listen_mode == 0:
            return
        _processing_stop = True
        _listen_mode = 0
        if _analyze_mode:
            _analyze_mode = 0
            was_analyzing = True
        if _btn_listen is not None:
            _btn_listen.props('color=orange')
            _btn_listen.set_text("Stopping...")
            _btn_listen.set_enabled(False)
        _listen_stop.set()
    # Lock released BEFORE calling flush/stop — avoids deadlock:
    # flush_before_stop() internally acquires self.mode_lock (same object as
    # _mode_lock).  If _mode_lock is a non-reentrant threading.Lock, a
    # nested acquire from the same thread blocks indefinitely.
    if was_analyzing:
        _live_ctx.flush_before_stop()
        _live_ctx.stop_poll_thread()
        logger.info("Analyze mode stopped: Listen stopped")


def _start_analyzing():
    """Start the analyze poll thread. Idempotent.

    Returns True when analysis is running (or already was), False only when
    listen mode is not active (analysis cannot start).
    """
    global _analyze_mode
    with _mode_lock:
        if _listen_mode != 1:
            logger.warning("Analyze requested but listen mode is not active — analysis not started")
            return False
        if _analyze_mode == 1:
            return True
        _analyze_mode = 1
        _live_ctx.start_poll_thread()

    _log_analyze_started()
    return True


def _log_analyze_started():
    """Log the capture device + current level once on a successful analyze start."""
    import numpy as np
    from playlist_arranger.audio.features import _to_mono

    selected_index = _state.audio_capture_device_index
    selected_name = _state.audio_capture_device_name
    opened_index = getattr(_cap, "current_device_index", None)
    opened_name = getattr(_cap, "current_device_name", None) or "?"

    if selected_name and opened_name != "?" and opened_name != selected_name:
        logger.warning(
            "Now Playing: capture device MISMATCH — selected index=%s name=%r "
            "but the open stream is on index=%s name='%s'",
            selected_index, selected_name, opened_index, opened_name,
        )

    rms_db = None
    try:
        if _cap.audio_deque is not None and len(_cap.audio_deque) >= 64:
            with _cap.audio_lock:
                window = np.array(list(_cap.audio_deque)[-4096:], dtype=np.float32)
            if len(window) >= 64:
                mono = (
                    _to_mono(window, _cap.actual_channels)
                    if _cap.actual_channels > 1 else window
                )
                rms = float(np.sqrt(np.mean(np.square(mono))) + 1e-12)
                rms_db = float(20.0 * np.log10(rms))
    except Exception:
        rms_db = None

    if rms_db is not None:
        logger.info(
            "Now Playing: analysis started (capture device index=%s name='%s' "
            "[selected index=%s name=%r], rms_db=%.1f)",
            opened_index, opened_name, selected_index, selected_name, rms_db,
        )
    else:
        logger.info(
            "Now Playing: analysis started (capture device index=%s name='%s' "
            "[selected index=%s name=%r])",
            opened_index, opened_name, selected_index, selected_name,
        )


def _stop_analyzing():
    """Stop the analyze poll thread. Idempotent.
    
    Flushes the current buffer BEFORE stopping the poll thread to ensure
    collected audio data is not discarded."""
    global _analyze_mode
    was_analyzing = False
    with _mode_lock:
        if _analyze_mode == 0:
            return
        _analyze_mode = 0
        was_analyzing = True
    # Lock released BEFORE calling flush/stop — avoids deadlock:
    # flush_before_stop() internally acquires self.mode_lock (same object as
    # _mode_lock).  If _mode_lock is a non-reentrant threading.Lock, a
    # nested acquire from the same thread blocks indefinitely.
    if was_analyzing:
        _live_ctx.flush_before_stop()
        _live_ctx.stop_poll_thread()
        # Clear simple-analyze queue highlight (batch highlight is separate)
        _aq._queue_now_playing_row_keys.clear()
        if _aq._queue_table_ref is not None and not _ba._batch_processing:
            _aq._queue_table_ref.selected = []
        logger.info("Now Playing: analysis stopped")


# UI element references (updated by polling thread)
_track_name_label = None
_track_progress_label = None
_track_status_label = None
_btn_listen = None
_btn_analyze = None
_np_card_container = None
_api_counter_label = None

# Viz-related global state (moved to playlist_arranger/ui/audio_viz.py).
# Imported as _viz at top of file. All code below must reference _viz._viz_*
# or _viz._update_viz() — no bare _viz_* references should remain.

# _playlist_expansions and _ph._auto_expanded_playlist_ids moved to
# playlist_arranger/ui/playlist_highlight.py.  Access via _ph._playlist_expansions etc.

# _page_client and _last_notified_playlist_id moved to
# playlist_arranger/ui/playlist_highlight.py.  Access via _ph._page_client etc.

# _playlist_tables, _playlist_rows_cache, _now_playing_row_keys moved to
# playlist_arranger/ui/playlist_highlight.py.  Access via _ph._playlist_tables etc.


# _auto_expand_playlist() and _collapse_playlist() moved to
# playlist_arranger/ui/playlist_highlight.py.  Use _ph._auto_expand_playlist() etc.


# _ph._notify_playing_track() moved to playlist_arranger/ui/playlist_highlight.py.
# Use _ph._notify_playing_track(...).

# ─── Batch poll diagnostics (log only on change) ─────────────────────────────

def _log_batch_poll_change(last_key, *, tid, is_playing, device_id, progress_ms=None):
    """Log one batch poll line, but ONLY when item id / is_playing / device change.

    Replaces the old per-poll ``poll (batch): ...`` debug spam.  Returns the new
    key so the caller can pass it back on the next poll.
    """
    key = (tid, bool(is_playing), device_id)
    if key == last_key:
        return last_key
    logger.info(
        "poll (batch) change: item=%s is_playing=%r device=%s progress_ms=%r",
        _short_id(tid), bool(is_playing), _short_id(device_id), progress_ms,
    )
    return key


# ─── Capture device / signal helpers ─────────────────────────────────────────

def _measure_capture_rms_db(duration_s: float = 5.0, poll_interval: float = 0.25):
    """Measure the RMS level (dBFS) of the live capture deque over *duration_s*.

    Drains ``capture.audio_deque`` while measuring.  Returns ``None`` when the
    device produced no samples at all (nothing measurable).
    """
    import numpy as np
    from playlist_arranger.audio.features import _to_mono

    chunks = []
    deadline = time.time() + max(float(duration_s), 0.0)
    while True:
        if _cap.audio_deque is not None:
            with _cap.audio_lock:
                if _cap.audio_deque:
                    chunks.append(np.array(list(_cap.audio_deque), dtype=np.float32))
                    _cap.audio_deque.clear()
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        time.sleep(min(poll_interval, remaining))

    if not chunks:
        return None
    y = np.concatenate(chunks)
    channels = getattr(_cap, "actual_channels", 1) or 1
    mono = _to_mono(y, channels) if channels > 1 else y
    rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-12))
    return float(20.0 * np.log10(rms))


def _check_batch_capture_signal(duration_s: float = 5.0) -> bool:
    """Verify the capture device actually carries Spotify's output.

    Returns True when the level is fine (or not measurable), False when the
    batch was asked to stop because the device is silent.
    """
    if not _ba._batch_processing:
        return True
    rms_db = _measure_capture_rms_db(duration_s)
    if not _ba._batch_processing:
        # The batch was stopped while measuring (user click / error) — do not
        # report a silence problem for a run that no longer exists.
        return True
    if rms_db is None:
        logger.info("Batch: capture level not measurable yet (no samples) — continuing")
        return True
    if rms_db < LOW_SIGNAL_RMS_DB_THRESHOLD:
        opened_name = getattr(_cap, "current_device_name", None) or "?"
        opened_index = getattr(_cap, "current_device_index", None)
        logger.warning(
            "Batch: capture device is silent (rms_db=%.1f < %.1f, device index=%s name='%s') "
            "— probing loopback devices for the active output endpoint",
            rms_db, LOW_SIGNAL_RMS_DB_THRESHOLD, opened_index, opened_name,
        )
        # The selected loopback can belong to an idle endpoint (e.g. "Realtek
        # Digital Output") while Spotify renders to another one.  Probe all
        # loopbacks and switch to the one that actually carries audio instead
        # of aborting the batch.
        switched = None
        if _ba._batch_processing:
            try:
                switched = _auto_switch_silent_capture_device()
            except Exception:
                logger.exception("Capture auto-detect failed")
        if not _ba._batch_processing:
            return True
        if switched is not None:
            logger.info(
                "Batch: switched to audible capture device '%s' (index=%s, rms_db=%.1f) "
                "— continuing batch",
                switched[1], switched[0], switched[2],
            )
            return True
        logger.warning(
            "Batch: no loopback device carries Spotify's output (selected '%s' rms_db=%.1f < %.1f) "
            "— stopping batch. Select the loopback of the output device Spotify plays to.",
            opened_name, rms_db, LOW_SIGNAL_RMS_DB_THRESHOLD,
        )
        # UI work happens on the main thread via the pending-queue drain.
        _ba.push_pending_ui({
            "type": "batch_stop_silent_capture",
            "device": opened_name,
        })
        return False
    logger.info(
        "Batch: capture device level OK (rms_db=%.1f, device index=%s name='%s')",
        rms_db,
        getattr(_cap, "current_device_index", None),
        getattr(_cap, "current_device_name", None) or "?",
    )
    return True


def _start_capture_signal_check(duration_s: float = 5.0):
    """Run :func:`_check_batch_capture_signal` on a daemon thread (never blocks the UI)."""
    threading.Thread(
        target=_check_batch_capture_signal, args=(duration_s,), daemon=True,
    ).start()


def _sync_capture_state_from_module(fallback_index=None, fallback_name=None):
    """Sync the selection globals with what the capture module actually opened.

    Device indices are only meaningful within a single PyAudio enumeration —
    the *name* is the stable identity used to detect a mismatch.
    """
    actual_index = getattr(_cap, "current_device_index", None)
    actual_name = getattr(_cap, "current_device_name", None)
    _state.audio_capture_device_index = (
        actual_index if actual_index is not None else fallback_index
    )
    _state.audio_capture_device_name = actual_name or fallback_name
    return _state.audio_capture_device_index, _state.audio_capture_device_name


def _auto_switch_silent_capture_device():
    """Probe loopbacks and switch capture to the loudest audible one.

    Called when the selected capture device measures silence while a batch
    track is playing — usually because the selected loopback belongs to an
    endpoint that is not rendering Spotify (e.g. "Realtek Digital Output")
    while the music goes to another endpoint.  Returns ``(index, name, rms_db)``
    on success, ``None`` when no loopback carries an audible signal.
    """
    best = _detect_capture_device(dwell_s=1.0)
    if not _ba._batch_processing:
        return None
    if best is None:
        logger.warning("Capture auto-detect: no loopback device carried a signal")
        return None
    idx, dev_name, rms_db = best
    if rms_db < LOW_SIGNAL_RMS_DB_THRESHOLD:
        logger.warning(
            "Capture auto-detect: loudest loopback '%s' is still silent "
            "(rms_db=%.1f < %.1f)",
            dev_name, rms_db, LOW_SIGNAL_RMS_DB_THRESHOLD,
        )
        return None

    from playlist_arranger.audio.capture import start_audio_capture, stop_capture

    # _detect_capture_device restored the previously selected (silent) stream;
    # replace it with the detected audible loopback (resolved by NAME).
    if _state.stream is not None:
        try:
            stop_capture(_state.pa, _state.stream)
        except Exception:
            logger.exception("Capture auto-detect: failed to close previous stream")
        _state.pa = None
        _state.stream = None

    _state.pa, _state.stream, _started_name = start_audio_capture(
        idx, device_name=dev_name,
    )
    if _state.stream is None:
        logger.error(
            "Capture auto-detect: failed to open detected loopback index=%s name=%r",
            idx, dev_name,
        )
        _state.pa = None
        return None

    actual_idx, actual_name = _sync_capture_state_from_module(idx, dev_name)
    # Keep the analyze buffer's sample-rate bookkeeping aligned with the new
    # stream (drop the silent samples if the rate changed).
    try:
        _live_ctx.on_capture_device_changed(_current_track)
    except Exception:
        logger.exception("Capture auto-detect: failed to reset analyze buffer")

    logger.info(
        "Capture auto-detect: switched capture device to '%s' (index=%s, rms_db=%.1f)",
        actual_name, actual_idx, rms_db,
    )
    _ba.push_pending_ui({
        "type": "batch_capture_switched",
        "index": actual_idx,
        "name": actual_name,
        "rms_db": rms_db,
    })
    return actual_idx, actual_name, rms_db


def _ensure_batch_capture_stream() -> bool:
    """Ensure an open capture stream matches the selected device and is alive.

    Reopens the stream (resolved by device NAME so a shifted PortAudio index
    cannot pick a different endpoint) when the stream is missing, inactive, or
    bound to a different device than the one currently selected.  Returns True
    when a usable stream is open.
    """
    from playlist_arranger.audio.capture import start_audio_capture, stop_capture

    stream = _state.stream
    selected_idx = _state.audio_capture_device_index
    selected_name = _state.audio_capture_device_name

    if stream is not None:
        try:
            active = stream.is_active()
        except Exception:
            active = True  # test/mock stream without is_active → assume usable
        opened_name = getattr(_cap, "current_device_name", None)
        if active and (not selected_name or not opened_name or opened_name == selected_name):
            return True
        logger.warning(
            "Batch: capture stream is not usable (active=%s, opened='%s', selected=%r) "
            "— reopening the selected capture device",
            active, opened_name, selected_name,
        )
        try:
            stop_capture(_state.pa, stream)
        except Exception:
            logger.exception("Batch: failed to close stale capture stream")
        _state.pa = None
        _state.stream = None

    if selected_idx is None and not selected_name:
        return False

    try:
        _state.pa, _state.stream, dev_name = start_audio_capture(
            selected_idx, device_name=selected_name,
        )
    except Exception:
        logger.exception(
            "Batch: failed to reopen capture device (index=%r name=%r)",
            selected_idx, selected_name,
        )
        _state.pa = None
        _state.stream = None
        return False

    if _state.stream is None:
        logger.error(
            "Batch: could not open capture device (index=%r name=%r): %s",
            selected_idx, selected_name, dev_name,
        )
        _state.pa = None
        return False

    actual_idx, actual_name = _sync_capture_state_from_module(selected_idx, selected_name)
    logger.info(
        "Batch: capture stream (re)opened on device index=%s name='%s'",
        actual_idx, actual_name,
    )
    return True


def _handle_batch_natural_end_and_advance(finished_track_id: str | None):
    """Finish a naturally-ended batch track and immediately start the next one.

    Spotify autoplay starts a "recommended" track the moment the batch track
    ends.  That audio must never roll into the next analysis buffer, so capture
    is paused and the finished buffer is flushed BEFORE the next queue track is
    started (the play command overrides Spotify's autoplay).
    """
    _live_ctx.set_playing(False)
    _live_ctx.sync_analyze_buffer(None)   # flush the finished track, start nothing
    logger.info("Batch: natural end of %s — advancing (autoplay ignored)",
                _short_id(finished_track_id))
    _batch_advance_to_next(finished_track_id)


def _resolve_saved_capture_device_index(devices, persisted_name, saved_index):
    """Resolve the saved capture device: NAME first, then index.

    Returns ``(index_str_or_None, warning_or_None)``.  A warning is only
    produced when a saved device exists but neither the name nor the index is
    present in the enumerated device list.
    """
    if persisted_name:
        for d in devices:
            if d.get("name") == persisted_name:
                return str(d.get("index")), None
    if saved_index is not None:
        saved_str = str(saved_index)
        if any(str(d.get("index")) == saved_str for d in devices):
            return saved_str, None
    if persisted_name or saved_index is not None:
        return None, (
            f"Saved audio capture device (name={persisted_name!r}, index={saved_index!r}) "
            "not found in the enumerated devices — the device list may have changed "
            "(plug/unplug). Please reselect."
        )
    return None, None


def _detect_capture_device(dwell_s: float = 1.5):
    """Probe every loopback device and return the loudest ``(index, name, rms_db)``.

    Intended to run while Spotify is playing: each loopback device is opened
    briefly, its RMS is measured, and the loudest one is returned (all measured
    values are logged at INFO).  The previously selected capture device is
    restored afterwards.  Returns ``None`` when no loopback produced a signal.
    """
    from playlist_arranger.audio.capture import (
        list_loopback_devices,
        start_audio_capture,
        stop_capture,
    )

    devices = [d for d in list_loopback_devices() if d.get("loopback")]
    if not devices:
        logger.warning("Detect capture device: no loopback devices found")
        return None

    previous_index = _state.audio_capture_device_index
    previous_name = (
        _state.audio_capture_device_name
        or getattr(_cap, "current_device_name", None)
    )
    if _state.stream is not None:
        stop_capture(_state.pa, _state.stream)
        _state.pa = None
        _state.stream = None

    best = None
    try:
        for d in devices:
            try:
                # Resolve by NAME against the fresh PyAudio enumeration — probing
                # by index from an earlier enumeration can hit the wrong device.
                pa, stream, _dev_name = start_audio_capture(
                    d["index"], device_name=d.get("name"),
                )
            except Exception:
                logger.exception("Detect capture device: failed to open '%s'", d.get("name"))
                continue
            if stream is None:
                logger.info("Detect capture device: '%s' could not be opened", d.get("name"))
                continue
            try:
                rms_db = _measure_capture_rms_db(dwell_s)
            finally:
                stop_capture(pa, stream)
                _state.pa = None
                _state.stream = None
            logger.info(
                "Detect capture device: '%s' (index=%s) rms_db=%s",
                d.get("name"), d.get("index"),
                "n/a" if rms_db is None else f"{rms_db:.1f}",
            )
            if rms_db is None:
                continue
            if best is None or rms_db > best[2]:
                best = (int(d["index"]), d.get("name", "?"), rms_db)
    finally:
        if previous_index is not None or previous_name:
            try:
                _state.pa, _state.stream, _name = start_audio_capture(
                    previous_index, device_name=previous_name,
                )
                if _state.stream is not None:
                    _sync_capture_state_from_module(previous_index, previous_name)
            except Exception:
                logger.exception("Detect capture device: failed to restore the previous device")

    if best is not None:
        logger.info("Detect capture device: loudest loopback is '%s' (index=%s, rms_db=%.1f)",
                    best[1], best[0], best[2])
    return best


def _new_seek_state():
    """Return a fresh seek-back / freeze-tracking state dict."""
    return {
        "last_progress_ms": 0,
        "pending_seek_back_from_ms": None,
        "no_progress_steps": 0,
        "last_progress_change_at": 0.0,
    }


def _classify_seek_back_step(state, tid, last_track_id, progress_ms, current_type,
                             is_playing, now=None):
    """Advance the seek-back / freeze state machine for one playback sample.

    A seek-back is only declared after *two consecutive* qualifying regressions
    on the same track, and never on a degenerate snapshot (track_id None or
    ``currently_playing_type`` other than ``"track"``).

    A "stale" (genuinely frozen) snapshot is declared only when playback is
    reported as active, the track id is unchanged, and ``progress_ms`` has not
    moved for ``FREEZE_STALL_POLLS`` consecutive polls spanning at least
    ``FREEZE_MIN_STALL_SECONDS``.  The Spotify ``timestamp`` field is NOT used:
    it only changes when the playback STATE changes (play/pause/seek/track
    change), so it remains constant during ordinary playback while
    ``progress_ms`` keeps increasing.

    ``state`` is a mutable dict as returned by ``_new_seek_state()``.  It is
    mutated in place on every call — progress tracking is never skipped.

    ``now`` is injectable for tests (defaults to ``time.monotonic()``).

    Returns one of:
        None        — nothing to do (forward/small step, or degenerate sample).
        "possible"  — first qualifying regression (pending recorded).
        "stale"     — genuine freeze: playing, same track, progress unchanged.
        "drain"     — second consecutive regression (seek-back confirmed).
    """
    if now is None:
        now = time.monotonic()

    progress_ms = progress_ms or 0
    prev_progress_ms = state["last_progress_ms"]
    degenerate = (current_type != "track") or (tid is None)
    same_track = tid is not None and tid == last_track_id

    # ── Progress-movement tracking (always updated, never skipped) ─────────
    if prev_progress_ms <= 0:
        # First sample for this track (callers reset last_progress_ms to 0 on
        # a track change) — start the freeze clock without counting a stall.
        state["no_progress_steps"] = 0
        state["last_progress_change_at"] = now
    elif progress_ms != prev_progress_ms:
        # Forward playback or a seek: either way progress is moving, so this
        # is not a freeze.
        state["no_progress_steps"] = 0
        state["last_progress_change_at"] = now
    else:
        state["no_progress_steps"] += 1

    state["last_progress_ms"] = progress_ms

    if degenerate:
        state["pending_seek_back_from_ms"] = None
        state["no_progress_steps"] = 0
        state["last_progress_change_at"] = now
        return None

    # ── Genuine freeze: playing, same track, progress not advancing ────────
    stalled = (
        is_playing
        and same_track
        and state["no_progress_steps"] >= FREEZE_STALL_POLLS
        and (now - state["last_progress_change_at"]) >= FREEZE_MIN_STALL_SECONDS
    )
    if stalled:
        state["pending_seek_back_from_ms"] = None
        return "stale"

    # ── Seek-back: two consecutive qualifying regressions on the same track ─
    if (
        same_track
        and prev_progress_ms > 0
        and progress_ms < prev_progress_ms - SEEK_BACK_MIN_DELTA_MS
    ):
        if state["pending_seek_back_from_ms"] is None:
            state["pending_seek_back_from_ms"] = prev_progress_ms
            return "possible"
        state["pending_seek_back_from_ms"] = None
        return "drain"

    state["pending_seek_back_from_ms"] = None
    return None


def _log_stale_snapshot(timestamp, last_log_time):
    """Log a rate-limited (once per 30 s) genuine playback-freeze warning.

    Only called after ``_classify_seek_back_step()`` confirmed a real freeze
    (playing + same track + ``progress_ms`` unchanged for N polls); an
    unchanged ``timestamp`` alone is NOT a freeze.

    Returns the updated ``last_log_time`` (so callers can keep their local
    rate-limit tracker in sync).
    """
    if time.time() - last_log_time >= 30.0:
        logger.info(
            "playback state frozen since timestamp=%s — target device is "
            "registered but not updating; restart the Spotify client and "
            "refresh the device list",
            timestamp,
        )
        return time.time()
    return last_log_time


# ─── Card logic: background polling thread (+ batch interference detection) ───
def _card_listen_thread():
    """Background thread: polls Spotify API for track info + highlight only."""
    global _current_track, _current_track_elapsed, _current_track_status
    global _listen_mode, _analyze_mode, _listen_stop, _processing_stop
    # _page_client now accessed via _ph._page_client
    from playlist_arranger.config import POLL_FAST, POLL_NORMAL

    last_track_id = None
    _seek_state = _new_seek_state()
    _batch_end = _ba.new_end_state()   # per-batch-track end/pause detection state
    _batch_end_track_id = None         # batch track id the end state belongs to
    _last_poll_log_key = None          # change-only batch poll logging
    last_playing_time = 0.0
    _last_highlighted_id = None
    _last_highlighted_pl = None
    _consecutive_poll_failures = 0
    _MAX_CONSECUTIVE_POLL_FAILURES = 3
    _last_waiting_log = 0.0
    _last_stale_log = 0.0

    while not _listen_stop.is_set():
        try:
            skip_buffer_sync = False   # autoplay audio must never enter the next buffer
            with _mode_lock:
                lm = _listen_mode

            if lm == 0:
                time.sleep(1.0)
                _current_track = None
                _current_track_elapsed = 0
                _current_track_status = ""
                _consecutive_poll_failures = 0
                continue

            try:
                cp = _state.sp.current_playback() if _state.sp else None
                _consecutive_poll_failures = 0
            except Exception as e:
                from playlist_arranger.sources.spotify_source import (
                    spotify_error_details,
                    classify_spotify_error,
                )

                status, reason, msg = spotify_error_details(e)
                category = classify_spotify_error(status, msg, reason=reason)

                # 401 — session expired: stop immediately, don't wait for 3 strikes.
                if category == "auth_expired":
                    logger.error(
                        "Spotify poll failed: session expired (status=%s, reason=%s, msg=%s) — "
                        "stopping listen/analyze/batch",
                        status, reason, msg,
                    )
                    with _ba._batch_lock:
                        bp = _ba._batch_processing
                    if bp:
                        _stop_batch_analysis()
                    _stop_listening()
                    with _ui_pending_lock:
                        _ui_pending_queue.append({
                            "type": "notify",
                            "msg": "Spotify session expired — reconnect.",
                            "color": "negative",
                        })
                    _consecutive_poll_failures = 0
                    time.sleep(POLL_FAST)
                    continue

                # 403 — premium / forbidden / device restricted: stop immediately.
                if category in ("premium_required", "forbidden", "device_restricted"):
                    logger.error(
                        "Spotify poll failed: %s (status=%s, reason=%s, msg=%s) — "
                        "stopping batch",
                        category, status, reason, msg,
                    )
                    with _ba._batch_lock:
                        bp = _ba._batch_processing
                    if bp:
                        _stop_batch_analysis()
                    _stop_listening()
                    _notify_msgs = {
                        "premium_required": "Spotify Premium is required to drive playback — batch analysis stopped.",
                        "forbidden": "Spotify returned 403 for the playback request — batch analysis stopped. See log for details.",
                        "device_restricted": "The selected Spotify device rejects remote playback — choose another device and restart batch analysis.",
                    }
                    with _ui_pending_lock:
                        _ui_pending_queue.append({
                            "type": "notify",
                            "msg": _notify_msgs[category],
                            "color": "negative",
                        })
                    _consecutive_poll_failures = 0
                    time.sleep(POLL_FAST)
                    continue

                # 429 — rate limited: don't count as failure; honor Retry-After.
                if category == "rate_limited":
                    retry_after = None
                    try:
                        headers = getattr(e, "headers", None)
                        raw = headers.get("Retry-After") if headers else None
                        if raw is not None:
                            retry_after = float(raw)
                    except Exception:
                        retry_after = None
                    wait = retry_after if retry_after is not None else 5.0
                    logger.warning("Spotify poll rate-limited (429) — sleeping %.1fs before retry", wait)
                    time.sleep(wait)
                    continue

                # network / server / unknown — keep the existing 3-strike behaviour.
                _consecutive_poll_failures += 1
                if _consecutive_poll_failures >= _MAX_CONSECUTIVE_POLL_FAILURES:
                    logger.error(
                        "Spotify poll failed %d consecutive times (last: %s) — "
                        "connection lost, stopping listen/analyze/batch",
                        _consecutive_poll_failures, e,
                    )
                    with _ba._batch_lock:
                        bp = _ba._batch_processing
                    if bp:
                        _stop_batch_analysis()
                    _stop_listening()
                    with _ui_pending_lock:
                        _ui_pending_queue.append({
                            "type": "notify",
                            "msg": "Spotify connection lost — batch analysis stopped. Reconnect and restart manually.",
                            "color": "negative",
                        })
                    _consecutive_poll_failures = 0
                else:
                    logger.warning("Spotify poll failed (%d/%d consecutive): %s",
                                   _consecutive_poll_failures,
                                   _MAX_CONSECUTIVE_POLL_FAILURES, e)
                time.sleep(POLL_FAST)
                continue

            if not cp or not cp.get("is_playing"):
                _live_ctx.set_playing(False)

                # ── Batch start-confirmation timeout (never-started track) ──
                if _ba.batch_check_start_timeout():
                    continue

                # ── Batch sequencer: track stopped → advance to next ─────
                with _ba._batch_lock:
                    bp = _ba._batch_processing
                    ctid = _ba._batch_current_track_id
                    bexpected = _ba._batch_expected_track_id
                    issued_at = _ba._batch_play_issued_at
                    ctd = _ba._batch_current_track_duration_ms
                    confirmed_at = _ba._batch_confirmed_at

                # A single paused/stale snapshot must NEVER advance the batch:
                # only a confirmed natural end may move the sequencer forward.
                # Transient pauses after a play command used to cut tracks off
                # after ~2s and made the batch alternate A->B->A->B forever.
                if bp and ctid is not None and bexpected is None:
                    if _batch_end_track_id != ctid:
                        _batch_end = _ba.new_end_state()
                        _batch_end_track_id = ctid
                    outcome = _ba.classify_batch_end(
                        _batch_end,
                        now=time.time(),
                        item_id=(cp.get("item") or {}).get("id") if cp else None,
                        current_track_id=ctid,
                        duration_ms=ctd,
                        play_issued_at=issued_at,
                        confirmed_at=confirmed_at,
                    )
                    if outcome == "ended":
                        logger.info("Batch sequencer: track ended naturally, advancing (id=%s)",
                                    _short_id(ctid))
                        _live_ctx.sync_analyze_buffer(None)  # flush the finished track
                        _batch_advance_to_next(ctid)
                    elif outcome == "pause_timeout":
                        logger.warning(
                            "Batch: playback paused for more than %.0fs - stopping batch analysis",
                            _ba.BATCH_PAUSE_TIMEOUT_S,
                        )
                        _live_ctx.sync_analyze_buffer(None)
                        _ba.push_pending_ui({"type": "batch_stop_pause_timeout"})
                    elif outcome == "stale":
                        logger.debug(
                            "Batch sequencer: ignoring stale stopped snapshot (item=%s, current=%s)",
                            _short_id((cp.get("item") or {}).get("id") if cp else None),
                            _short_id(ctid),
                        )
                    else:
                        # "pause" / "pending_end" / "waiting": never advance, and
                        # keep the buffer intact so playback can simply resume.
                        logger.debug("Batch sequencer: not playing (%s) - waiting", outcome)
                else:
                    _live_ctx.sync_analyze_buffer(None)

                # Rate-limited diagnostic so the log is never silent while waiting.
                _now = time.time()
                if bp and bexpected is not None and (_now - _last_waiting_log) >= 10.0:
                    outstanding = (_now - issued_at) if issued_at > 0 else 0.0
                    logger.info(
                        "Batch waiting for track to start: processing=%s expected_track=%s "
                        "current_track=%s play_outstanding=%.1fs",
                        bp, bexpected, ctid, outstanding,
                    )
                    _last_waiting_log = _now

                _current_track = None
                _current_track_elapsed = 0
                _current_track_status = "No track playing"
                last_track_id = None
                if last_playing_time > 0 and (time.time() - last_playing_time) > 60:
                    logger.info("Now Playing: auto-stopping after 60s of silence")
                    with _mode_lock:
                        _listen_mode = 0
                        _analyze_mode = 0
                    _listen_stop.set()
                    break
                time.sleep(POLL_FAST)
                continue

            item = cp.get("item") or {}
            tid = item.get("id")
            progress_ms = cp.get("progress_ms", 0)
            dur_ms = item.get("duration_ms", 0)

            if not tid or not dur_ms:
                time.sleep(POLL_FAST)
                continue

            _live_ctx.set_playing(True)

            last_playing_time = time.time()
            previous_track_info = _current_track

            new_track_info = {
                "id": tid,
                "name": item.get("name", "?"),
                "artist": ", ".join(a.get("name", "") for a in (item.get("artists") or [])),
                "album": (item.get("album") or {}).get("name", ""),
                "duration_ms": dur_ms,
            }
            _current_track_elapsed = progress_ms
            _current_track = new_track_info

            # Batch diagnostics: one line per CHANGE (item / is_playing / device)
            # instead of a debug line on every poll, plus the per-track
            # end-detection bookkeeping used by classify_batch_end().
            device_id = (cp.get("device") or {}).get("id")
            with _ba._batch_lock:
                bp_now = _ba._batch_processing
                b_ctid = _ba._batch_current_track_id
            if bp_now:
                _last_poll_log_key = _log_batch_poll_change(
                    _last_poll_log_key,
                    tid=tid, is_playing=cp.get("is_playing"),
                    device_id=device_id, progress_ms=progress_ms,
                )
                if b_ctid is not None:
                    if _batch_end_track_id != b_ctid:
                        _batch_end = _ba.new_end_state()
                        _batch_end_track_id = b_ctid
                    if tid == b_ctid:
                        _batch_end["last_progress_ms"] = progress_ms
                        _batch_end["last_progress_at"] = time.time()
                        _batch_end["near_end_polls"] = 0
                        _batch_end["paused_since"] = None

            context = cp.get("context") or {}
            context_uri = context.get("uri", "")
            pl_id_from_context = ""
            if context_uri.startswith("spotify:playlist:"):
                pl_id_from_context = context_uri.split(":")[-1]

            will_notify = pl_id_from_context != _last_highlighted_pl or tid != _last_highlighted_id
            if will_notify:
                _last_highlighted_pl = pl_id_from_context
                _last_highlighted_id = tid
                try:
                    _ph._notify_playing_track(pl_id_from_context, tid)
                    # Queue-row now-playing highlight (simple analyze mode only —
                    # batch has its own per-track highlight via _needs_queue_highlight).
                    if _analyze_mode == 1 and not _ba._batch_processing and tid:
                        with _ui_context_lock, _ph._page_client:
                            _ph._sync_row_highlight(
                                _aq._queue_table_ref,
                                _aq._queue_rows_cache,
                                _state.analysis_queue,
                                tid,
                                _aq._queue_now_playing_row_keys,
                                "queue",
                            )
                except Exception:
                    logger.exception("_notify_playing_track() crashed in polling thread")

            if tid != last_track_id:
                dur_s = dur_ms / 1000.0 if dur_ms else 0
                name = item.get("name", "?")
                artist = ", ".join(a.get("name", "") for a in (item.get("artists") or []))
                logger.info("Track started: %s - %s (id=%s, duration=%.0fs)", artist, name, tid[:8] if tid else "?", dur_s)

                # Batch track-change classification
                with _ba._batch_lock:
                    bp = _ba._batch_processing
                    ctid_now = _ba._batch_current_track_id
                    expected = _ba._batch_expected_track_id
                    issued_at_now = _ba._batch_play_issued_at
                if bp:
                    prev_dur_ms = (previous_track_info or {}).get("duration_ms", 0)
                    batch_action = _ba.classify_batch_track_change(
                        expected_track_id=expected,
                        new_track_id=tid,
                        current_track_id=ctid_now,
                        duration_ms=prev_dur_ms if expected is None else dur_ms,
                        last_progress_ms=_batch_end.get("last_progress_ms"),
                        last_progress_at=_batch_end.get("last_progress_at", 0.0),
                        play_issued_at=issued_at_now,
                    )
                    if batch_action == "confirmed":
                        with _ba._batch_lock:
                            _ba._batch_expected_track_id = None
                            _ba._batch_play_issued_at = 0.0
                            _ba._batch_confirmed_at = time.time()
                        logger.info("Batch: expected track %s confirmed playing", _short_id(tid))
                    elif batch_action == "stale":
                        logger.debug(
                            "Batch: ignoring stale snapshot (item=%s, expected=%s)",
                            _short_id(tid), _short_id(expected),
                        )
                    elif batch_action == "autoplay_end":
                        # Natural end + Spotify autoplay: keep the batch running.
                        # Flush the finished track, then immediately play the next
                        # unattempted queue track (overrides Spotify's autoplay).
                        # The autoplay track's audio is never collected because
                        # capture stays paused and no buffer is created for it.
                        logger.info(
                            "Batch: '%s' ended naturally - Spotify autoplayed %s; "
                            "advancing to the next queue track",
                            _short_id(ctid_now), _short_id(tid),
                        )
                        _handle_batch_natural_end_and_advance(ctid_now)
                        skip_buffer_sync = True
                    elif batch_action == "same_track":
                        logger.debug("Batch: track %s resumed", _short_id(tid))
                    elif batch_action == "interference":
                        with _ba._batch_lock:
                            _ba._batch_processing = False
                            _ba._batch_expected_track_id = None
                            _ba._batch_play_issued_at = 0.0
                            _ba._batch_current_track_id = None
                        logger.warning("Batch stopped: user changed track manually (expected=%s, got=%s)",
                                       _short_id(expected), _short_id(tid))
                        with _ui_pending_lock:
                            _ui_pending_queue.append({"type": "batch_stopped_interference"})
                    elif batch_action == "external":
                        with _ba._batch_lock:
                            _ba._batch_processing = False
                            _ba._batch_expected_track_id = None
                            _ba._batch_play_issued_at = 0.0
                            _ba._batch_current_track_id = None
                        logger.warning("Batch stopped: external track change detected during active batch (track=%s)",
                                       _short_id(tid))
                        with _ui_pending_lock:
                            _ui_pending_queue.append({"type": "batch_stopped_external"})

                if not skip_buffer_sync:
                    _live_ctx.sync_analyze_buffer(new_track_info)
                cb = _on_track_changed_cb
                if cb:
                    try:
                        cb(previous_track_info, new_track_info)
                    except Exception:
                        logger.exception("_on_track_changed_cb crashed")
                last_track_id = tid
                _seek_state.update(_new_seek_state())

            # ── Seek-back / freeze detection (never gated on ``timestamp``) ──
            action = _classify_seek_back_step(
                _seek_state,
                tid,
                last_track_id,
                progress_ms,
                cp.get("currently_playing_type"),
                bool(cp.get("is_playing")),
            )
            if action == "stale":
                prev_stale_log = _last_stale_log
                _last_stale_log = _log_stale_snapshot(cp.get("timestamp"), _last_stale_log)
                if _last_stale_log != prev_stale_log:
                    # Rate-limited raw-field diagnostic: only a real freeze
                    # reaches here (see _classify_seek_back_step).
                    logger.debug(
                        "poll freeze diagnostic: is_playing=%r progress_ms=%r "
                        "timestamp=%r item_id=%r device_id=%r no_progress_steps=%d",
                        cp.get("is_playing"), progress_ms, cp.get("timestamp"),
                        tid, (cp.get("device") or {}).get("id"),
                        _seek_state["no_progress_steps"],
                    )
            elif action == "possible":
                logger.debug(
                    "Possible seek-back for track %s: %d ms -> %d ms — awaiting confirmation",
                    _short_id(tid), _seek_state["pending_seek_back_from_ms"], progress_ms,
                )
            elif action == "drain":
                with _mode_lock:
                    buf = _live_ctx.analyze_buf
                    already_submitted = (
                        buf is not None
                        and buf.track_id == tid
                        and buf.submitted
                    )
                if already_submitted:
                    logger.debug(
                        "Seek-back/loop detected for already-submitted track %s — ignoring, no re-collection",
                        _short_id(tid),
                    )
                else:
                    logger.info(
                        "Seek-back/loop detected for track %s (not yet submitted) — draining partial buffer and restarting",
                        _short_id(tid),
                    )
                    _live_ctx.sync_analyze_buffer(None)
                    _live_ctx.sync_analyze_buffer(new_track_info)

            dm, ds = divmod(dur_ms // 1000, 60)
            em, es = divmod(progress_ms // 1000, 60)
            pct = min(progress_ms / max(dur_ms, 1) * 100, 100)
            _current_track_status = f"{em}:{es:02d} / {dm}:{ds:02d}  ({pct:.0f}%)"

            if bp_now and _ba.is_batch_end_window(progress_ms, dur_ms):
                # Batches poll fast in the last seconds of a track so the end
                # (and Spotify autoplay right after it) is detected promptly.
                interval = POLL_FAST
            elif progress_ms < dur_ms * 0.10 or progress_ms > dur_ms * 0.90:
                interval = POLL_FAST
            else:
                interval = POLL_NORMAL

            slept = 0.0
            while slept < interval and not _listen_stop.is_set():
                time.sleep(0.5)
                slept += 0.5
                if _listen_mode == 0:
                    break
        except Exception:
            logger.exception("polling thread body crashed — sleeping POLL_FAST and retrying")
            time.sleep(POLL_FAST)

    logger.debug("Listen thread cleanup starting")
    _reset_now_playing_state()
    _processing_stop = False
    logger.debug("Background thread cleanup complete, _processing_stop cleared")


def _reset_now_playing_state():
    """Reset global Now Playing track state so UI shows idle after stop."""
    global _current_track, _current_track_elapsed, _current_track_status
    _current_track = None
    _current_track_elapsed = 0
    _current_track_status = ""
    logger.debug("Now Playing state cleared after stop")


# ─── Queue drain helper (called from _update_np_ui on the main asyncio loop) ──
def _drain_pending_ui_item(item: dict) -> bool:
    """Unpack and execute a pending UI queue item.
    Called from _update_np_ui() on the main asyncio timer — no background thread.
    Returns True if a queue-table rebuild is needed (batched by the caller).
    """
    typ = item.get("type", "")
    try:
        if typ == "notify":
            ui.notify(item["msg"], type=item.get("color", "info"))
        elif typ == "batch_stopped_external":
            # Atomic: toggle button AND show notification in one drain pass
            if _ba._batch_btn is not None:
                _ba._batch_btn.set_text("Start Batch Analysis")
                _ba._batch_btn.props('color=green')
            ui.notify("Batch analysis stopped — playback was changed externally", type="warning")
        elif typ == "batch_stopped_interference":
            if _ba._batch_btn is not None:
                _ba._batch_btn.set_text("Start Batch Analysis")
                _ba._batch_btn.props('color=green')
            ui.notify("Batch stopped — track changed manually", type="warning")
        elif typ == "batch_complete":
            # Run full cleanup: stop listen+analyze, pause playback, reset button.
            # Called safely on the main thread via _update_np_ui() drain —
            # NEVER directly from a background thread.
            # _stop_batch_analysis() already calls _rebuild_queue_ui() internally,
            # so we return False to avoid a redundant second rebuild from the caller.
            _stop_batch_analysis()
            n_ok = item.get("succeeded")
            n_fail = item.get("failed")
            if n_ok is None and n_fail is None:
                ui.notify("Batch analysis complete", type="positive")
            else:
                ui.notify(
                    f"Batch analysis complete — {n_ok or 0} succeeded, {n_fail or 0} failed",
                    type="positive" if not n_fail else "warning",
                )
            return False
        elif typ == "batch_capture_switched":
            # Auto-detect found the loopback that actually carries Spotify's
            # output — point the dropdown/storage at it and inform the user.
            name = item.get("name") or "?"
            rms_db = item.get("rms_db")
            try:
                key = _audio_device_option_key_by_name.get(name)
                if key is not None and _audio_device_select_ref is not None:
                    _audio_device_select_ref.set_value(key)
            except Exception:
                logger.exception("Failed to update capture device select after auto-switch")
            try:
                app.storage.general["audio_capture_device_name"] = name
            except Exception:
                logger.exception("Failed to persist auto-switched capture device name")
            level = f" (measured {rms_db:.1f} dB)" if isinstance(rms_db, (int, float)) else ""
            ui.notify(
                f"Selected capture device was silent — switched to '{name}'{level}",
                type="warning",
            )
        elif typ in ("batch_stop_silent_capture", "batch_stop_low_signal"):
            # The capture device carries no audio — every further track would
            # fail the same way, so stop the batch and leave the queue untouched.
            _stop_batch_analysis()
            msg = (
                "Capture device is silent. Select the loopback of the output device "
                "Spotify plays to."
            )
            dev = item.get("device")
            if dev:
                msg += f" (active device: '{dev}')"
            ui.notify(msg, type="negative")
            return False
        elif typ == "batch_stop_pause_timeout":
            _stop_batch_analysis()
            ui.notify(
                "Playback was paused for more than 60 s — batch analysis stopped.",
                type="warning",
            )
            return False
        elif typ == "watchdog_skip":
            ui.notify("Batch: track skipped (insufficient coverage)", type="warning")
        elif typ == "rebuild_queue":
            return True  # rebuild needed
        elif typ == "batch_advance_ui_sync":
            # These two must never be separated — a flag left True without its
            # accompanying True return could get silently absorbed by
            # _needs_queue_highlight surviving into a drain pass that has no
            # rebuild, causing a stale highlight write against not-yet-rebuilt rows.
            global _needs_queue_highlight
            _needs_queue_highlight = True
            return True  # rebuild + highlight needed (highlight after rebuild)
        else:
            logger.warning("Unknown UI queue item type: %s", typ)
    except Exception:
        logger.exception("_drain_pending_ui_item() failed for item type=%s", typ)
    return False


# ─── UI updater tick (+ batch watchdog) ──────────────────────────────────────
def _update_np_ui():
    global _np_card_container, _api_counter_label

    # ── Drain pending UI updates from background threads ──
    # Pop items under lock, process OUTSIDE lock — avoids AB-BA deadlock
    # with _batch_lock: _batch_advance_to_next() on bg thread does
    # batch_lock → ui_pending_lock, while _drain_pending_ui_item can
    # callback into batch_lock (via _stop_batch_analysis). Releasing
    # ui_pending_lock before processing breaks the cycle.
    to_drain = []
    with _ui_pending_lock:
        while _ui_pending_queue:
            to_drain.append(_ui_pending_queue.popleft())
    needs_rebuild = False
    for item in to_drain:
        if _drain_pending_ui_item(item):
            needs_rebuild = True

    global _needs_queue_highlight
    if needs_rebuild:
        _rebuild_queue_ui()
        if _needs_queue_highlight:
            # Apply selection highlight on the fresh rows (batch advance only)
            # Find the current batch track's row by ID — don't assume row [0]
            # queue globals now in _aq module
            if _aq._queue_table_ref is not None and _aq._queue_rows_cache:
                ctid = _ba._batch_current_track_id
                if ctid:
                    # _queue_rows_cache maps to queue positions, not track IDs directly.
                    # Build a local index: find which queue entry has this track ID.
                    target_row = None
                    for i, t in enumerate(_state.analysis_queue):
                        if t.get("id") == ctid and i < len(_aq._queue_rows_cache):
                            target_row = _aq._queue_rows_cache[i]
                            break
                if target_row is None and _aq._queue_rows_cache:
                    target_row = _aq._queue_rows_cache[0]  # fallback: first row
                if target_row is not None:
                    _aq._queue_table_ref.selected = [target_row]
        _needs_queue_highlight = False

    try:
        if _np_card_container is None:
            return
        _np_card_container.clear()
        with _np_card_container:
            _render_np_inner()
    except Exception:
        logger.exception("_update_np_ui() failed — timer callback crashed")

    # ── Refresh desc generator status row ─────────────────────────────────
    try:
        global _desc_status_container
        if _desc_status_container is not None:
            _desc_status_container.clear()
            with _desc_status_container:
                _render_desc_status()
    except Exception:
        logger.exception("_desc_status_container refresh failed")

    try:
        if _api_counter_label is not None and _state.sp is not None:
            count = getattr(_state, 'api_calls', 0)
            _api_counter_label.set_text(f"🔄 {count} calls")
    except Exception:
        logger.exception("API counter update failed")

    try:
        if _current_track is not None:
            tid = _current_track.get("id", "")
            plid = _state.current_playlist_id
            _ph._sync_now_playing_row_highlight(plid, tid)
            # Also highlight the queue row when analyzing (not batch — batch
            # has its own per-track highlight via _needs_queue_highlight above).
            if _analyze_mode == 1 and not _ba._batch_processing and tid:
                _ph._sync_row_highlight(
                    _aq._queue_table_ref,
                    _aq._queue_rows_cache,
                    _state.analysis_queue,
                    tid,
                    _aq._queue_now_playing_row_keys,
                    "queue",
                )
    except Exception:
        logger.exception("Selection re-sync check failed")

    # ── Batch analysis watchdog ────────────────────────────────────────────
    # The watchdog does NOT mutate state.analysis_queue directly. Instead it
    # just forces the sequencer to advance past a stuck track. The normal
    # Listen/Analyze buffer-flush path handles coverage checks and queue
    # removal independently — per the worker/sequencer separation design.
    try:
        with _ba._batch_lock:
            bp = _ba._batch_processing
            ctid = _ba._batch_current_track_id
            ctd = _ba._batch_current_track_duration_ms
            ts = _ba._batch_track_start_time
            wf = _ba._batch_watchdog_fired_by_track_id
        if bp and ctid:
            track_dur_s = ctd / 1000.0 if ctd else 0
            if track_dur_s > 0:
                elapsed = time.time() - ts
                if elapsed > track_dur_s + 50:
                    if wf != ctid:
                        with _ba._batch_lock:
                            _ba._batch_watchdog_fired_by_track_id = ctid
                        logger.warning(
                            "Batch watchdog: track %s exceeded expected duration (%.0fs + 50s grace), forcing advance",
                            ctid[:8] if ctid else "?", track_dur_s)
                        with _ui_pending_lock:
                            _ui_pending_queue.append({"type": "watchdog_skip"})
                        _batch_advance_to_next(ctid)
    except Exception:
        logger.exception("Batch watchdog check failed")


# ─── Now Playing card UI ──────────────────────────────────────────────────────
def _build_now_playing_card():
    global _np_card_container, _btn_listen, _btn_analyze
    global _track_name_label, _track_progress_label, _track_status_label
    global _desc_status_container

    with ui.card().classes("w-full") as card:
        with ui.column().classes("w-full gap-2") as _np_card_container:
            _render_np_inner()
        ui.timer(0.5, _update_np_ui)

    # ── Description generator status row (visually grouped with Now Playing) ──
    with ui.row().classes("w-full gap-2 items-center mt-2") as _desc_status_container:
        _render_desc_status()

    _viz.init_canvas_js(_viz._viz_canvas_id)

    ui.timer(0.3, _viz._update_viz)


def _render_np_inner():
    global _btn_listen, _btn_analyze
    global _track_name_label, _track_progress_label, _track_status_label

    with ui.row().classes("w-full gap-2 items-center"):
        def on_listen_click():
            global _processing_stop
            # Do NOT hold _mode_lock across _start_listening()/_stop_listening() —
            # those functions internally acquire _mode_lock themselves (non-reentrant
            # threading.Lock), so holding it here would self-deadlock.
            if _listen_mode == 0:
                _start_listening()
            else:
                _stop_listening()

        can_listen = (_state.sp is not None and _state.spotify_device_id is not None
                      and _state.audio_capture_device_index is not None)

        if not _processing_stop:
            btn_text = "Stop Listening" if _listen_mode == 1 else "Start Listening"
            btn_color = "red" if _listen_mode == 1 else "green"
            btn_enabled = can_listen
        else:
            btn_text = "Stopping..."
            btn_color = "orange"
            btn_enabled = False
        _btn_listen = ui.button(btn_text, on_click=on_listen_click, color=btn_color).classes("text-sm")
        _btn_listen.set_enabled(btn_enabled)

        def on_analyze_click():
            # Do NOT hold _mode_lock across _start_analyzing()/_stop_analyzing() —
            # those functions internally acquire _mode_lock themselves (non-reentrant
            # threading.Lock), so holding it here would self-deadlock.
            if _analyze_mode == 0:
                started = _start_analyzing()
                if not started:
                    with _ui_pending_lock:
                        _ui_pending_queue.append({
                            "type": "notify",
                            "msg": "Analysis could not start — listen mode is not active.",
                            "color": "warning",
                        })
            else:
                _stop_analyzing()

        analyze_text = "Analyzing... Click to stop" if _analyze_mode == 1 else "Analyze"
        analyze_color = "orange" if _analyze_mode == 1 else "green"
        _btn_analyze = ui.button(analyze_text, on_click=on_analyze_click, color=analyze_color).classes("text-sm")
        _btn_analyze.set_enabled(_listen_mode == 1 and not _processing_stop)

        mode_text = []
        if _listen_mode == 1:
            mode_text.append("🎧 Listening")
        if _analyze_mode == 1:
            mode_text.append("🔍 Analyzing")
        mode_str = " | ".join(mode_text) if mode_text else "Idle"
        ui.label(mode_str).classes("text-xs text-gray-500 ml-2")

    if _listen_mode == 0:
        ui.label("Click \"Listen\" to start monitoring Spotify").classes("text-sm text-gray-400")
        return

    if _current_track is None:
        _track_name_label = ui.label("Waiting for playback...").classes("text-base text-gray-500")
        _track_progress_label = ui.label("")
        _track_status_label = ui.label("")
        return

    t = _current_track
    dur_ms = t.get("duration_ms", 0)
    dur_str = f"{dur_ms // 60000}:{(dur_ms // 1000) % 60:02d}" if dur_ms else "?"

    _track_name_label = ui.label(f"🎵 {t['name'][:60]} — {t['artist'][:40]}").classes("text-base font-semibold")
    ui.label(f"Album: {t.get('album', '?')[:50]}").classes("text-xs text-gray-500")
    ui.label(f"Duration: {dur_str}").classes("text-xs text-gray-500")
    _track_status_label = ui.label(_current_track_status).classes("text-sm text-green-600 dark:text-green-400 mt-1")

    elapsed = _current_track_elapsed
    pct = min(elapsed / max(dur_ms, 1) * 100, 100) if dur_ms else 0
    em, es = divmod(elapsed // 1000, 60)
    rm = max(0, dur_ms - elapsed) // 1000
    rem, res = divmod(rm, 60)
    _track_progress_label = ui.label(f"▶ {em}:{es:02d}  [{pct:.0f}%]  -{rem}:{res:02d}").classes("text-xs text-gray-400")
    ui.linear_progress(value=pct / 100).classes("w-full")


# ─── Description generator status row renderer ───────────────────────────────

def _render_desc_status():
    """Delegate to ``playlist_arranger.ui.desc_status.render_desc_status()``."""
    _ds.render_desc_status()


# ─── Play track from playlist table ───────────────────────────────────────────
async def _play_track(track, client=None):
    from playlist_arranger.sources.spotify_source import play_track_on_device
    ctx = client if client else contextlib.nullcontext()
    if not _state.sp or not _state.spotify_device_id:
        with ctx:
            ui.notify("Connect Spotify and select a device first", type="warning")
        return
    try:
        uri = f"spotify:track:{track['id']}"
        play_track_on_device(_state.sp, uri, _state.spotify_device_id)
        with ctx:
            ui.notify(f"Playing: {track['name']}", type="positive")
    except Exception as e:
        with ctx:
            ui.notify(f"Play failed: {e}", type="negative")


def _get_track_status(track: dict) -> str:
    """Delegates to state.get_track_status() (unified 7-priority check)."""
    return _state.get_track_status(track)


def _load_cached_playlist_tracks(playlist_id: str) -> list:
    """Delegate to ``playlist_arranger.sources.playlist_cache.load_cached_playlist_tracks()``."""
    return _pc.load_cached_playlist_tracks(playlist_id)


def _inject_desc_tooltip_css():
    """Delegate to ``playlist_arranger.ui.track_table.inject_desc_tooltip_css()``."""
    _tt.inject_desc_tooltip_css()


def build_spotify_section(set_page_cb):
    global _audio_device_select_ref, _audio_device_option_key_by_name
    # _page_client now accessed via _ph._page_client
    _ph._page_client = ui.context.client
    _inject_desc_tooltip_css()
    ui.label("Spotify Source").classes("text-2xl font-bold mb-2")

    with ui.row().classes("w-full gap-4 items-start"):
        with ui.column().classes("w-[35%]"):
            if _state.sp is not None and _state.spotify_user_id:
                ui.label(f"✓ Connected as {_state.spotify_user_id}").classes("text-sm text-green-600")
            else:
                ui.label("Not connected").classes("text-sm text-gray-500")

            async def do_connect():
                from playlist_arranger.sources.spotify_source import init_spotify as _init_spotify
                try:
                    result = await asyncio.to_thread(_init_spotify, None)
                    _state.sp, _state.spotify_user_id = result
                    logger.info("Spotify connected as: %s", _state.spotify_user_id)
                    logger.debug(
                        "DIAG [do_connect] set_page_cb id=%s, _state.sp=%s",
                        id(set_page_cb), id(_state.sp),
                    )
                    # Rebuild the current page in-place so the playlists list
                    # and "Connected as X" label appear immediately without
                    # requiring a page navigation away and back.
                    #
                    # IMPORTANT: the rebuild is deferred via ui.timer(0.0, ..., once=True)
                    # rather than called inline.  Calling render_right_panel()
                    # synchronously from within do_connect() (which is itself
                    # an on_click handler) causes a race:
                    #
                    # 1. _right_panel.clear() marks old children for removal
                    #    on the Python side, but NiceGUI defers the actual
                    #    browser-DOM removal to the next event-loop tick.
                    # 2. build_spotify_section() then creates a NEW button
                    #    inside the same container BEFORE the old button's
                    #    DOM element has been removed.
                    # 3. Result: TWO button elements co-exist in the browser
                    #    DOM (the old one pending removal + the new one),
                    #    each with its own on_click handler.  Clicks fire on
                    #    BOTH, doubling log output on the 2nd connect and
                    #    tripling on the 3rd.
                    #
                    # Deferring lets the current event-handler fully unwind
                    # and the old DOM subtree be garbage-collected before
                    # the rebuild creates a clean new button.
                    def _deferred_rebuild():
                        # Deferred import avoids circular import at module level:
                        #   main.py → playlist_source.py (build_spotify_section)
                        #   playlist_source.py → main.py (render_right_panel)
                        from playlist_arranger.main import render_right_panel
                        render_right_panel()

                    ui.timer(0.0, _deferred_rebuild, once=True)
                except Exception as e:
                    logger.exception("Spotify connect failed")
                    ui.notify(f"Spotify connect failed: {e}", type="negative")

            with ui.row().classes("w-full items-center gap-2"):
                ui.button("Connect to Spotify", on_click=do_connect).classes("text-sm")
                global _api_counter_label
                _api_counter_label = ui.label("🔄 0 API calls").classes("text-xs text-gray-400")

            def _refresh_spotify_devices():
                if not _state.sp:
                    ui.notify("Connect Spotify first", type="warning")
                    return
                _do_refresh()

            def _do_refresh(retry_delay: float = 0.0):
                """Core device refresh logic with optional retry on 401."""
                import time as _time
                if retry_delay > 0:
                    _time.sleep(retry_delay)
                try:
                    logger.info("Refreshing Spotify devices...")
                    devs = _state.sp.devices().get("devices", [])
                    for d in devs:
                        logger.info(
                            "Spotify device '%s' (id=%s): is_active=%s, is_restricted=%s",
                            d.get("name"), d.get("id"), d.get("is_active"), d.get("is_restricted"),
                        )
                    logger.info("Found %d Spotify devices", len(devs))
                    opts = {
                        d["id"]: (d["name"] + " (restricted — no remote control)")
                        if d.get("is_restricted") else d["name"]
                        for d in devs
                    }
                    device_select.set_options(opts)
                    if _state.spotify_device_id is not None:
                        did = str(_state.spotify_device_id)
                        if did in opts:
                            device_select.set_value(did)
                        else:
                            _state.spotify_device_id = None
                    ui.notify(f"Devices refreshed — found {len(devs)}", type="positive")
                except Exception as e:
                    err_msg = str(e)
                    if "401" in err_msg or "unauthorized" in err_msg.lower():
                        if retry_delay == 0:
                            # Token not yet ready at app startup — retry once after 2s
                            logger.warning(
                                "Spotify token not ready for devices() call (401) — retrying in 2s"
                            )
                            _do_refresh(retry_delay=2.0)
                        else:
                            logger.warning(
                                "Spotify devices() still failing after retry (401) — skipping"
                            )
                            ui.notify("Device list unavailable — try refreshing manually", type="warning")
                    else:
                        logger.exception("Failed to list Spotify devices")
                        ui.notify(f"Failed to refresh devices: {e}", type="negative")

            with ui.row().classes("w-full gap-1 items-center"):
                device_select = ui.select(label="Spotify Device", options={}, with_input=True).classes("flex-grow")

                def on_device_change(e):
                    _state.spotify_device_id = device_select.value

                device_select.on("update:model-value", on_device_change)
                ui.button(icon="refresh", on_click=_refresh_spotify_devices).props("flat round dense size=sm").tooltip("Refresh devices")

                # Auto-populate device list if already connected (normal page
                # load when sp was set from a previous session, or the
                # deferred rebuild after do_connect() sets _state.sp).
                if _state.sp is not None:
                    _do_refresh()

        with ui.column().classes("w-[60%]"):
            from playlist_arranger.audio.capture import list_loopback_devices, start_audio_capture, stop_capture

            devices = list_loopback_devices()
            audio_device_options = {}
            for d in devices:
                label = f"[{'LOOP' if d['loopback'] else 'IN'}] {d['name'][:50]} ({d['channels']}ch @ {d['sr']}Hz)"
                audio_device_options[str(d["index"])] = label
            _audio_device_option_key_by_name = {
                d["name"]: str(d["index"]) for d in devices
            }

            s = _state.get_settings()
            persisted_device_name = app.storage.general.get("audio_capture_device_name")
            # Resolve the saved capture device by NAME first (indices shift when
            # devices are plugged/unplugged), then by index.  Warn only when both
            # lookups fail.
            default_audio_idx, _device_warning = _resolve_saved_capture_device_index(
                devices, persisted_device_name, s.selected_audio_device_index,
            )
            if _device_warning:
                logger.warning(_device_warning)
            if default_audio_idx is not None and default_audio_idx not in audio_device_options:
                default_audio_idx = None
            default_dev = (
                next((d for d in devices if str(d["index"]) == default_audio_idx), None)
                if default_audio_idx is not None else None
            )

            with ui.row().classes("w-full items-start gap-2 mb-2"):
                # Defensive: only pass value= if it's a valid option key
                _valid_value = default_audio_idx if default_audio_idx in audio_device_options else None
                audio_device_select = ui.select(label="Audio Capture Device", options=audio_device_options,
                                                value=_valid_value).classes("flex-grow")
                _audio_device_select_ref = audio_device_select
                if _valid_value is None and default_audio_idx is not None:
                    ui.label("⚠ Audio device changed — please reselect").classes("text-xs text-orange-500 ml-2")

                def _on_detect_capture_device():
                    """Probe every loopback device while Spotify plays, select the loudest."""
                    if not _state.sp:
                        ui.notify("Connect Spotify first", type="warning")
                        return
                    if not _state.spotify_device_id:
                        ui.notify("Select a Spotify device first", type="warning")
                        return
                    if not _state.sp.current_playback():
                        ui.notify("Start playback in Spotify, then detect the capture device",
                                  type="warning")
                        return
                    best = _detect_capture_device()
                    if best is None:
                        ui.notify("No loopback device carried a signal — is Spotify playing?",
                                  type="warning")
                        return
                    idx, dev_name, rms_db = best
                    app.storage.general["audio_capture_device_name"] = dev_name
                    if _state.stream:
                        stop_capture(_state.pa, _state.stream)
                        _state.pa = None
                        _state.stream = None
                    _state.audio_capture_device_index = idx
                    _state.audio_capture_device_name = dev_name
                    _state.pa, _state.stream, started_name = start_audio_capture(
                        idx, device_name=dev_name,
                    )
                    if _state.stream is None:
                        _state.pa = None
                        _state.audio_capture_device_index = None
                        _state.audio_capture_device_name = None
                        logger.error(
                            "Detect capture device: could not open selected device index=%s name=%r",
                            idx, dev_name,
                        )
                        ui.notify(f"Could not open '{dev_name}'", type="negative")
                        return
                    actual_idx, _actual_name = _sync_capture_state_from_module(idx, dev_name)
                    audio_device_select.set_value(str(actual_idx))
                    ui.notify(f"Capture device: '{started_name}' (measured {rms_db:.1f} dB)",
                              type="positive")

                ui.button(icon="graphic_eq", on_click=_on_detect_capture_device).props(
                    "flat round dense size=sm"
                ).tooltip("Detect capture device (probes every loopback while Spotify plays)")

                with ui.row().classes("flex-shrink-0 gap-2 items-start"):
                    ui.html(f'''
                        <canvas id="{_viz._viz_canvas_id}" width="120" height="60"
                                style="width:120px;height:60px;display:block;border-radius:4px;background:#FFFFFF;border:1px solid #E0E0E0;"></canvas>
                    ''')

                    with ui.column().classes("gap-0"):
                        _viz._viz_sr_label = ui.label("SR: — Hz").classes("text-xs font-mono text-gray-500 w-24")
                        _viz._viz_rms_label = ui.label("RMS: — dB").classes("text-xs font-mono text-gray-500 w-24")
                        _viz._viz_peak_label = ui.label("Pk: — dB").classes("text-xs font-mono text-gray-500 w-24")

            def on_audio_device_change(e):
                raw_val = audio_device_select.value
                if raw_val is not None:
                    idx = int(raw_val)
                    selected_dev = next((d for d in devices if d["index"] == idx), None)
                    sel_name = selected_dev.get("name") if selected_dev else None
                    _state.audio_capture_device_index = idx
                    _state.audio_capture_device_name = sel_name
                    if sel_name:
                        app.storage.general["audio_capture_device_name"] = sel_name
                    if _state.stream:
                        stop_capture(_state.pa, _state.stream)
                        _state.pa = None
                        _state.stream = None
                    _state.pa, _state.stream, dev_name = start_audio_capture(
                        idx, device_name=sel_name,
                    )
                    if _state.stream is None:
                        _state.pa = None
                        _state.audio_capture_device_index = None
                        _state.audio_capture_device_name = None
                        logger.error(
                            "Audio capture: failed to open device index=%s name=%r",
                            idx, sel_name,
                        )
                        ui.notify("Could not open the selected capture device", type="negative")
                    else:
                        actual_idx, _actual_name = _sync_capture_state_from_module(idx, sel_name)
                        logger.info("Audio capture started on: %s (index=%s)", dev_name, actual_idx)

            audio_device_select.on("update:model-value", on_audio_device_change)

            if default_audio_idx is not None and not _state.stream:
                _idx = int(default_audio_idx)
                _sel_name = default_dev.get("name") if default_dev else None
                _state.audio_capture_device_index = _idx
                _state.audio_capture_device_name = _sel_name
                _state.pa, _state.stream, dev_name = start_audio_capture(
                    _idx, device_name=_sel_name,
                )
                if _state.stream is None:
                    logger.error(
                        "Audio capture: failed to open saved device index=%s name=%r",
                        _idx, _sel_name,
                    )
                    _state.pa = None
                    _state.audio_capture_device_index = None
                    _state.audio_capture_device_name = None
                else:
                    _sync_capture_state_from_module(_idx, _sel_name)
                    logger.info("Audio capture started on: %s", dev_name)
            elif default_audio_idx is not None and default_dev is not None:
                # Stream already open from an earlier build — keep the state in
                # sync with what the dropdown displays; _ensure_batch_capture_stream
                # reopens it if the device differs.
                _state.audio_capture_device_index = int(default_audio_idx)
                _state.audio_capture_device_name = default_dev.get("name")

            _build_now_playing_card()

    if _state.sp is not None and _state.spotify_user_id:
        _render_playlists(set_page_cb)


_render_playlists_set_page_cb = None

# ─── Description generator status row ─────────────────────────────────────────
_desc_status_container = None

# ─── Queue for Analysis section ──────────────────────────────────────────────
_queue_table_ref = None
_queue_rows_cache = []
_queue_now_playing_row_keys = {}  # track→idx for now-playing highlight (analyze mode, not batch)
_queue_container = None
_queue_expansion_ref = None
_queue_label_ref = None

def _persist_queue():
    _aq.persist_queue()


def _rebuild_queue_ui():
    global _queue_table_ref, _queue_rows_cache, _queue_container
    _aq.rebuild_queue_ui()
    _queue_table_ref = _aq._queue_table_ref
    _queue_rows_cache = _aq._queue_rows_cache
    _refresh_batch_btn_enabled()


def _add_selected_to_queue(pl_id: str, tracks: list):
    _aq.add_selected_to_queue(pl_id, tracks)

def _update_queue_label():
    _aq.update_queue_label()


def _render_queue_table():
    global _queue_table_ref, _queue_rows_cache
    _aq.render_queue_table()
    _queue_table_ref = _aq._queue_table_ref
    _queue_rows_cache = _aq._queue_rows_cache


# ─── Batch analysis helpers ──────────────────────────────────────────────────
def _is_actively_playing_on_device(device_id: str | None) -> bool:
    """Check Spotify API for active playback on a specific device.

    Returns True only if: response is not None, is_playing is True,
    AND device.id matches the given device_id.
    """
    if not _state.sp or not device_id:
        return False
    try:
        cp = _state.sp.current_playback()
    except Exception:
        logger.debug("_is_actively_playing_on_device: current_playback() call failed — assuming not playing")
        return False
    if cp is None:
        return False
    if not cp.get("is_playing"):
        return False
    cp_device = cp.get("device") or {}
    return cp_device.get("id") == device_id


def _safe_pause_active_playback():
    """Pause playback only if Spotify reports active playback on the selected device.

    Reads current_playback() first (GET /me/player) to check is_playing + device match.
    Skips the pause_playback() PUT entirely if nothing is actively playing, avoiding
    doomed-to-fail 403 responses.
    """
    if not _state.sp or not _state.spotify_device_id:
        return
    if _is_actively_playing_on_device(_state.spotify_device_id):
        try:
            _state.sp.pause_playback(device_id=_state.spotify_device_id)
            logger.debug("Paused active playback on device %s", _short_id(_state.spotify_device_id))
        except Exception as e:
            err_msg = str(e)
            if "403" in err_msg:
                logger.debug("Pause playback failed with 403 (race condition, playback likely stopped between GET and PUT)")
            else:
                logger.info("Could not pause playback: %s", err_msg)
    else:
        logger.debug("No active playback on device %s — skipping pause",
                     _short_id(_state.spotify_device_id))
# ---- Wire batch_analyzer's dependency injection (Step 2) ----


_ba.configure(
    stop_analyzing_fn=_stop_analyzing,
    stop_listening_fn=_stop_listening,
    safe_pause_playback_fn=_safe_pause_active_playback,
    rebuild_queue_ui_fn=_rebuild_queue_ui,
    ui_pending_lock=_ui_pending_lock,
    ui_pending_queue=_ui_pending_queue,
)



def _stop_batch_analysis():
    """Delegate to batch_analyzer._stop_batch_analysis() (moved there)."""
    _ba._stop_batch_analysis()


def _batch_advance_to_next(expected_track_id: str | None = None):
    """Delegate to batch_analyzer._batch_advance_to_next() (moved there)."""
    _ba._batch_advance_to_next(expected_track_id)


def _on_start_batch():
    """Start batch analysis: start listen+analyze, play first track from live queue."""

    if not _state.analysis_queue:
        ui.notify("Queue is empty — add tracks first", type="warning")
        return

    if not _state.sp or not _state.spotify_device_id:
        ui.notify("Connect Spotify and select a device first", type="warning")
        return

    # Preflight: ensure an open capture stream on the SELECTED device (reopening
    # by device name if the stream is missing, dead, or bound to a different
    # device than the dropdown shows).  Without this every track would be
    # rejected for low signal from the wrong endpoint.
    if not _ensure_batch_capture_stream():
        logger.warning(
            "Batch: no usable audio capture device (index=%r, name=%r, stream=%r) — not starting",
            _state.audio_capture_device_index,
            _state.audio_capture_device_name,
            _state.stream,
        )
        ui.notify(
            "No audio capture device is open — select the loopback device of the "
            "Spotify output before starting batch analysis.",
            type="warning",
        )
        return

    # Preflight: programmatic playback requires a Premium account and a device
    # that accepts remote control (a restricted device is a common 403 source).
    # After the February 2026 Web API changes GET /me no longer returns
    # ``product``, so this is normally None and the preflight is skipped — a
    # non-Premium account is then surfaced as 403 PREMIUM_REQUIRED.
    if getattr(_state, "spotify_product", None) is not None and _state.spotify_product != "premium":
        ui.notify("Spotify Premium is required for programmatic playback.", type="warning")
        return

    if _state.sp and _state.spotify_device_id:
        from playlist_arranger.sources.spotify_source import check_device

        ok, reason = check_device(_state.sp, _state.spotify_device_id)
        if not ok:
            ui.notify(reason, type="warning")
            return

    # Baseline playback snapshot for comparison with post-command snapshots.
    try:
        from playlist_arranger.sources.spotify_source import playback_snapshot

        baseline = playback_snapshot(_state.sp)
        logger.info("Batch start: baseline playback snapshot=%r", baseline)
    except Exception:
        logger.exception("Batch start: failed to take baseline playback snapshot")

    with _ba._batch_lock:
        _ba._batch_processing = True
        # Fresh per-batch bookkeeping: attempted ids, failure reasons, streaks.
        _ba._batch_attempted_ids.clear()
        _ba._batch_failed_ids.clear()
        _ba._batch_low_signal_streak = 0
        _ba._batch_confirmed_at = 0.0
        if _ba._batch_btn is not None:
            _ba._batch_btn.set_text("Stop Batch Analysis")
            _ba._batch_btn.props('color=red')
    _state.clear_analysis_failed()

    _safe_pause_active_playback()

    _start_listening()
    started = _start_analyzing()
    if not started:
        logger.warning("Batch: analyze mode failed to start — listen mode is not active")
        with _ui_pending_lock:
            _ui_pending_queue.append({
                "type": "notify",
                "msg": "Analysis could not start — listen mode is not active.",
                "color": "warning",
            })
    _batch_advance_to_next()
    # Verify the capture device really carries Spotify's output (~5 s) before
    # letting the whole queue run through a silent loopback.  Runs on a daemon
    # thread so the UI thread is never blocked; a silent device stops the batch
    # via the pending-queue drain and leaves the queue untouched.
    _start_capture_signal_check()
    logger.info("Batch analysis started — %d tracks in queue", len(_state.analysis_queue))


def _refresh_batch_btn_enabled():
    """Re-evaluate the batch button enabled state based on current conditions.

    Called:
      - explicitly at the end of _rebuild_queue_ui() — single source of truth
        after every queue modification (add, remove, clear, analysis-complete)
      - by _render_queue_controls() right after button creation
      - periodically (1 s timer) to react to device-selection changes without
        a full UI rebuild
    """
    if _ba._batch_btn is None:
        return
    try:
        can_batch = len(_state.analysis_queue) > 0 and _state.spotify_device_id is not None
        _ba._batch_btn.set_enabled(can_batch or _ba._batch_processing)
    except Exception:
        logger.exception("_refresh_batch_btn_enabled() failed — batch_btn may be stale")


def _render_queue_controls():
    with ui.row().classes("w-full gap-2 mb-2"):
        _ba._batch_btn = ui.button(
            "Start Batch Analysis" if not _ba._batch_processing else "Stop Batch Analysis",
            on_click=lambda: _stop_batch_analysis() if _ba._batch_processing else _on_start_batch(),
            color="red" if _ba._batch_processing else "green",
        ).classes("text-sm")
        _refresh_batch_btn_enabled()
        # Periodically refresh the button enabled state so it reacts to
        # device selection / queue restore without requiring a full UI rebuild.
        ui.timer(1.0, _refresh_batch_btn_enabled)

        def _on_remove_selected():
            # _queue_table_ref now accessed via _aq module
            if _aq._queue_table_ref is None:
                return
            selected = list(_aq._queue_table_ref.selected) if hasattr(_aq._queue_table_ref, 'selected') else []
            if not selected:
                return
            to_remove = sorted((r["idx"] for r in selected), reverse=True)
            for idx in to_remove:
                i = idx - 1
                if 0 <= i < len(_state.analysis_queue):
                    with _state.analysis_queue_lock:
                        del _state.analysis_queue[i]
            _persist_queue()
            _update_queue_label()
            ui.notify(f"Removed {len(to_remove)} track(s) from queue", type="positive")
            _rebuild_queue_ui()

        def _refresh_remove_btn():
            nonlocal remove_btn
            if _aq._queue_table_ref is not None:
                selected = list(_aq._queue_table_ref.selected) if hasattr(_aq._queue_table_ref, 'selected') else []
                remove_btn.set_enabled(len(selected) > 0)

        remove_btn = ui.button("Remove Selected Tracks from Queue", on_click=_on_remove_selected, color="orange").classes("text-sm")
        remove_btn.set_enabled(False)
        ui.timer(0.5, _refresh_remove_btn)

        def _on_remove_all():
            with _state.analysis_queue_lock:
                _state.analysis_queue.clear()
            _persist_queue()
            _update_queue_label()
            ui.notify("Queue cleared", type="positive")
            _rebuild_queue_ui()

        ui.button("Remove All Tracks from Queue", on_click=_on_remove_all, color="red").classes("text-sm").set_enabled(len(_state.analysis_queue) > 0)

    # ── Description generation buttons (queue table) ─────────────────────────
    with ui.row().classes("w-full gap-2 mt-1"):
        def _desc_gen_queue_selected():
            if _aq._queue_table_ref is None:
                return
            selected = list(_aq._queue_table_ref.selected) if hasattr(_aq._queue_table_ref, 'selected') else []
            if not selected:
                ui.notify("No tracks selected", type="warning")
                return
            track_ids = [r["track_id"] for r in selected if r.get("track_id")]
            n = _desc_gen.desc_queue_add_many(track_ids)
            if n > 0:
                ui.notify(f"Added {n} tracks to description queue", type="positive")
            else:
                ui.notify("All selected tracks are already in the description queue", type="info")

        desc_q_sel_btn = ui.button(
            "Generate new descriptions for selected tracks",
            on_click=_desc_gen_queue_selected,
            color="blue",
        ).classes("text-sm")
        desc_q_sel_btn.set_enabled(False)

        def _refresh_desc_q_sel_btn():
            if _aq._queue_table_ref is not None:
                selected = list(_aq._queue_table_ref.selected) if hasattr(_aq._queue_table_ref, 'selected') else []
                desc_q_sel_btn.set_enabled(len(selected) > 0)
        ui.timer(0.5, _refresh_desc_q_sel_btn)

        def _desc_gen_queue_all():
            track_ids = [
                t.get("id", "")
                for t in _state.analysis_queue
                if isinstance(t, dict) and t.get("id")
            ]
            n = _desc_gen.desc_queue_add_many(track_ids)
            if n > 0:
                ui.notify(f"Added {n} tracks to description queue", type="positive")
            else:
                ui.notify("All tracks are already in the description queue", type="info")

        desc_q_all_btn = ui.button(
            "Generate new descriptions for all tracks",
            on_click=_desc_gen_queue_all,
            color="blue",
        ).classes("text-sm")
        desc_q_all_btn.set_enabled(len(_state.analysis_queue) > 0)


def _render_analysis_queue():
    global _queue_expansion_ref, _queue_label_ref, _queue_container
    _aq.render_analysis_queue()
    _queue_expansion_ref = _aq._queue_expansion_ref
    _queue_label_ref = _aq._queue_label_ref
    _queue_container = _aq._queue_container


def _render_playlists(set_page_cb):
    global _render_playlists_set_page_cb
    _render_playlists_set_page_cb = set_page_cb
    ui.separator()

    _render_analysis_queue()

    ui.label("Your Playlists").classes("text-lg font-bold mb-2")

    from playlist_arranger.sources.spotify_source import get_own_playlists
    pls = get_own_playlists(_state.sp, _state.spotify_user_id)

    for pl in pls:
        pl_id = pl["id"]
        pl_name = pl["name"]
        total = pl.get("tracks", {}).get("total")
        label = f"{pl_name}" + (f" ({total} tracks)" if total is not None else "")

        with ui.expansion(label, value=pl_id == _state.current_playlist_id).classes("w-full") as exp:
            exp.props(f'header-class="text-lg font-semibold" data-pl-id="{pl_id}"')
            content_col = ui.column().classes("w-full")
            _ph._playlist_expansions[pl_id] = (exp, content_col)

            async def on_expand(e, pid=pl_id, pn=pl_name, col=content_col):
                if not e.args:
                    return
                col.clear()
                with col:
                    ui.spinner(size="sm")
                try:
                    tracks = await asyncio.to_thread(_load_cached_playlist_tracks, pid)
                    _state.current_playlist_id = pid
                    _state.current_playlist_name = pn
                    _state.current_playlist_source = "spotify"
                    _state.current_tracks[:] = tracks
                    col.clear()
                    with col:
                        _show_track_compact_table(tracks, pid, pn, set_page_cb)
                except Exception as exc:
                    col.clear()
                    with col:
                        ui.label(f"Error: {exc}").classes("text-red-500 text-sm")

            exp.on("update:model-value", on_expand)

            if pl_id == _state.current_playlist_id and _state.current_tracks:
                with content_col:
                    _show_track_compact_table(_state.current_tracks, pl_id, pl_name, set_page_cb)


def _get_selected_rows(pl_id: str):
    """Delegate to ``playlist_arranger.ui.track_table.get_selected_rows()``."""
    return _tt.get_selected_rows(pl_id)


def _show_track_compact_table(tracks, pl_id, pl_name, set_page_cb):
    """Delegate to ``playlist_arranger.ui.track_table.show_track_compact_table()``."""
    _tt.show_track_compact_table(tracks, pl_id, pl_name, set_page_cb)


def _run_spotify_analysis(tracks):
    pl_id = _state.current_playlist_id
    pl_name = _state.current_playlist_name

    def bg_task():
        try:
            from playlist_arranger.analysis.session import AnalysisSession
            to_analyze = [t for t in tracks if _get_track_status(t) != _state.STATUS_OK]
            if not to_analyze:
                return
            session = AnalysisSession(sp=_state.sp, tracks=to_analyze, playlist_name=pl_name,
                                      playlist_uri=f"spotify:playlist:{pl_id}",
                                      spotify_device_id=_state.spotify_device_id,
                                      progress_cb=lambda msg: logger.info(msg))
            session.run()
        except Exception:
            logger.exception("Analysis failed")

    threading.Thread(target=bg_task, daemon=True).start()


def _recover_from_backup(pl_id, set_page_cb):
    from playlist_arranger.cache.store import load_backup as _load_backup
    bk_data = _load_backup(pl_id)
    if not bk_data or not bk_data.get("tracks"):
        ui.notify("Backup empty or not found", type="warning")
        return
    descs = []
    for t in bk_data["tracks"]:
        tid = t.get("id") or t.get("track_id", "")
        descs.append({"track_id": tid, "name": t.get("name", "?"), "artist": t.get("artist", "?"),
                      "album": t.get("album", "?"), "description": "", "playlist": _state.current_playlist_name,
                      "bpm": 0, "key": "", "camelot": "", "loudness_db": 0, "dynamic_range": 0,
                      "harm_ratio": 0, "flatness": 0, "bass_pct": 0, "mid_pct": 0, "high_pct": 0,
                      "onset_str": 0, "duration_ms": 0})
    for d in descs:
        entry = _db.get_track(d["track_id"])
        if entry:
            f = entry.get("features") or {}
            d.update({"bpm": round(f.get("bpm", 0), 1), "key": f"{f.get('chroma_key', '')} {f.get('mode', '')}".strip(),
                      "camelot": f.get("camelot", ""), "loudness_db": round(f.get("rms_db", 0), 1),
                      "dynamic_range": round(f.get("dynamic_range", 0), 1), "harm_ratio": round(f.get("harm_ratio", 0), 2),
                      "flatness": round(f.get("flatness", 0), 3), "bass_pct": round(f.get("bass", 0) * 100, 1),
                      "mid_pct": round(f.get("mid", 0) * 100, 1), "high_pct": round(f.get("high", 0) * 100, 1),
                      "onset_str": round(f.get("onset_str", 0), 2), "duration_ms": entry.get("duration_ms", 0)})
    _state.current_descs[:] = descs
    ui.notify(f"Recovered {len(descs)} tracks from backup", type="positive")
    set_page_cb("anchors")


def build_local_section(set_page_cb):
    """Delegate to ``playlist_arranger.ui.local_section.build_local_section()``."""
    _ls.build_local_section(set_page_cb)
# ---- Wire playlist_highlight dependency injection (circular-import avoidance) ----
# Must come after all referenced functions are defined.
_ph.configure(
    load_cached_playlist_tracks=_load_cached_playlist_tracks,
    show_track_compact_table=_tt.show_track_compact_table,
    render_playlists_set_page_cb=_render_playlists_set_page_cb,
    ui_context_lock=_ui_context_lock,
)

# ---- Wire track_table dependency injection ----
_tt.configure(
    state_module=_state,
    db_module=_db,
    ph_module=_ph,
    desc_gen_module=_desc_gen,
    get_desc_age_info_fn=get_desc_age_info,
    get_track_status_fn=_get_track_status,
    play_track_fn=_play_track,
    add_selected_to_queue_fn=_add_selected_to_queue,
    persist_queue_fn=_persist_queue,
    update_queue_label_fn=_update_queue_label,
    rebuild_queue_ui_fn=_rebuild_queue_ui,
    recover_from_backup_fn=_recover_from_backup,
    backup_exists_fn=_backup_exists,
    show_desc_dialog_fn=show_desc_dialog,
)

# ---- Wire analysis_queue dependency injection ----
_aq.configure(
    state_module=_state,
    db_module=_db,
    desc_gen_module=_desc_gen,
    ph_module=_ph,
    get_desc_age_info_fn=get_desc_age_info,
    get_track_status_fn=_get_track_status,
    play_track_fn=_play_track,
    desc_icon_click_fn=_tt.on_desc_icon_click,
    render_queue_controls_fn=_render_queue_controls,
)

# ---- Wire extracted modules (playlist_cache, desc_status, local_section) ----
from playlist_arranger.sources.spotify_source import get_playlist_tracks as _get_playlist_tracks_fn
_pc.configure(state_module=_state, get_playlist_tracks_fn=_get_playlist_tracks_fn)
_ds.configure(desc_gen_module=_desc_gen)
_ls.configure(state_module=_state, show_track_compact_table_fn=_tt.show_track_compact_table)
