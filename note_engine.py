import queue
# note_engine.py
# Chunked recording with adaptive silence detection for Note mode
import contextlib
import os
import shutil
import threading
import time
import wave
import numpy as np
import sounddevice as sd
from recorder import open_input_stream, close_input_stream
from typing import Optional, Callable, List
from pathlib import Path


def list_input_sources():
    """Physical capture endpoints for the Note source picker (no loopback
    duplicates). Returns [{"id": str, "name": str}]; [] when soundcard is
    missing, so the tab degrades to the system default microphone."""
    try:
        import soundcard as sc
        mics = sc.all_microphones(include_loopback=False)
    except Exception:
        return []
    out = []
    seen = {}
    for m in mics:
        try:
            mid = str(m.id)
            name = str(m.name)
        except Exception:
            continue
        if not mid:
            continue
        n = seen.get(name, 0) + 1
        seen[name] = n
        if n > 1:
            name = f"{name} ({n})"
        out.append({"id": mid, "name": name})
    return out


class NoteRecorder:
    """Records audio and cuts at natural pauses between 40-80 seconds."""

    MIN_CHUNK_SEC = 40.0
    MAX_CHUNK_SEC = 80.0
    SILENCE_AT_MIN = 1.8   # silence needed at 40s mark
    SILENCE_AT_MAX = 0.4   # silence needed at 80s mark
    FRAME_MS = 30
    RMS_THRESHOLD = 0.008  # below this = silence
    # Mic-health watchdog thresholds (read by the GUI timer tick).
    HEALTH_RMS_FLOOR = 0.001  # at/above this counts as "real input"
    DEAD_AFTER_SEC = 5.0  # no callback frames at all -> stream dead
    SILENT_AFTER_SEC = 10.0  # callbacks flow but digital-zero -> suspicious

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._recording = False
        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()
        self._chunk_lock = threading.Lock()

        # Audio source selection (Note tab). Empty mic id = system default
        # microphone, "__none__" = no microphone (desktop audio only).
        self._src_mic_id = ""
        self._src_desktop = False
        # soundcard capture thread (used when a specific mic or desktop
        # loopback is selected; the plain default-mic path stays on
        # sounddevice, which needs no COM init and is battle-tested).
        self._sc_thread: Optional[threading.Thread] = None
        self._sc_stop = threading.Event()
        self._sc_error: Optional[str] = None

        # Audio buffer for current chunk
        self._frames: List[np.ndarray] = []
        self._chunk_start_time: float = 0.0

        # Silence detection
        self._silence_start: Optional[float] = None
        self._current_elapsed: float = 0.0

        # Mic-health timestamps (plain attributes, no locks: single-float
        # stores are atomic enough, and the GUI only reads them ~1/sec).
        self._last_cb_time: float = 0.0
        self._last_sound_time: float = 0.0

        # Callbacks
        self._on_chunk_ready: Optional[Callable[[np.ndarray, int], None]] = None
        self._on_level: Optional[Callable[[float], None]] = None
        self._on_status: Optional[Callable[[str], None]] = None
        self._chunk_index: int = 0

        # Full-session archive (parallel WAV for later MP3 export). Written
        # incrementally so RAM never holds the whole session; transcription
        # reads only the chunk copies and is unaffected by any of this.
        # The audio callback only queues frames: disk writes happen on a
        # dedicated writer thread, so a slow disk can never stall the mic.
        self._wav = None
        self._wav_lock = threading.Lock()
        self._wav_q: Optional[queue.Queue] = None
        self._wav_thread: Optional[threading.Thread] = None
        self._wav_stop: Optional[threading.Event] = None
        self._wav_dropped = 0
        self._stream_status = ""
        self.session_wav: Optional[str] = None

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def chunk_count(self) -> int:
        return self._chunk_index

    def set_callbacks(self, on_chunk_ready=None, on_level=None, on_status=None):
        self._on_chunk_ready = on_chunk_ready
        self._on_level = on_level
        self._on_status = on_status

    def set_source(self, mic_id: str = "", desktop: bool = False):
        """Choose what to capture. mic_id "" = system default microphone,
        "__none__" = no microphone, a number = sounddevice input index,
        anything else = a soundcard endpoint id (legacy form).
        desktop=True mixes in the default speaker's WASAPI loopback
        (system sound)."""
        self._src_mic_id = str(mic_id or "")
        self._src_desktop = bool(desktop)

    def _sd_device(self):
        """The sounddevice input index encoded in the source, or None."""
        mid = self._src_mic_id
        if mid and mid.isdigit():
            try:
                return int(mid)
            except Exception:
                return None
        return None

    def _uses_soundcard(self) -> bool:
        """The soundcard path is needed for desktop audio and for legacy
        endpoint ids; a numeric index goes straight to sounddevice."""
        if self._src_desktop:
            return True
        if self._sd_device() is not None:
            return False
        return self._src_mic_id not in ("", "__none__")

    def _has_any_source(self) -> bool:
        return self._src_desktop or self._src_mic_id != "__none__"

    def _required_silence(self, elapsed_sec: float) -> float:
        """Adaptive silence threshold: longer silence needed early, shorter later."""
        if elapsed_sec <= self.MIN_CHUNK_SEC:
            return self.SILENCE_AT_MIN
        if elapsed_sec >= self.MAX_CHUNK_SEC:
            return self.SILENCE_AT_MAX
        t = (elapsed_sec - self.MIN_CHUNK_SEC) / (self.MAX_CHUNK_SEC - self.MIN_CHUNK_SEC)
        return self.SILENCE_AT_MIN - t * (self.SILENCE_AT_MIN - self.SILENCE_AT_MAX)

    def _audio_callback(self, indata, frames, time_info, status):
        # Runs on the sounddevice audio thread: never invoke callbacks while
        # holding the lock (a slow/blocked callback would stall the stream
        # and drop live audio). Snapshot what the callback needs, release,
        # then call out.
        try:
            if status:
                # Input overflow etc. - keep the last message for diagnostics
                # instead of silently discarding it.
                self._stream_status = str(status)
            self._process_block(indata)
        except Exception:
            pass

    def _process_block(self, indata):
        """Shared chunking/silence/level logic for both capture paths
        (sounddevice callback and the soundcard worker thread)."""
        should_cut = False
        level = None
        with self._lock:
            if not self._recording:
                return
            self._frames.append(indata.copy())

            f = indata.astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(f ** 2)))
            level = min(1.0, rms * 5.0)

            now = time.monotonic()
            elapsed = now - self._chunk_start_time
            self._last_cb_time = now
            if rms > self.HEALTH_RMS_FLOOR:
                self._last_sound_time = now

            if rms < self.RMS_THRESHOLD:
                if self._silence_start is None:
                    self._silence_start = now
                else:
                    silence_dur = now - self._silence_start
                    required = self._required_silence(elapsed)
                    if elapsed >= self.MIN_CHUNK_SEC and silence_dur >= required:
                        should_cut = True
                    elif elapsed >= self.MAX_CHUNK_SEC:
                        should_cut = True
            else:
                self._silence_start = None

            if elapsed >= self.MAX_CHUNK_SEC + 2.0:
                should_cut = True

        if level is not None:
            try:
                cb = self._on_level
            except Exception:
                cb = None
            if cb:
                try:
                    cb(level)
                except Exception:
                    pass
        if should_cut:
            self._cut_chunk()

    def _start_soundcard(self):
        """Open the selected source(s) via soundcard and wait until the
        worker thread has them running, so failures surface on RECORD."""
        if not self._has_any_source():
            raise RuntimeError("select a microphone or enable desktop audio")
        self._sc_error = None
        self._sc_stop = threading.Event()
        ready = threading.Event()
        t = threading.Thread(target=self._sc_capture_loop,
                             args=(ready,),
                             daemon=True, name="note-sc-capture")
        self._sc_thread = t
        t.start()
        try:
            started = ready.wait(6.0)
        except Exception:
            started = False
        if not started:
            self._sc_stop.set()
            self._sc_thread = None
            raise RuntimeError("audio source did not start (timed out)")
        if self._sc_error:
            self._sc_stop.set()
            self._sc_thread = None
            raise RuntimeError(self._sc_error)

    def _sc_capture_loop(self, ready):
        """Worker: soundcard capture for a specific mic and/or WASAPI
        loopback. soundcard needs COM on this thread (0x800401f0)."""
        ctypes = None
        com = False
        try:
            try:
                import ctypes as _ctypes
                ctypes = _ctypes
                ctypes.windll.ole32.CoInitializeEx(None, 0x2)
                com = True
            except Exception:
                pass
            try:
                import soundcard as sc
                mic = None
                spk = None
                if self._src_mic_id != "__none__":
                    if self._src_mic_id and self._sd_device() is None:
                        mic = sc.get_microphone(self._src_mic_id)
                    else:
                        mic = sc.default_microphone()
                if self._src_desktop:
                    spk = sc.get_microphone(sc.default_speaker().id,
                                            include_loopback=True)
                if mic is None and spk is None:
                    raise RuntimeError("no audio source available")
                bs = 1024
                with contextlib.ExitStack() as stack:
                    mic_rec = None
                    spk_rec = None
                    if mic is not None:
                        mic_rec = stack.enter_context(mic.recorder(
                            samplerate=self.sample_rate, channels=1,
                            blocksize=bs))
                    if spk is not None:
                        spk_rec = stack.enter_context(spk.recorder(
                            samplerate=self.sample_rate, channels=1,
                            blocksize=bs))
                    ready.set()
                    while not self._sc_stop.is_set() and self._recording:
                        a = (mic_rec.record(numframes=bs)
                             if mic_rec is not None else None)
                        b = (spk_rec.record(numframes=bs)
                             if spk_rec is not None else None)
                        if a is not None and b is not None:
                            n = min(len(a), len(b))
                            mix = a[:n] + b[:n]
                        elif a is not None:
                            mix = a
                        elif b is not None:
                            mix = b
                        else:
                            continue
                        try:
                            mono = (mix.mean(axis=1)
                                    if getattr(mix, "ndim", 1) > 1 else mix)
                            block = np.clip(mono, -1.0, 1.0)
                            self._process_block(
                                (block * 32767.0).astype(np.int16)
                                .reshape(-1, 1))
                        except Exception:
                            pass
            except Exception as e:
                self._sc_error = f"{e}"
                try:
                    ready.set()
                except Exception:
                    pass
        finally:
            if com:
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass

    def _stop_soundcard(self):
        t = self._sc_thread
        self._sc_thread = None
        try:
            self._sc_stop.set()
        except Exception:
            pass
        if t is not None and t.is_alive():
            try:
                t.join(timeout=4.0)
            except Exception:
                pass

    def _wav_writer_loop(self, q, w, stop_event=None):
        """Dedicated archive writer: the audio thread only queues frames.
        The wave handle is per-session (not read from self) so a new
        recording can never inherit a stalled previous writer's chunks."""
        while True:
            try:
                item = q.get(timeout=0.2)
            except queue.Empty:
                if stop_event is not None and stop_event.is_set():
                    return
                continue
            except Exception:
                return
            if item is None:
                return
            if w is None:
                continue
            try:
                with self._wav_lock:
                    for blk in item:
                        try:
                            w.writeframes(np.ascontiguousarray(blk).tobytes())
                        except Exception:
                            continue
            except Exception:
                pass

    def _append_session_wav(self, frames) -> None:
        """Best-effort incremental archive enqueue (raw, untrimmed frames).
        Called from the audio thread, so it must never block or raise; the
        actual disk write happens on _wav_writer_loop."""
        try:
            q = self._wav_q
            if q is None or not frames:
                return
            try:
                q.put_nowait(frames)
            except queue.Full:
                # Keep recording/transcription instead of stalling the mic.
                self._wav_dropped += len(frames)
        except Exception:
            pass

    def _stop_wav_writer(self, timeout=10.0):
        """Flush/drain the archive writer before the WAV is closed."""
        t, stop = self._wav_thread, self._wav_stop
        self._wav_q = None
        self._wav_thread = None
        self._wav_stop = None
        if stop is not None:
            try:
                stop.set()
            except Exception:
                pass
        if t is not None and t.is_alive():
            try:
                t.join(timeout=timeout)
            except Exception:
                pass
        return t

    def _close_session_wav(self) -> Optional[str]:
        """Close the archive, return its path (or None). Never raises."""
        try:
            self._stop_wav_writer()
            with self._wav_lock:
                w, self._wav = self._wav, None
            if w is not None:
                try:
                    w.close()
                except Exception:
                    pass
            return self.session_wav
        except Exception:
            return None

    def _cut_chunk(self):
        """Cut current buffer into a chunk and emit it."""
        with self._chunk_lock:
            with self._lock:
                if not self._frames:
                    return
                frames = self._frames[:]
                self._frames = []
                self._chunk_start_time = time.monotonic()
                self._silence_start = None

            self._append_session_wav(frames)
            audio = np.concatenate(frames, axis=0)
            # Trim trailing silence (last 0.5s max)
            audio = self._trim_trailing_silence(audio, self.sample_rate)

            if len(audio) < self.sample_rate * 2:  # skip < 2s
                return

            self._chunk_index += 1
            idx = self._chunk_index

            if self._on_chunk_ready:
                self._on_chunk_ready(audio, idx)

            if self._on_status:
                dur = len(audio) / self.sample_rate
                self._on_status(f"Chunk {idx} ({dur:.0f}s) sent for processing")

    @staticmethod
    def _trim_trailing_silence(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Remove up to 1.5s of trailing silence."""
        if len(audio) == 0:
            return audio
        f = audio.astype(np.float32) / 32768.0
        frame_len = int(sr * 0.03)
        n_frames = len(f) // frame_len
        if n_frames == 0:
            return audio
        # Check from the end
        trim_frames = 0
        max_trim = int(1.5 / 0.03)  # 1.5s worth of frames
        for i in range(n_frames - 1, max(0, n_frames - max_trim - 1), -1):
            chunk = f[i * frame_len:(i + 1) * frame_len]
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms < 0.006:
                trim_frames += 1
            else:
                break
        if trim_frames > 0:
            cut_samples = trim_frames * frame_len
            audio = audio[:-cut_samples] if cut_samples < len(audio) else audio
        return audio

    def start(self, session_dir=None):
        """Begin capture. session_dir (optional) enables the full-session
        WAV archive alongside chunking; None keeps the old RAM-only path."""
        if self._recording:
            return
        self._frames = []
        self._chunk_index = 0
        self._silence_start = None
        self._chunk_start_time = time.monotonic()
        self._last_cb_time = time.monotonic()
        self._last_sound_time = self._last_cb_time
        self.session_wav = None
        self._stop_wav_writer(timeout=5.0)
        self._wav_dropped = 0
        try:
            with self._wav_lock:
                self._wav = None
        except Exception:
            pass
        if session_dir:
            w = None
            try:
                d = Path(str(session_dir))
                d.mkdir(parents=True, exist_ok=True)
                tag = time.strftime("%Y%m%d_%H%M%S")
                wp = d / f"note_{tag}.wav"
                w = wave.open(str(wp), "wb")
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(int(self.sample_rate))
                with self._wav_lock:
                    self._wav = w
                q = queue.Queue(maxsize=8)
                stop_event = threading.Event()
                t = threading.Thread(target=self._wav_writer_loop,
                                     args=(q, w, stop_event),
                                     daemon=True, name="note-wav-writer")
                t.start()
                self._wav_q = q
                self._wav_thread = t
                self._wav_stop = stop_event
                self.session_wav = str(wp)
            except Exception:
                try:
                    if w is not None:
                        w.close()
                except Exception:
                    pass
                try:
                    with self._wav_lock:
                        self._wav = None
                except Exception:
                    pass
                self._wav_q = None
                self._wav_thread = None
                self._wav_stop = None
                self.session_wav = None
        self._recording = True

        try:
            if self._uses_soundcard():
                self._start_soundcard()
            else:
                self._stream = open_input_stream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="int16",
                    callback=self._audio_callback,
                    blocksize=1024,
                    device=self._sd_device(),
                )
        except Exception as e:
            self._recording = False
            self._stream = None
            self._stop_soundcard()
            self._close_session_wav()
            try:
                if self.session_wav:
                    Path(self.session_wav).unlink(missing_ok=True)
            except Exception:
                pass
            self.session_wav = None
            # Missing packages surface as a bare module name here, which is
            # not something a user can act on. Name the fix instead.
            if isinstance(e, ModuleNotFoundError) and "soundcard" in str(e):
                raise RuntimeError(
                    "Desktop audio needs the 'soundcard' package, which is "
                    "missing from this venv. Run run.bat (it reinstalls "
                    "missing dependencies), or install it with: "
                    "venv\\Scripts\\python -m pip install soundcard"
                )
            raise RuntimeError(f"Audio input error: {e}")

    def stop(self) -> Optional[np.ndarray]:
        """Stop recording and return any remaining audio."""
        if not self._recording:
            return None
        self._recording = False
        self._stop_soundcard()
        if self._stream:
            close_input_stream(self._stream)
            self._stream = None

        with self._lock:
            frames = self._frames[:]
            self._frames = []

        # Archive the tail too, then close (path stays on session_wav).
        try:
            if frames:
                self._append_session_wav(frames)
        except Exception:
            pass
        self._close_session_wav()

        if frames:
            audio = np.concatenate(frames, axis=0)
            audio = self._trim_trailing_silence(audio, self.sample_rate)
            if len(audio) > self.sample_rate * 1:  # > 1s
                return audio
        return None

    def get_elapsed(self) -> float:
        if not self._recording:
            return 0.0
        return time.monotonic() - self._chunk_start_time

    def mic_health(self):
        """(state, detail) for the GUI watchdog tick: "ok" | "dead" (no
        callback frames or stream down) | "silent" (frames flow but only
        digital-zero for a while) | "idle" (not recording). Lock-free
        read; the tick runs ~1/sec so cost is nil."""
        try:
            if not self._recording:
                return "idle", ""
            now = time.monotonic()
            try:
                if self._sc_thread is not None:
                    alive = self._sc_thread.is_alive()
                else:
                    alive = self._stream is not None
                    if alive:
                        try:
                            alive = bool(self._stream.active)
                        except Exception:
                            pass
            except Exception:
                alive = False
            if not alive:
                return "dead", "stream down"
            if now - (self._last_cb_time or now) > self.DEAD_AFTER_SEC:
                return "dead", "no audio frames"
            if now - (self._last_sound_time or now) > self.SILENT_AFTER_SEC:
                return "silent", "digital silence"
            return "ok", ""
        except Exception:
            return "ok", ""


def recover_stale_session_wavs(session_dir=None) -> int:
    """Recover orphan note_*.wav archives from crashed/hung runs.

    The WAV is the only copy of a session that crashed before MP3 export,
    so it is never deleted here: it is moved to <session_dir>/recovered/
    (unique name if that file already exists). A file a live writer still
    holds open fails to move on Windows and is kept in place. Previous
    runs' MP3s are untouched. Returns files moved. Never raises."""
    moved = 0
    try:
        import re as _re
        d = Path(str(session_dir)) if session_dir else None
        if d is None or not d.is_dir():
            return 0
        dest = d / "recovered"
        for p in sorted(d.glob("note_*.wav")):
            try:
                if not p.is_file():
                    continue
                if not _re.fullmatch(r"note_\d{8}_\d{6}\.wav", p.name):
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                target = dest / p.name
                if target.exists():
                    i = 1
                    while True:
                        target = dest / f"{p.stem}_{i}{p.suffix}"
                        if not target.exists():
                            break
                        i += 1
                shutil.move(str(p), str(target))
                moved += 1
            except Exception:
                continue
    except Exception:
        pass
    return moved


def cleanup_stale_session_wavs(session_dir=None) -> int:
    """Deprecated alias. Kept for callers from older versions; recovery
    (not deletion) is the safe policy for crash-left recordings."""
    return recover_stale_session_wavs(session_dir)


def wav_to_mp3(ffmpeg_exe, wav_path, mp3_path, bitrate_kbps=128):
    """Convert a session WAV to MP3 (voice archive: mono, 16 kHz).
    Returns (ok_bool, message). Blocking - callers run it off-thread.
    A failed convert keeps the WAV and says so; never raises. The MP3 is
    written to a .part file and atomically renamed only on success, so a
    crash/close mid-convert never leaves a truncated MP3 behind."""
    try:
        import subprocess as _sp
        wav = Path(str(wav_path))
        mp3 = Path(str(mp3_path))
        tmp = mp3.with_suffix(mp3.suffix + ".part")

        def _drop_part():
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

        try:
            if not wav.exists() or wav.stat().st_size < 32000:
                return False, "too short, skipped"
        except Exception:
            return False, "unreadable wav"
        try:
            kbps = max(32, min(320, int(bitrate_kbps or 128)))
        except Exception:
            kbps = 128
        try:
            mp3.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        try:
            p = _sp.run([str(ffmpeg_exe), "-hide_banner", "-y", "-v", "error",
                         "-i", str(wav), "-codec:a", "libmp3lame",
                         "-b:a", f"{kbps}k", "-ar", "16000", "-ac", "1",
                         "-f", "mp3", str(tmp)],
                        stdout=_sp.DEVNULL, stderr=_sp.PIPE, timeout=900,
                        text=True, errors="replace")
        except FileNotFoundError:
            _drop_part()
            return False, "ffmpeg not found"
        except Exception as e:
            _drop_part()
            return False, f"convert failed: {e}"
        try:
            ok_size = tmp.exists() and tmp.stat().st_size > 0
        except Exception:
            ok_size = False
        if p.returncode != 0 or not ok_size:
            try:
                tail = ((p.stderr or "").strip()[-200:]) if p.stderr else ""
            except Exception:
                tail = ""
            _drop_part()
            return False, f"ffmpeg error {tail}"
        try:
            os.replace(str(tmp), str(mp3))
        except Exception as e:
            _drop_part()
            return False, f"rename failed: {e}"
        try:
            mins = mp3.stat().st_size * 8 / (kbps * 1000) / 60
        except Exception:
            mins = 0.0
        try:
            wav.unlink()
        except Exception:
            pass
        return True, f"{mp3.name} ({mins:.1f} min)"
    except Exception as e:
        return False, f"convert failed: {e}"


class NoteTranscriber:
    """Processes chunks asynchronously and accumulates text."""

    # Engine failure strings (NOT transcriptions): surface them via status
    # instead of appending - or worse, silently dropping as "no speech".
    # Genuine text - even "[Music]"-led - always passes through to append.
    _ERROR_PREFIXES = ("[Error:", "[Whisper Error:", "[Canary Error:",
                       "[Qwen Error:", "[Cohere Error:")

    def __init__(self):
        self._queue: queue.Queue = queue.Queue(maxsize=25)
        self._queue_lock = threading.Lock()
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._gen = 0  # session generation: stale workers drop callbacks
        self._on_text: Optional[Callable[[str, int], None]] = None
        self._on_status: Optional[Callable[[str], None]] = None
        self._on_done: Optional[Callable[[int, bool], None]] = None
        self._transcribe_fn: Optional[Callable] = None

    def set_callbacks(self, on_text=None, on_status=None, on_done=None):
        self._on_text = on_text
        self._on_status = on_status
        self._on_done = on_done

    def set_transcribe_fn(self, fn):
        """Set the transcription function: fn(audio, sr) -> str"""
        self._transcribe_fn = fn

    def start(self):
        with self._queue_lock:
            # New session: old worker (if still finishing a tail chunk)
            # carries a stale generation - its late callbacks are dropped
            # and it never touches the new queue.
            self._gen += 1
            self._queue = queue.Queue(maxsize=25)
        self._stop_event.clear()
        # Never join a previous worker here: start() runs on the GUI
        # thread and the old one may be mid-transcription.
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def submit_chunk(self, audio: np.ndarray, index: int) -> bool:
        try:
            self._queue.put_nowait((audio, index))
            return True
        except queue.Full:
            if self._on_status:
                self._on_status("Transcription queue full; chunk dropped")
            return False

    def stop(self):
        # Event-only: the worker keeps draining the queue WITH callbacks
        # (so the tail chunk still appears), then exits itself. Returns at
        # once - the old join(timeout=30) froze the UI mid-transcription.
        self._stop_event.set()

    def _current_gen(self, my_gen: int) -> bool:
        try:
            with self._queue_lock:
                return self._gen == my_gen
        except Exception:
            return False

    def _worker(self):
        with self._queue_lock:
            my_gen = self._gen
            my_queue = self._queue
        while True:
            with self._queue_lock:
                if self._gen != my_gen:
                    break  # superseded by a newer session
                stopping = self._stop_event.is_set()
            try:
                item = my_queue.get(timeout=0.1)
            except queue.Empty:
                if stopping:
                    break
                continue

            audio, index = item
            try:
                if self._on_status and self._current_gen(my_gen):
                    self._on_status(f"Transcribing chunk {index}...")

                text = ""
                if self._transcribe_fn:
                    text = self._transcribe_fn(audio, 16000)

                txt = (text or "").strip()
                if txt and not txt.startswith(self._ERROR_PREFIXES):
                    if self._on_text and self._current_gen(my_gen):
                        self._on_text(txt, index)
                    if self._on_status and self._current_gen(my_gen):
                        self._on_status(f"Chunk {index} done ({len(txt)} chars)")
                    if self._on_done and self._current_gen(my_gen):
                        self._on_done(index, True)
                elif txt:
                    # Engine failure string, NOT a transcription: report it
                    # as a failure instead of appending - or misreporting
                    # "no speech detected" as the old code did.
                    if self._on_status and self._current_gen(my_gen):
                        self._on_status(f"Chunk {index} failed: {txt}")
                    if self._on_done and self._current_gen(my_gen):
                        self._on_done(index, False)
                else:
                    if self._on_status and self._current_gen(my_gen):
                        self._on_status(f"Chunk {index}: no speech detected")
                    if self._on_done and self._current_gen(my_gen):
                        self._on_done(index, False)

            except Exception as e:
                if self._on_status and self._current_gen(my_gen):
                    self._on_status(f"Chunk {index} error: {e}")
                if self._on_done and self._current_gen(my_gen):
                    self._on_done(index, False)


# ── Note file-import helpers ──────────────────────────────────────────
# v1.4.0: moved to services/note_format.py. Re-exported here so
# `from note_engine import format_note_sentences` keeps working.
try:
    from services.note_format import (
        _ABBREV_TAILS,
        format_note_sentences,
        format_note_file_text,
    )
except Exception:  # pragma: no cover - fallback if services/ missing
    _ABBREV_TAILS = frozenset({
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.",
        "vs.", "etc.", "e.g.", "i.e.", "fig.", "no.", "approx.",
    })

    def format_note_sentences(text: str) -> str:
        try:
            return str(text or "").strip()
        except Exception:
            return ""

    def format_note_file_text(filename: str, engine_label: str,
                               sentences: str) -> str:
        try:
            return str(sentences or "").strip()
        except Exception:
            return ""
