"""Cohere Transcribe 2 engine (GGUF via transcribe.cpp).

Cohere Transcribe 2 (2B) and Cohere Transcribe 2 Nano (450M) are 14-language
offline ASR models (Apache-2.0). They auto-detect the spoken language, emit
the transcript in that language and return word-level timestamps. They are
transcription-only: there is no translation task.

The heavy lifting is done by the `transcribe-cpp` Python package, which wraps
the transcribe.cpp/ggml runtime (CPU + Vulkan backends). Models are single
`.gguf` files kept in models_cache/cohere-transcribe-2/ so the project stays
portable and fully offline once the file is present.
"""

import gc
import os
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

PORTABLE_ROOT = Path(__file__).resolve().parent
COHERE_CACHE = PORTABLE_ROOT / "models_cache" / "cohere-transcribe-2"
HF_CACHE = PORTABLE_ROOT / "models_cache" / "huggingface"

os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE))

COHERE_REPO = "handy-computer/cohere-transcribe-2.0-gguf"
COHERE_NANO_REPO = "handy-computer/cohere-transcribe-2.0-nano-gguf"

# Label -> short id used in config files.
COHERE_MODEL_CHOICES = {
    "Cohere Transcribe 2 Q8_0 (2.3GB, best)": "cohere-transcribe-2.0-q8_0",
    "Cohere Transcribe 2 Q6_K (1.8GB)": "cohere-transcribe-2.0-q6_k",
    "Cohere Transcribe 2 Q5_K_M (1.6GB)": "cohere-transcribe-2.0-q5_k_m",
    "Cohere Transcribe 2 Q4_K_M (1.4GB)": "cohere-transcribe-2.0-q4_k_m",
    "Cohere Transcribe 2 Nano Q8_0 (528MB, fast)":
        "cohere-transcribe-2.0-nano-q8_0",
    "Cohere Transcribe 2 Nano Q6_K (421MB)":
        "cohere-transcribe-2.0-nano-q6_k",
    "Cohere Transcribe 2 Nano Q5_K_M (386MB)":
        "cohere-transcribe-2.0-nano-q5_k_m",
    "Cohere Transcribe 2 Nano Q4_K_M (335MB, smallest)":
        "cohere-transcribe-2.0-nano-q4_k_m",
}

COHERE_MODEL_CHOICES_REV = {v: k for k, v in COHERE_MODEL_CHOICES.items()}

COHERE_MODEL_FILES = {
    "cohere-transcribe-2.0-q8_0": "cohere-transcribe-2.0-Q8_0.gguf",
    "cohere-transcribe-2.0-q6_k": "cohere-transcribe-2.0-Q6_K.gguf",
    "cohere-transcribe-2.0-q5_k_m": "cohere-transcribe-2.0-Q5_K_M.gguf",
    "cohere-transcribe-2.0-q4_k_m": "cohere-transcribe-2.0-Q4_K_M.gguf",
    "cohere-transcribe-2.0-nano-q8_0":
        "cohere-transcribe-2.0-nano-Q8_0.gguf",
    "cohere-transcribe-2.0-nano-q6_k":
        "cohere-transcribe-2.0-nano-Q6_K.gguf",
    "cohere-transcribe-2.0-nano-q5_k_m":
        "cohere-transcribe-2.0-nano-Q5_K_M.gguf",
    "cohere-transcribe-2.0-nano-q4_k_m":
        "cohere-transcribe-2.0-nano-Q4_K_M.gguf",
}

COHERE_MODEL_REPOS = {
    mid: (COHERE_NANO_REPO if "-nano-" in mid else COHERE_REPO)
    for mid in COHERE_MODEL_FILES
}

COHERE_DEFAULT_MODEL = "cohere-transcribe-2.0-q8_0"

# Resident RAM estimates (weights + encoder/decoder scratch), in MB.
COHERE_RESIDENT_MB = {
    "cohere-transcribe-2.0-q8_0": 3200,
    "cohere-transcribe-2.0-q6_k": 2650,
    "cohere-transcribe-2.0-q5_k_m": 2450,
    "cohere-transcribe-2.0-q4_k_m": 2150,
    "cohere-transcribe-2.0-nano-q8_0": 1250,
    "cohere-transcribe-2.0-nano-q6_k": 1100,
    "cohere-transcribe-2.0-nano-q5_k_m": 1050,
    "cohere-transcribe-2.0-nano-q4_k_m": 950,
}

# Cohere Transcribe 2 speaks 14 languages; the model reports the exact list
# at load time.
COHERE_LANGUAGES = [
    "auto", "en", "fr", "de", "it", "es", "pt", "el", "nl", "pl",
    "zh", "ja", "ko", "vi", "ar",
]

COHERE_TASKS = ["transcribe"]

_LOG_PREFIX = "[cohere]"


def _log(message: str) -> None:
    try:
        print(f"{_LOG_PREFIX} {message}")
    except Exception:
        pass


def cohere_model_id(model_id: Optional[str]) -> str:
    mid = str(model_id or "").strip()
    return mid if mid in COHERE_MODEL_FILES else COHERE_DEFAULT_MODEL


def cohere_model_filename(model_id: Optional[str]) -> str:
    return COHERE_MODEL_FILES[cohere_model_id(model_id)]


def cohere_model_repo(model_id: Optional[str]) -> str:
    return COHERE_MODEL_REPOS[cohere_model_id(model_id)]


def cohere_model_path(model_id: Optional[str] = None) -> Path:
    return COHERE_CACHE / cohere_model_filename(model_id)


def cohere_downloaded_map() -> Dict[str, bool]:
    out = {}
    for mid, filename in COHERE_MODEL_FILES.items():
        try:
            path = COHERE_CACHE / filename
            out[mid] = path.is_file() and path.stat().st_size > 100_000_000
        except Exception:
            out[mid] = False
    return out


def cohere_cache_info() -> Dict[str, int]:
    out = {}
    for mid, filename in COHERE_MODEL_FILES.items():
        try:
            path = COHERE_CACHE / filename
            out[mid] = path.stat().st_size if path.is_file() else 0
        except Exception:
            out[mid] = 0
    return out


def delete_cohere_model(model_id: Optional[str] = None) -> int:
    path = cohere_model_path(model_id)
    if not path.is_file():
        raise FileNotFoundError(f"not downloaded: {path.name}")
    size = path.stat().st_size
    path.unlink()
    return size


def _resident_model_mb(model_id: Optional[str]) -> int:
    return int(COHERE_RESIDENT_MB.get(cohere_model_id(model_id), 3200))


def _to_16k_mono(audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
    """Float32 mono PCM at 16 kHz (the only rate transcribe.cpp accepts)."""
    raw = np.asarray(audio_data)
    if raw.size == 0:
        return np.empty(0, dtype=np.float32)

    if raw.ndim == 2:
        arr = raw.mean(axis=1)
    else:
        arr = raw.flatten()

    if raw.dtype == np.int16:
        audio = arr.astype(np.float32) / 32768.0
    elif raw.dtype == np.int32:
        audio = arr.astype(np.float32) / 2147483648.0
    else:
        audio = arr.astype(np.float32)

    if audio.size and np.abs(audio).max() > 1.5:
        audio = audio / 32768.0

    np.nan_to_num(audio, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    np.clip(audio, -1.0, 1.0, out=audio)

    try:
        rate = int(sample_rate)
    except Exception:
        rate = 16000
    if rate <= 0:
        rate = 16000

    if rate != 16000 and audio.size > 1:
        duration = audio.size / float(rate)
        target = max(1, int(round(duration * 16000)))
        source_index = np.arange(audio.size, dtype=np.float64)
        target_index = np.linspace(0.0, audio.size - 1.0, target)
        audio = np.interp(target_index, source_index, audio).astype(np.float32)

    return np.ascontiguousarray(audio, dtype=np.float32)


class CohereEngine:
    """Drop-in sibling of QwenEngine for Cohere Transcribe 2.

    Public surface used by the app: load(), is_ready, _loading, _last_error,
    unload(), switch_options(), switch_model(), transcribe(),
    transcribe_file(), transcribe_file_segments(), transcribe_file_words(),
    device, device_info, current_arch_name, supported_source_langs.

    Cohere has no free-form prompt / custom vocabulary support, so there is
    deliberately no set_dictionary() method (the app skips dictionary pushes
    for engines without one).
    """

    _load_gate = threading.Lock()

    def __init__(
        self,
        task: str = "transcribe",
        source_lang: str = "auto",
        target_lang: str = "en",
        model_id: str = COHERE_DEFAULT_MODEL,
        device: str = "auto",
        on_ready: Optional[Callable] = None,
    ):
        # Cohere Transcribe 2 cannot translate; task is kept for API symmetry.
        self.task = "transcribe"
        self.source_lang = (
            source_lang if source_lang in COHERE_LANGUAGES else "auto"
        )
        self.target_lang = "en"
        self.model_id = cohere_model_id(model_id)
        self.device = (device or "auto").strip().lower() or "auto"
        if self.device == "gpu":
            self.device = "cuda"
        if self.device not in ("auto", "cpu", "cuda", "vulkan"):
            self.device = "auto"

        self._model = None
        self._session = None
        self._ready = False
        self._loading = False
        self._last_error: Optional[str] = None
        self._load_generation = 0
        self._device_used = "cpu"
        self._backend_used = ""
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self.supported_source_langs = set(COHERE_LANGUAGES) - {"auto"}
        self.supports_translate = False
        self.supports_timestamps = True

    # ------------------------------------------------------------------ state
    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._ready and self._model is not None

    @property
    def device_info(self) -> str:
        with self._lock:
            return self._device_used or "cpu"

    @property
    def current_arch_name(self) -> str:
        with self._lock:
            return f"cohere-transcribe-2 {self.model_id}"

    # -------------------------------------------------------------- model file
    def _ensure_dirs(self) -> None:
        for path in (COHERE_CACHE, HF_CACHE):
            try:
                path.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

    def _resolve_model_path(
        self,
        model_id: str,
        generation: int,
        on_progress: Optional[Callable],
    ) -> str:
        self._ensure_dirs()
        filename = cohere_model_filename(model_id)
        local = COHERE_CACHE / filename

        if local.is_file() and local.stat().st_size > 100_000_000:
            return str(local)

        if not self._is_current(generation):
            raise RuntimeError("superseded")

        offline = os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in {
            "1", "TRUE", "YES", "ON",
        }

        if offline:
            raise FileNotFoundError(
                f"{filename} is not in models_cache/cohere-transcribe-2 and "
                f"HF_HUB_OFFLINE is set"
            )

        try:
            from huggingface_hub import hf_hub_download
        except Exception as error:
            raise RuntimeError(
                f"huggingface_hub is required to download {filename}: {error}"
            )

        repo = cohere_model_repo(model_id)
        self._report(on_progress, f"Downloading {filename}")
        _log(f"downloading {repo}/{filename}")

        path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            local_dir=str(COHERE_CACHE),
        )

        if not self._is_current(generation):
            raise RuntimeError("superseded")
        return str(path)

    # ------------------------------------------------------------------ load
    def _is_current(self, generation: int) -> bool:
        with self._lock:
            return generation == self._load_generation

    def _report(self, callback: Optional[Callable], message: str) -> None:
        if callback is None:
            return
        try:
            callback(message)
        except Exception:
            pass

    def _backend_choice(self) -> str:
        device = (self.device or "auto").strip().lower()
        if device == "cpu":
            return "cpu"
        if device in ("cuda", "vulkan"):
            return "auto"
        return "auto"

    def load(self, on_progress: Optional[Callable] = None) -> None:
        with self._lock:
            self._load_generation += 1
            generation = self._load_generation
            self._loading = True
            self._ready = False
            self._last_error = None
            model_id = self.model_id

        threading.Thread(
            target=self._load_worker,
            args=(generation, model_id, on_progress),
            name=f"CohereLoader-{generation}",
            daemon=True,
        ).start()

    def _load_worker(
        self,
        generation: int,
        model_id: str,
        on_progress: Optional[Callable],
    ) -> None:
        model = None
        session = None
        installed = False

        try:
            with CohereEngine._load_gate:
                if not self._is_current(generation):
                    return

                with self._infer_lock:
                    with self._lock:
                        if generation != self._load_generation:
                            return
                        old_model = self._model
                        old_session = self._session
                        self._model = None
                        self._session = None
                        self._ready = False
                    self._close_session(old_session)
                    self._close_model(old_model)

                path = self._resolve_model_path(
                    model_id, generation, on_progress
                )

                if not self._is_current(generation):
                    return

                self._report(on_progress, "Loading Cohere Transcribe 2 model")

                import transcribe_cpp

                backend = self._backend_choice()
                model = transcribe_cpp.Model(path, backend=backend)

                if not self._is_current(generation):
                    self._close_model(model)
                    return

                session = model.session()

                backend_name = str(getattr(model, "backend", "") or "cpu")
                caps = getattr(model, "capabilities", None)
                languages = None
                try:
                    languages = set(getattr(caps, "languages", ()) or ())
                except Exception:
                    languages = None

                with self._lock:
                    if generation != self._load_generation:
                        self._close_session(session)
                        self._close_model(model)
                        return
                    self._model = model
                    self._session = session
                    self._ready = True
                    self._loading = False
                    self._last_error = None
                    self._device_used = backend_name
                    self._backend_used = backend_name
                    if languages:
                        self.supported_source_langs = languages | {"auto"}
                    model = None
                    session = None
                    installed = True

                _log(
                    f"loaded {cohere_model_filename(model_id)} on {backend_name}"
                )
                self._report(on_progress, "Model ready")

        except Exception as error:
            with self._lock:
                if generation != self._load_generation:
                    return
                self._ready = False
                self._loading = False
                self._last_error = str(error)
            _log(f"load failed: {error}")
            import traceback

            traceback.print_exc()
        finally:
            if not installed:
                self._close_session(session)
                self._close_model(model)

        ready = self.is_ready
        callback = self._on_ready
        if callback is not None:
            try:
                if ready:
                    callback(True, None)
                else:
                    callback(False, self._last_error)
            except Exception:
                pass

    @staticmethod
    def _close_session(session) -> None:
        if session is None:
            return
        try:
            close = getattr(session, "close", None)
            if callable(close):
                close()
        except Exception:
            pass

    @staticmethod
    def _close_model(model) -> None:
        if model is None:
            return
        try:
            close = getattr(model, "close", None)
            if callable(close):
                close()
        except Exception:
            pass

    def unload(self) -> bool:
        with self._infer_lock:
            with self._lock:
                had = self._model is not None or self._loading
                self._load_generation += 1
                model = self._model
                session = self._session
                self._model = None
                self._session = None
                self._ready = False
                self._loading = False
                self._last_error = None
            self._close_session(session)
            self._close_model(model)

        try:
            gc.collect()
        except Exception:
            pass
        return bool(had)

    def switch_model(
        self,
        model_id: str,
        on_ready: Optional[Callable] = None,
    ) -> None:
        mid = cohere_model_id(model_id)
        with self._lock:
            self.model_id = mid
        if on_ready is not None:
            self._on_ready = on_ready
        self.load()

    def switch_options(
        self,
        task: Optional[str] = None,
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
        on_ready: Optional[Callable] = None,
    ) -> None:
        with self._lock:
            if source_lang:
                self.source_lang = (
                    source_lang if source_lang in COHERE_LANGUAGES else "auto"
                )
            self.task = "transcribe"
            self.target_lang = "en"
        if on_ready is not None:
            try:
                on_ready(True, None)
            except Exception:
                pass

    def _snapshot_opts(self) -> Tuple[str, str, str]:
        with self._lock:
            return self.task, self.source_lang, self.target_lang

    # ------------------------------------------------------------- inference
    def _check_lang_support(
        self,
        source_lang: Optional[str],
    ) -> Optional[str]:
        supported = self.supported_source_langs or set()
        src = (source_lang or "auto").strip().lower()
        if src == "auto" or not supported:
            return None
        if src in supported:
            return None
        return (
            "Cohere Transcribe 2 does not list language '%s'. It supports: %s. "
            "Use auto-detect or pick a listed language." %
            (src, ", ".join(sorted(supported)))
        )

    def _run_result(self, pcm: np.ndarray, language: Optional[str]):
        with self._infer_lock:
            with self._lock:
                session = self._session
                if not self._ready or session is None:
                    raise RuntimeError("model not loaded")

            kwargs = {
                "timestamps": "word",
                "transcript_style": "clean",
            }
            if language and language != "auto":
                kwargs["language"] = language
            try:
                return session.run(pcm, **kwargs)
            except Exception as error:
                msg = str(error).lower()
                optional = ("transcript_style", "timestamps", "language")
                rejected = isinstance(error, TypeError) or any(
                    key in msg for key in optional
                ) or "invalid argument" in msg
                if not rejected:
                    raise
                # Drop optional knobs one by one; the language hint is the
                # last to go, since a bad language code is the usual cause.
                fallback = dict(kwargs)
                for key in ("transcript_style", "timestamps", "language"):
                    fallback.pop(key, None)
                    try:
                        return session.run(pcm, **fallback)
                    except Exception as retry_error:
                        if key == "language":
                            raise retry_error
                        continue
                raise

    @staticmethod
    def _result_text(result) -> str:
        text = getattr(result, "text", None)
        if text is None:
            return ""
        return str(text).strip()

    @staticmethod
    def _words_from_result(result) -> List[Tuple[float, float, str]]:
        words: List[Tuple[float, float, str]] = []
        for word in getattr(result, "words", None) or []:
            text = str(getattr(word, "text", "") or "").strip()
            if not text:
                continue
            try:
                start = float(getattr(word, "t0_ms", 0) or 0) / 1000.0
                end = float(getattr(word, "t1_ms", 0) or 0) / 1000.0
            except Exception:
                continue
            if start < 0:
                start = 0.0
            if end <= start:
                end = start + 0.02
            words.append((start, end, text))
        return words

    @classmethod
    def _segments_from_result(
        cls, result, duration: Optional[float] = None
    ) -> List[Tuple[float, float, str]]:
        segments: List[Tuple[float, float, str]] = []
        for segment in getattr(result, "segments", None) or []:
            text = str(getattr(segment, "text", "") or "").strip()
            if not text:
                continue
            try:
                start = float(getattr(segment, "t0_ms", 0) or 0) / 1000.0
                end = float(getattr(segment, "t1_ms", 0) or 0) / 1000.0
            except Exception:
                continue
            if start < 0:
                start = 0.0
            if end <= start:
                end = start + 0.05
            segments.append((start, end, text))
        if segments:
            return segments

        text = cls._result_text(result)
        if not text:
            return []
        words = cls._words_from_result(result)
        if words:
            return [(words[0][0], words[-1][1], text)]
        if duration and duration > 0:
            return [(0.0, float(duration), text)]
        return []

    def transcribe(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        task: Optional[str] = None,
        source_lang: Optional[str] = None,
        extra_prompt: Optional[str] = None,
    ) -> str:
        if not self.is_ready:
            return ""
        try:
            pcm = _to_16k_mono(audio_data, sample_rate)
            if pcm.size < 1600:  # under 0.1 s: nothing to decode
                return ""
            _, snap_src, _ = self._snapshot_opts()
            lang = source_lang if source_lang is not None else snap_src
            error = self._check_lang_support(lang)
            if error:
                return f"[Cohere Error: {error}]"
            result = self._run_result(pcm, lang)
            return self._result_text(result)
        except Exception as error:
            import traceback

            traceback.print_exc()
            return f"[Cohere Error: {error}]"

    def transcribe_file(
        self,
        wav_path: str,
        task: Optional[str] = None,
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
    ) -> str:
        if not self.is_ready:
            return ""
        try:
            import soundfile as sf

            audio, rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
            _, snap_src, _ = self._snapshot_opts()
            lang = source_lang if source_lang is not None else snap_src
            error = self._check_lang_support(lang)
            if error:
                return f"[Cohere Error: {error}]"
            pcm = _to_16k_mono(audio, rate)
            if pcm.size < 1600:
                return ""
            result = self._run_result(pcm, lang)
            return self._result_text(result)
        except Exception as error:
            import traceback

            traceback.print_exc()
            return f"[Cohere Error: {error}]"

    def _transcribe_file_result(
        self,
        wav_path: str,
        source_lang: Optional[str] = None,
        task: Optional[str] = None,
    ):
        if not self.is_ready:
            return None
        try:
            import soundfile as sf

            audio, rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
            _, snap_src, _ = self._snapshot_opts()
            lang = source_lang if source_lang is not None else snap_src
            error = self._check_lang_support(lang)
            if error:
                raise RuntimeError(error)
            pcm = _to_16k_mono(audio, rate)
            if pcm.size < 1600:
                return None
            return self._run_result(pcm, lang)
        except Exception as error:
            import traceback

            traceback.print_exc()
            if str(error).startswith("[Cohere Error:"):
                raise
            raise RuntimeError(f"[Cohere Error: {error}]") from error

    def transcribe_file_segments(
        self,
        wav_path: str,
        task: Optional[str] = None,
        source_lang: Optional[str] = None,
    ) -> List[Tuple[float, float, str]]:
        """Single-pass transcription with Cohere's own segment boundaries."""
        result = self._transcribe_file_result(
            wav_path, source_lang=source_lang, task=task
        )
        if result is None:
            return []
        try:
            import soundfile as sf

            info = sf.info(str(wav_path))
            duration = float(info.frames) / float(info.samplerate or 16000)
        except Exception:
            duration = 0.0
        return self._segments_from_result(result, duration)

    def transcribe_file_words(
        self,
        wav_path: str,
        task: Optional[str] = None,
        source_lang: Optional[str] = None,
    ) -> Tuple[List[Tuple[float, float, str]], List[Tuple[float, float, str]]]:
        """Single-pass transcription -> (segments, word timestamps)."""
        result = self._transcribe_file_result(
            wav_path, source_lang=source_lang, task=task
        )
        if result is None:
            return [], []
        segments = self._segments_from_result(result)
        words = self._words_from_result(result)
        return segments, words
