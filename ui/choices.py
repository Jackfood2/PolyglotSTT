# ui/choices.py
# Static menus, labels and badge helper (split verbatim from gui.py in v1.4.0).


MODEL_CHOICES = {
    "Tiny (26MB, fastest)": 0,
    "Tiny Streaming (45MB, light)": 2,
    "Base (60MB, balanced)": 1,
    "Base Streaming (60MB, light)": 3,
    "Small Streaming (80MB, good)": 4,
    "Medium Streaming (110MB, best)": 5,
}


MODEL_CHOICES_REV = {v: k for k, v in MODEL_CHOICES.items()}


try:
    from whisper_engine import (WHISPER_MODEL_CHOICES as _WMC,
                                WHISPER_MODEL_CHOICES_REV as _WMCR)
    WHISPER_MODEL_CHOICES = dict(_WMC)
    WHISPER_MODEL_CHOICES_REV = dict(_WMCR)
except Exception:
    WHISPER_MODEL_CHOICES = {
        "Tiny (75MB, fastest)": "tiny",
        "Base (145MB)": "base",
        "Small (500MB)": "small",
        "Medium (1.5GB)": "medium",
        "Large v1 (3GB, oldest)": "large-v1",
        "Large v2 (3GB)": "large-v2",
        "Large v3 (3GB, best)": "large-v3",
        "Large v3 Turbo (1.6GB, fast)": "large-v3-turbo",
    }
    WHISPER_MODEL_CHOICES_REV = {v: k for k, v in WHISPER_MODEL_CHOICES.items()}


CANARY_MODEL_LABEL = "Canary-1B (3.9GB, fixed)"


BURN_SPEED_HELP = {
    "Match size (2-pass x264)": "Exact size (±1–3%). Slowest — encodes the video twice.",
    "Fast (1-pass x264)": "About half the time, size within ~±10%.",
    "Fastest (ultrafast 1-pass)": "Several times faster, visibly softer. For quick checks, not keeps.",
    "Draft (NVENC fast 1-pass)": "Needs NVIDIA GPU. Fastest encode, size approximate (~±10%).",
    "Turbo (NVENC ultra-fast 1-pass)": "Needs NVIDIA GPU. Lowest-latency tune, a touch softer than Draft.",
    "Balanced (NVENC 2-pass)": "Needs NVIDIA GPU. GPU two-pass, closer size (~±5–10%).",
}


BURN_COMPARE_ROWS = (
    ("Match size (2-pass)", "x264 CPU", "±1–3% (exact)",
     "1× baseline (slow)", "everything incl. old devices",
     "archival keeps, exact-size needs"),
    ("Fast (1-pass)", "x264 CPU", "~±10%",
     "~2×", "everything incl. old devices",
     "quick CPU burns"),
    ("Fastest (ultrafast 1-pass)", "x264 CPU", "~±10%, visibly softer",
     "~4–6×", "everything incl. old devices",
     "drafts and checks"),
    ("Draft (NVENC 1-pass)", "NVENC GPU", "~±10% (VBR)",
     "very fast (100s of fps)", "modern devices (~2016+)",
     "fast GPU burns"),
    ("Turbo (NVENC ultra-fast)", "NVENC GPU", "~±10%, a touch softer",
     "fastest", "modern devices (~2016+)",
     "speed runs, previews"),
    ("Balanced (NVENC 2-pass)", "NVENC GPU", "~±5–10%",
     "fast", "modern devices (~2016+)",
     "best GPU quality per minute"),
)


BURN_COMPARE_CODEC_NOTE = (
    "Codec switch: HEVC (H.265) ≈30% smaller than H.264 at the same visual "
    "quality - via NVENC at the same GPU speed, or via x265 on CPU "
    "(≈30–40% smaller but much slower). Needs ~2016+ playback hardware; "
    "H.264 plays on everything. Learned estimates, the MB box, and "
    "overshoot compensation track each speed+codec separately."
)


def apply_badge_map(values, status_fn=None):
    mapping = {}
    displays = []
    for v in (values or []):
        mark = ""
        if status_fn is not None:
            try:
                mark = (status_fn(v) or "").strip()
            except Exception:
                mark = ""
        d = f"{v} {mark}" if mark else str(v)
        k, n = d, 2
        while k in mapping:
            k = f"{d} ({n})"
            n += 1
        mapping[k] = v
        displays.append(k)
    return displays, mapping


ENGINE_CHOICES = ["Moonshine v2", "Canary-1B", "Whisper", "Qwen3-ASR",
                  "Cohere Transcribe 2", "Granite", "Granite 2B"]


try:
    from qwen_engine import (QWEN_MODEL_CHOICES as _QMC,
                              QWEN_MODEL_CHOICES_REV as _QMCR)
    QWEN_MODEL_CHOICES = dict(_QMC)
    QWEN_MODEL_CHOICES_REV = dict(_QMCR)
except Exception:
    QWEN_MODEL_CHOICES = {
        "Qwen3-ASR 1.7B Q8_0 (2.2GB, best)": "qwen3-asr-1.7b-q8_0",
        "Qwen3-ASR 1.7B Q6_K (1.7GB)": "qwen3-asr-1.7b-q6_k",
        "Qwen3-ASR 1.7B Q5_K_M (1.5GB)": "qwen3-asr-1.7b-q5_k_m",
        "Qwen3-ASR 1.7B Q4_K_M (1.3GB, smallest)": "qwen3-asr-1.7b-q4_k_m",
    }
    QWEN_MODEL_CHOICES_REV = {v: k for k, v in QWEN_MODEL_CHOICES.items()}


QWEN_MODEL_LABEL = "Qwen3-ASR 1.7B (2.2GB, 30 languages)"


try:
    from cohere_engine import (COHERE_MODEL_CHOICES as _CMC,
                                COHERE_MODEL_CHOICES_REV as _CMCR)
    COHERE_MODEL_CHOICES = dict(_CMC)
    COHERE_MODEL_CHOICES_REV = dict(_CMCR)
except Exception:
    COHERE_MODEL_CHOICES = {
        "Cohere Transcribe 2 Q8_0 (2.3GB, best)":
            "cohere-transcribe-2.0-q8_0",
        "Cohere Transcribe 2 Q6_K (1.8GB)":
            "cohere-transcribe-2.0-q6_k",
        "Cohere Transcribe 2 Q5_K_M (1.6GB)":
            "cohere-transcribe-2.0-q5_k_m",
        "Cohere Transcribe 2 Q4_K_M (1.4GB)":
            "cohere-transcribe-2.0-q4_k_m",
        "Cohere Transcribe 2 Nano Q8_0 (528MB, fast)":
            "cohere-transcribe-2.0-nano-q8_0",
        "Cohere Transcribe 2 Nano Q6_K (421MB)":
            "cohere-transcribe-2.0-nano-q6_k",
        "Cohere Transcribe 2 Nano Q5_K_M (386MB)":
            "cohere-transcribe-2.0-nano-q5_k_m",
        "Cohere Transcribe 2 Nano Q4_K_M (335MB, smallest)":
            "cohere-transcribe-2.0-nano-q4_k_m",
    }
    COHERE_MODEL_CHOICES_REV = {
        v: k for k, v in COHERE_MODEL_CHOICES.items()
    }


COHERE_MODEL_LABEL = "Cohere Transcribe 2 (2.3GB, 14 languages)"


try:
    from granite_engine import (GRANITE_MODEL_CHOICES as _GMC,
                                GRANITE_MODEL_CHOICES_REV as _GMCR)
    GRANITE_MODEL_CHOICES = dict(_GMC)
    GRANITE_MODEL_CHOICES_REV = dict(_GMCR)
except Exception:
    GRANITE_MODEL_CHOICES = {
        "Granite 5.0 470M Q8_0 (506MB, best)": "granite-5.0-470m-q8_0",
        "Granite 5.0 470M Q6_K (392MB)": "granite-5.0-470m-q6_k",
        "Granite 5.0 470M Q5_K_M (336MB)": "granite-5.0-470m-q5_k_m",
        "Granite 5.0 470M Q4_K_M (279MB, smallest)": "granite-5.0-470m-q4_k_m",
    }
    GRANITE_MODEL_CHOICES_REV = {v: k for k, v in GRANITE_MODEL_CHOICES.items()}


GRANITE_MODEL_LABEL = "Granite 5.0 TurboCTC 470M (506MB, English, fastest)"

GRANITE_SRT_IN_CODES = ["en"]


try:
    from granite2b_engine import (GRANITE2B_MODEL_CHOICES as _G2MC,
                                  GRANITE2B_MODEL_CHOICES_REV as _G2MCR)
    GRANITE2B_MODEL_CHOICES = dict(_G2MC)
    GRANITE2B_MODEL_CHOICES_REV = dict(_G2MCR)
except Exception:
    GRANITE2B_MODEL_CHOICES = {
        "Granite Speech 5.0 2B (4.8GB, 6 languages)":
            "granite-speech-5.0-2b",
        "Granite 2B Q8_0 GGUF (3.0GB, llama.cpp, fastest)":
            "granite-speech-5.0-2b-q8_0",
        "Granite 2B Q6_K GGUF (2.6GB, llama.cpp)":
            "granite-speech-5.0-2b-q6_k",
    }
    GRANITE2B_MODEL_CHOICES_REV = {
        v: k for k, v in GRANITE2B_MODEL_CHOICES.items()
    }


GRANITE2B_MODEL_LABEL = "Granite Speech 5.0 2B (4.8GB, 6 languages)"

# Six spoken languages, auto first. Translation only ever targets English.
GRANITE2B_SRT_IN_CODES = ["auto", "en", "fr", "de", "es", "pt", "ja"]

# Granite 2B transcribes in the source language and can translate into
# English only, so the output picker offers English plus the spoken
# languages (picking the input language means "keep it as-is").
GRANITE2B_SRT_OUT_CODES = ["en", "fr", "de", "es", "pt", "ja"]


CANARY_TASKS = ["transcribe", "translate"]


CANARY_LANGS = ["auto", "en", "de", "es", "fr"]


WHISPER_TASKS = ["transcribe", "translate"]


WHISPER_LANGS = ["auto", "en", "ja", "zh", "ko", "de", "es", "fr",
                 "it", "pt", "nl", "ru", "ar", "hi", "tr", "id", "uk", "vi", "th"]


SRT_LANGS = ["auto", "en", "ja", "zh", "ko", "de", "es", "fr",
             "it", "pt", "nl", "ru", "ar", "hi", "tr", "id", "uk", "vi", "th"]


SRT_LANG_NAMES = {
    "auto": "Auto-detect", "en": "English", "ja": "Japanese", "zh": "Chinese",
    "ko": "Korean", "de": "German", "es": "Spanish", "fr": "French",
    "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "ru": "Russian",
    "ar": "Arabic", "hi": "Hindi", "tr": "Turkish", "id": "Indonesian",
    "uk": "Ukrainian", "vi": "Vietnamese", "th": "Thai",
}


SRT_LANG_DISPLAY = [SRT_LANG_NAMES[c] for c in SRT_LANGS]


SRT_LANG_CODE_FROM_DISPLAY = {v: k for k, v in SRT_LANG_NAMES.items()}


CANARY_LIVE_SRC_CODES = ["auto", "en", "de", "es", "fr"]


CANARY_SRT_IN_CODES = ["auto", "en", "de", "es", "fr"]


CANARY_SRT_OUT_CODES = ["en", "de", "es", "fr"]


WHISPER_SRT_IN_CODES = list(SRT_LANGS)


WHISPER_SRT_OUT_CODES = [c for c in SRT_LANGS if c != "auto"]


# Qwen3-ASR understands 30 languages (superset of SRT_LANGS). It transcribes
# in the spoken language, so the output picker only ever mirrors the input.
QWEN_SRT_IN_CODES = [
    "auto", "en", "zh", "yue", "ja", "ko", "de", "fr", "es", "pt",
    "it", "ru", "ar", "hi", "th", "vi", "tr", "id", "ms", "nl",
    "sv", "da", "fi", "pl", "cs", "fil", "fa", "el", "ro", "hu", "mk",
]

QWEN_SRT_OUT_CODES = [c for c in QWEN_SRT_IN_CODES if c != "auto"]

QWEN_LANG_NAMES = {
    "auto": "Auto-detect", "en": "English", "zh": "Chinese", "yue": "Cantonese",
    "ja": "Japanese", "ko": "Korean", "de": "German", "fr": "French",
    "es": "Spanish", "pt": "Portuguese", "it": "Italian", "ru": "Russian",
    "ar": "Arabic", "hi": "Hindi", "th": "Thai", "vi": "Vietnamese",
    "tr": "Turkish", "id": "Indonesian", "ms": "Malay", "nl": "Dutch",
    "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish",
    "cs": "Czech", "fil": "Filipino", "fa": "Persian", "el": "Greek",
    "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}


# Cohere Transcribe 2 understands 14 languages. It transcribes in the spoken
# language, so the output picker only ever mirrors the input.
COHERE_SRT_IN_CODES = [
    "auto", "en", "fr", "de", "it", "es", "pt", "el", "nl", "pl",
    "zh", "ja", "ko", "vi", "ar",
]

COHERE_SRT_OUT_CODES = [c for c in COHERE_SRT_IN_CODES if c != "auto"]

COHERE_LANG_NAMES = {
    "auto": "Auto-detect", "en": "English", "fr": "French", "de": "German",
    "it": "Italian", "es": "Spanish", "pt": "Portuguese", "el": "Greek",
    "nl": "Dutch", "pl": "Polish", "zh": "Chinese", "ja": "Japanese",
    "ko": "Korean", "vi": "Vietnamese", "ar": "Arabic",
}


# Combined display-name map: every code any tab can show. Shared codes have
# identical labels in the dicts, so the merge is conflict-free. Handlers that
# do not know which engine produced a menu label use these two helpers instead
# of SRT_LANG_NAMES/SRT_LANG_CODE_FROM_DISPLAY (which only cover the Whisper
# subset and would silently collapse "Cantonese" to auto-detect).
LANG_NAMES_ALL = dict(SRT_LANG_NAMES)
LANG_NAMES_ALL.update(QWEN_LANG_NAMES)
LANG_NAMES_ALL.update(COHERE_LANG_NAMES)

LANG_CODE_FROM_DISPLAY_ALL = {v: k for k, v in LANG_NAMES_ALL.items()}


def lang_display(code, default=None):
    """Display label for a language code (any engine), or `default`."""
    try:
        key = str(code or "").strip().lower()
    except Exception:
        key = ""
    if not key:
        return default
    return LANG_NAMES_ALL.get(key, default)


def lang_code_from_display(value, default="auto"):
    """Language code for a menu label (any engine), or `default`."""
    try:
        text = str(value or "").strip()
    except Exception:
        return default
    if not text:
        return default
    if text in LANG_CODE_FROM_DISPLAY_ALL:
        return LANG_CODE_FROM_DISPLAY_ALL[text]
    # Tolerate a caller passing a code instead of a label.
    low = text.lower()
    if low in LANG_NAMES_ALL:
        return low
    return default

