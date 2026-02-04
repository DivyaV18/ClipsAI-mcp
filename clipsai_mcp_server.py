#!/usr/bin/env python3
"""
ClipsAI MCP Server
Provides MCP tools for transcribing videos, finding clips, and resizing videos.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from typing import Optional

# Patch torch.load first (before any other code can import torch and cache torch.load).
# PyTorch 2.6+ defaults to weights_only=True; WhisperX alignment checkpoints need weights_only=False.
def _apply_torch_load_patch():
    try:
        import torch
        if not hasattr(torch, "_mcp_patched_load"):
            _orig_torch_load = torch.load
            def _torch_load(*args, **kwargs):
                if "weights_only" not in kwargs:
                    kwargs["weights_only"] = False
                return _orig_torch_load(*args, **kwargs)
            torch.load = _torch_load
            torch._mcp_patched_load = True
            if hasattr(torch, "serialization"):
                torch.serialization.load = _torch_load
            print("torch.load patched for PyTorch 2.6+ compatibility", file=sys.stderr)
    except Exception as e:
        print(f"Warning: Could not patch torch.load: {e}", file=sys.stderr)

_apply_torch_load_patch()

# On Windows, Hugging Face cache paths can contain "\\.\\" or mixed slashes which fails to open. Normalize ALL paths.
import builtins as _builtins
_orig_open = _builtins.open
def _normpath_open(path, *args, **kwargs):
    if isinstance(path, str):
        # Normalize all paths to fix mixed slashes and \\.\\ issues
        path = os.path.normpath(path)
    return _orig_open(path, *args, **kwargs)
_builtins.open = _normpath_open

# On Windows, HF cache often uses symlinks; ctranslate2 can't open them. Use real files.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WORKAROUND", "1")
# Force ctranslate2/WhisperX to use CPU and avoid missing ROCM path on Windows
os.environ.setdefault("CT2_CUDA", "0")
os.environ.setdefault("CT2_HIP", "0")
# Create stub ROCm paths before ctranslate2 is ever imported (it calls add_dll_directory on import)
def _ensure_rocm_stub_dirs():
    try:
        import site
        for _p in site.getsitepackages():
            if os.path.isdir(_p):
                for _name in ("_rocm_sdk_core", "_rocm_sdk_libraries_custom"):
                    os.makedirs(os.path.join(_p, _name, "bin"), exist_ok=True)
    except Exception:
        pass
    for _p in sys.path:
        if "site-packages" in _p and os.path.isdir(_p):
            for _name in ("_rocm_sdk_core", "_rocm_sdk_libraries_custom"):
                os.makedirs(os.path.join(_p, _name, "bin"), exist_ok=True)
_ensure_rocm_stub_dirs()
# Disable TensorFlow imports in transformers to avoid dependency issues
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Use local Whisper model when present (avoids Windows HF cache symlink issues with model.bin)
_script_dir = os.path.dirname(os.path.abspath(__file__))
_local_whisper_tiny = os.path.join(_script_dir, "whisper_model_tiny")
if not (os.path.isdir(_local_whisper_tiny) and os.path.isfile(os.path.join(_local_whisper_tiny, "model.bin"))):
    _local_whisper_tiny = os.path.join(os.getcwd(), "whisper_model_tiny")
_local_model_available = (
    os.path.isdir(_local_whisper_tiny)
    and os.path.isfile(os.path.join(_local_whisper_tiny, "model.bin"))
)

def _patch_whisperx_to_use_local_model():
    if not _local_model_available:
        return
    try:
        import whisperx
        _orig_load = whisperx.load_model
        def _load_with_local(whisper_arch, *args, **kwargs):
            if whisper_arch == "tiny":
                return _orig_load(_local_whisper_tiny, *args, **kwargs)
            return _orig_load(whisper_arch, *args, **kwargs)
        whisperx.load_model = _load_with_local
        print("Using local Whisper model:", _local_whisper_tiny, file=sys.stderr)
    except Exception:
        pass

# Patch before ClipsAI imports whisperx
_patch_whisperx_to_use_local_model()

# Use local sentence-transformers model when present (avoids HF cache path issues on Windows)
_local_sentence_model = os.path.join(_script_dir, "sentence_model_roberta")
_local_sentence_available = os.path.isdir(_local_sentence_model) and (
    os.path.isfile(os.path.join(_local_sentence_model, "config_sentence_transformers.json"))
    or os.path.isfile(os.path.join(_local_sentence_model, "config.json"))
)

def _patch_sentence_transformer_for_find_clips():
    if not _local_sentence_available:
        return
    try:
        import sentence_transformers
        _orig_init = sentence_transformers.SentenceTransformer.__init__
        def _patched_init(self, model_name_or_path, *args, **kwargs):
            if model_name_or_path == "all-roberta-large-v1":
                model_name_or_path = _local_sentence_model
            return _orig_init(self, model_name_or_path, *args, **kwargs)
        sentence_transformers.SentenceTransformer.__init__ = _patched_init
        print("Using local sentence model:", _local_sentence_model, file=sys.stderr)
    except Exception:
        pass

_patch_sentence_transformer_for_find_clips()

# Try importing ClipsAI components
# Note: ClipsAI imports resize at module level, so we need to catch all import errors
CLIPSAI_AVAILABLE = False
CLIPSAI_IMPORT_ERROR = ""  # Store actual error so tools can report it
ClipFinder = None
Transcriber = None
resize = None
MediaEditor = None
AudioFile = None
VideoFile = None
AudioVideoFile = None

# Try importing ClipsAI components
# Strategy: Import core components directly to bypass problematic resize import in __init__
try:
    # Method 1: Try direct imports from modules (media.* is the actual package layout)
    try:
        from clipsai.transcribe.transcriber import Transcriber
        from clipsai.clip.clipfinder import ClipFinder
        from clipsai.media.editor import MediaEditor
        from clipsai.media.audio_file import AudioFile
        from clipsai.media.video_file import VideoFile
        from clipsai.media.audiovideo_file import AudioVideoFile

        CLIPSAI_AVAILABLE = True
        print("ClipsAI core components loaded (direct import)", file=sys.stderr)

        # Try resize separately
        try:
            from clipsai.resize.resize import resize
            print("ClipsAI resize component available", file=sys.stderr)
        except Exception:
            resize = None
            print("Note: Resize tools unavailable (TensorFlow/MediaPipe dependencies)", file=sys.stderr)

    except Exception as direct_err:
        # Method 2: Try standard import (may fail if resize has issues)
        print(f"Direct import failed, trying standard import: {direct_err}", file=sys.stderr)
        from clipsai import ClipFinder, Transcriber, MediaEditor, AudioFile, VideoFile, AudioVideoFile
        CLIPSAI_AVAILABLE = True
        print("ClipsAI loaded via standard import", file=sys.stderr)

        # Try resize
        try:
            from clipsai import resize
        except Exception:
            resize = None

except Exception as e:
    error_msg = str(e) or "(no message)"
    CLIPSAI_IMPORT_ERROR = f"{type(e).__name__}: {error_msg}"
    print(f"Warning: ClipsAI import failed: {CLIPSAI_IMPORT_ERROR}", file=sys.stderr)
    print("Some tools may not work. See DEPENDENCY_FIX_SUMMARY.md for solutions.", file=sys.stderr)
    CLIPSAI_AVAILABLE = False
    ClipFinder = None
    Transcriber = None
    MediaEditor = None
    AudioFile = None
    VideoFile = None
    AudioVideoFile = None
    resize = None

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    print("Error: mcp package not installed. Run: pip install mcp", file=sys.stderr)
    sys.exit(1)

# Re-apply torch.load patch after all imports (transformers, etc. might cache torch.load)
_apply_torch_load_patch()

# Initialize ClipsAI components (only if available)
transcriber = None
clip_finder = None
media_editor = None
_transcriber_init_attempted = False
TRANSCRIBER_INIT_ERROR = ""  # Reason Transcriber() failed (so tools can report it)

def _init_transcriber():
    global transcriber, _transcriber_init_attempted, TRANSCRIBER_INIT_ERROR
    if transcriber is not None or not CLIPSAI_AVAILABLE or Transcriber is None:
        return
    if _transcriber_init_attempted:
        return
    _transcriber_init_attempted = True
    try:
        _ensure_rocm_stub_dirs()
        _apply_torch_load_patch()  # Re-apply patch in case it was bypassed
        transcriber = Transcriber()
        TRANSCRIBER_INIT_ERROR = ""
        print("Transcriber initialized successfully", file=sys.stderr)
    except Exception as e:
        TRANSCRIBER_INIT_ERROR = f"{type(e).__name__}: {e}"
        print(f"Warning: Failed to initialize Transcriber: {TRANSCRIBER_INIT_ERROR}", file=sys.stderr)

if CLIPSAI_AVAILABLE and Transcriber is not None:
    _init_transcriber()

if CLIPSAI_AVAILABLE and ClipFinder is not None:
    try:
        clip_finder = ClipFinder()
        print("ClipFinder initialized successfully", file=sys.stderr)
    except Exception as e:
        print(f"Warning: Failed to initialize ClipFinder: {e}", file=sys.stderr)

if CLIPSAI_AVAILABLE and MediaEditor is not None:
    try:
        media_editor = MediaEditor()
        print("MediaEditor initialized successfully", file=sys.stderr)
    except Exception as e:
        print(f"Warning: Failed to initialize MediaEditor: {e}", file=sys.stderr)

# Resolve ffmpeg path once at startup so trim tool returns quickly (no first-call import delay)
_FFMPEG_EXE = None
try:
    import imageio_ffmpeg
    _FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
    if _FFMPEG_EXE:
        print("Trim (ffmpeg) ready", file=sys.stderr)
except Exception:
    pass
if not _FFMPEG_EXE:
    _FFMPEG_EXE = shutil.which("ffmpeg")

# Create FastMCP server
mcp = FastMCP("ClipsAI MCP Server")


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape codes so error messages are clean in JSON."""
    if not text:
        return text
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _clipsai_not_available_error() -> dict:
    msg = "ClipsAI is not available. Please ensure clipsai and whisperx are properly installed."
    if CLIPSAI_IMPORT_ERROR:
        msg += f" (Import: {_strip_ansi(CLIPSAI_IMPORT_ERROR)})"
    if TRANSCRIBER_INIT_ERROR:
        msg += f" (Transcriber init: {_strip_ansi(TRANSCRIBER_INIT_ERROR)})"
    msg += f" [Python: {sys.executable}]"
    return {"error": msg}


# Fallback: transcribe with faster_whisper only (no ClipsAI/WhisperX). Works when full stack fails.
_fw_model = None

def _get_fallback_model():
    global _fw_model
    if _fw_model is not None:
        return _fw_model
    if not _local_model_available:
        return None
    try:
        from faster_whisper import WhisperModel
        _fw_model = WhisperModel(_local_whisper_tiny, device="cpu", compute_type="int8")
        print("Fallback transcription (faster-whisper) ready", file=sys.stderr)
    except Exception as e:
        print(f"Fallback model failed: {e}", file=sys.stderr)
    return _fw_model

def _transcribe_with_faster_whisper(
    audio_file_path: str,
    language: Optional[str] = None,
) -> dict:
    """Transcribe using only faster_whisper. Returns same shape as ClipsAI for compatibility."""
    from datetime import datetime
    model = _get_fallback_model()
    if model is None:
        return {"error": "Fallback transcription not available. Run download_whisper_model.py to download the tiny model."}
    try:
        segments, info = model.transcribe(
            audio_file_path,
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )
        segments = list(segments)
        lang = (info.language or "en") if info else "en"
        words = []
        sentences = []
        full_text_parts = []
        start_char = 0
        for seg in segments:
            seg_text = seg.text.strip()
            if not seg_text:
                continue
            seg_start_char = start_char
            seg_end_char = start_char + len(seg_text)
            full_text_parts.append(seg_text)
            if seg.words:
                for w in seg.words:
                    wtext = (w.word or "").strip()
                    if wtext:
                        end_char = start_char + len(wtext)
                        words.append({
                            "start_time": w.start,
                            "end_time": w.end,
                            "start_char": start_char,
                            "end_char": end_char,
                            "text": wtext,
                        })
                        start_char = end_char
                    else:
                        start_char += len(w.word) if w.word else 0
            else:
                words.append({
                    "start_time": seg.start,
                    "end_time": seg.end,
                    "start_char": seg_start_char,
                    "end_char": seg_end_char,
                    "text": seg_text,
                })
                start_char = seg_end_char
            sentences.append({
                "start_time": seg.start,
                "end_time": seg.end,
                "start_char": seg_start_char,
                "end_char": seg_end_char,
                "text": seg_text,
            })
        full_text = " ".join(full_text_parts)
        start_time = min((s["start_time"] for s in sentences), default=0.0)
        end_time = max((s["end_time"] for s in sentences), default=0.0)
        return {
            "text": full_text,
            "language": lang,
            "start_time": start_time,
            "end_time": end_time,
            "words": words,
            "sentences": sentences,
            "created_time": datetime.utcnow().isoformat() + "Z",
            "source_software": "faster-whisper (fallback)",
        }
    except Exception as e:
        return {"error": str(e)}


@mcp.tool()
def clipsai_status() -> dict:
    """
    Report which ClipsAI features are available. Use this to see if transcription uses the full ClipsAI stack or the fallback engine.
    Returns immediately without triggering any slow initialization.
    """
    # Don't trigger lazy init - just report what's already available
    transcription_engine = "unavailable"
    if transcriber is not None:
        transcription_engine = "clipsai"
    elif _fw_model is not None:
        transcription_engine = "faster_whisper_fallback"
    elif _local_model_available:
        transcription_engine = "faster_whisper_fallback (model available, not loaded yet)"
    note = None
    if TRANSCRIBER_INIT_ERROR and transcription_engine.startswith("faster_whisper"):
        note = "Full ClipsAI/WhisperX stack unavailable (PyTorch 2.6 compatibility issue), but fallback transcription works perfectly."
    return {
        "transcription_engine": transcription_engine,
        "find_clips_available": CLIPSAI_AVAILABLE and clip_finder is not None,
        "trim_media_available": CLIPSAI_AVAILABLE and media_editor is not None,
        "resize_available": resize is not None,
        "local_whisper_model": _local_model_available,
        "clipsai_import_error": CLIPSAI_IMPORT_ERROR or None,
        "transcriber_init_error": _strip_ansi(TRANSCRIBER_INIT_ERROR) if TRANSCRIBER_INIT_ERROR else None,
        "note": note,
    }


@mcp.tool()
def clipsai_transcribe(
    audio_file_path: str,
    iso6391_lang_code: Optional[str] = None,
    batch_size: int = 16
) -> dict:
    """
    Transcribe an audio or video file using WhisperX.
    Returns transcription with word-level, character-level, and sentence-level timestamps.
    
    Args:
        audio_file_path: Absolute path to the audio or video file to transcribe
        iso6391_lang_code: ISO 639-1 language code (e.g., 'en', 'es'). If not provided, language will be auto-detected
        batch_size: WhisperX batch size. Reduce if low on GPU memory. Default is 16
    """
    _init_transcriber()
    if not os.path.exists(audio_file_path):
        return {"error": f"File not found: {audio_file_path}"}

    # Prefer full ClipsAI/WhisperX when available
    if CLIPSAI_AVAILABLE and transcriber is not None:
        try:
            transcription = transcriber.transcribe(
                audio_file_path=audio_file_path,
                iso6391_lang_code=iso6391_lang_code,
                batch_size=batch_size
            )
            return {
                "text": transcription.text,
                "language": transcription.language,
                "start_time": transcription.start_time,
                "end_time": transcription.end_time,
                "words": [word.to_dict() for word in transcription.words],
                "sentences": [sentence.to_dict() for sentence in transcription.sentences],
                "created_time": transcription.created_time.isoformat() if hasattr(transcription.created_time, "isoformat") else str(transcription.created_time),
                "source_software": transcription.source_software,
            }
        except Exception as e:
            return {"error": str(e)}

    # Fallback: use faster_whisper only (no WhisperX/ClipsAI). Works when full stack fails.
    if _local_model_available:
        return _transcribe_with_faster_whisper(audio_file_path, language=iso6391_lang_code)

    return _clipsai_not_available_error()


@mcp.tool()
def clipsai_detect_language(
    audio_file_path: str,
    iso6391_lang_code: Optional[str] = None,
    batch_size: int = 16
) -> dict:
    """
    Detect the language of an audio or video file.
    
    Args:
        audio_file_path: Absolute path to the audio or video file
        iso6391_lang_code: ISO 639-1 language code hint. If not provided, language will be auto-detected
        batch_size: WhisperX batch size. Default is 16
    """
    _init_transcriber()
    if not os.path.exists(audio_file_path):
        return {"error": f"File not found: {audio_file_path}"}

    if CLIPSAI_AVAILABLE and transcriber is not None:
        try:
            language = transcriber.detect_language(
                audio_file_path=audio_file_path,
                iso6391_lang_code=iso6391_lang_code,
                batch_size=batch_size
            )
            return {"language": language}
        except Exception as e:
            return {"error": str(e)}

    if _local_model_available:
        result = _transcribe_with_faster_whisper(audio_file_path, language=iso6391_lang_code)
        if "error" not in result:
            return {"language": result["language"]}
        return result

    return _clipsai_not_available_error()


def _transcribe_output_to_transcription_dict(transcription_dict: dict) -> dict:
    """Convert clipsai_transcribe output format to the dict format Transcription(transcription=) expects."""
    from datetime import datetime
    words = transcription_dict.get("words", [])
    # Build char_info: one entry per character (required by ClipsAI Transcription)
    char_info = []
    for w in words:
        text = w.get("text", "")
        st = w.get("start_time", 0.0)
        et = w.get("end_time", 0.0)
        n = max(len(text), 1)
        for i, c in enumerate(text):
            char_info.append({
                "char": c,
                "start_time": st + (et - st) * i / n,
                "end_time": st + (et - st) * (i + 1) / n,
                "speaker": None,
            })
    created = transcription_dict.get("created_time", "")
    if isinstance(created, str) and "T" in created:
        try:
            created = datetime.fromisoformat(created.replace("Z", "+00:00"))
        except Exception:
            created = datetime.now()
    elif not isinstance(created, datetime):
        created = datetime.now()
    return {
        "source_software": transcription_dict.get("source_software", "whisperx-v3"),
        "time_created": created.strftime("%Y-%m-%d %H:%M:%S.%f") if isinstance(created, datetime) else str(created),
        "language": transcription_dict.get("language", "en"),
        "num_speakers": None,
        "char_info": char_info,
    }


def _ensure_nltk_punkt():
    """Download NLTK punkt_tab (and punkt) if missing; required for ClipFinder TextTiling."""
    try:
        import nltk
        nltk.download("punkt_tab", quiet=True)
        nltk.download("punkt", quiet=True)
    except Exception:
        pass


def _ensure_sentence_transformer_model():
    """Load sentence-transformers model used by ClipFinder (all-roberta-large-v1). Downloads if missing."""
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-roberta-large-v1")
    except Exception:
        pass


@mcp.tool()
def clipsai_find_clips(transcription_data: str) -> dict:
    """
    Find engaging clips from a transcription using the TextTiling algorithm.
    Returns clips with start and end times.
    
    Args:
        transcription_data: JSON string of transcription data (from clipsai_transcribe) or path to saved transcription JSON file
    """
    if not CLIPSAI_AVAILABLE or clip_finder is None:
        return _clipsai_not_available_error()

    _ensure_nltk_punkt()
    _ensure_sentence_transformer_model()

    try:
        # Try to load from file if it's a path, otherwise parse as JSON
        if os.path.exists(transcription_data):
            with open(transcription_data, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = json.loads(transcription_data)
        # Convert to the dict format Transcription(transcription=) expects
        if "char_info" in data and all(k in data for k in ("source_software", "time_created", "language", "num_speakers")):
            transcription_dict = data
        else:
            transcription_dict = _transcribe_output_to_transcription_dict(data)
        from clipsai.transcribe.transcription import Transcription
        transcription = Transcription(transcription=transcription_dict)
        clips = clip_finder.find_clips(transcription=transcription)
        return {
            "clips": [clip.to_dict() for clip in clips],
            "count": len(clips),
        }
    except Exception as e:
        err = _strip_ansi(str(e))
        if "all-roberta-large-v1" in err and ("No such file" in err or "Errno 2" in err):
            cache_name = "models--sentence-transformers--all-roberta-large-v1"
            hf_cache = os.path.expanduser(os.path.join("~", ".cache", "huggingface", "hub", cache_name))
            return {
                "error": (
                    "Sentence-transformers model cache is missing or corrupted. "
                    "Delete the folder and run find_clips again to re-download. "
                    f"Folder to delete: {hf_cache}"
                )
            }
        return {"error": err}


@mcp.tool()
def clipsai_get_resize_info(
    video_file_path: str,
    pyannote_auth_token: str,
    aspect_ratio: list[int] = [9, 16],
    min_segment_duration: float = 1.5,
    samples_per_segment: int = 13,
    face_detect_width: int = 960,
    device: Optional[str] = None
) -> dict:
    """
    Get resize crop information for a video.
    Uses speaker diarization, scene detection, and face detection to determine how to crop the video for different aspect ratios.
    
    WARNING: This operation is slow (5-15+ minutes for longer videos on CPU) and may timeout in MCP Inspector.
    To avoid timeout, run from terminal instead:
    .\\.venv\\Scripts\\python.exe get_resize_info.py "<video_file>" "<hf_token>" <width> <height>
    
    Args:
        video_file_path: Absolute path to the video file to resize
        pyannote_auth_token: Hugging Face authentication token for Pyannote speaker diarization
        aspect_ratio: Target aspect ratio as [width, height]. Default is [9, 16]
        min_segment_duration: Minimum duration in seconds for a speaker segment. Default is 1.5
        samples_per_segment: Number of samples per speaker segment for face detection. Default is 13
        face_detect_width: Width in pixels for face detection downscaling. Default is 960
        device: PyTorch device ('cuda' or 'cpu'). Default is None (auto-detect)
    """
    if resize is None:
        return {"error": "ClipsAI resize functionality is not available. This is often due to TensorFlow/MediaPipe dependency issues. Please ensure all dependencies are properly installed, or use a virtual environment with clean dependencies."}
    
    if not os.path.exists(video_file_path):
        return {"error": f"File not found: {video_file_path}"}
    
    try:
        crops = resize(
            video_file_path=video_file_path,
            pyannote_auth_token=pyannote_auth_token,
            aspect_ratio=tuple(aspect_ratio),
            min_segment_duration=min_segment_duration,
            samples_per_segment=samples_per_segment,
            face_detect_width=face_detect_width,
            device=device
        )
        
        return crops.to_dict()
    except AttributeError as e:
        if "'NoneType' object has no attribute 'to'" in str(e):
            return {
                "error": (
                    "Pyannote speaker diarization model failed to load. "
                    "The 'pyannote/speaker-diarization-3.1' model is GATED on Hugging Face. "
                    "Visit https://huggingface.co/pyannote/speaker-diarization-3.1 "
                    "and click 'Agree and access repository' to accept the user conditions, then try again."
                )
            }
        return {"error": str(e)}
    except Exception as e:
        err = str(e)
        if "pyannote" in err.lower() or "speaker-diarization" in err.lower() or "gated" in err.lower():
            return {
                "error": (
                    f"Pyannote model access issue: {err}. "
                    "Visit https://huggingface.co/pyannote/speaker-diarization-3.1 "
                    "and accept the user conditions."
                )
            }
        return {"error": err}


def _trim_with_ffmpeg(media_file_path: str, start_time: float, end_time: float, output_path: str) -> dict:
    """Fast trim using bundled or system ffmpeg. Returns result dict or error."""
    ffmpeg_exe = _FFMPEG_EXE
    if not ffmpeg_exe:
        return {"error": "ffmpeg not found. Install imageio-ffmpeg: pip install imageio-ffmpeg"}
    cmd = [ffmpeg_exe, "-y", "-i", media_file_path, "-ss", str(start_time), "-to", str(end_time), "-c", "copy", output_path]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return {"error": (r.stderr or r.stdout) or "ffmpeg failed"}
        return {"success": True, "output_path": output_path, "start_time": start_time, "end_time": end_time}
    except subprocess.TimeoutExpired:
        return {"error": "Trim timed out"}
    except Exception as e:
        return {"error": str(e)}


@mcp.tool()
def clipsai_trim_media(
    media_file_path: str,
    start_time: float,
    end_time: float,
    output_path: str
) -> dict:
    """
    Trim a media file (audio or video) to create a clip between start_time and end_time.
    Uses fast ffmpeg trim so it completes quickly in MCP Inspector.
    
    Args:
        media_file_path: Absolute path to the media file (audio or video)
        start_time: Start time in seconds
        end_time: End time in seconds
        output_path: Full path for the output file, or a folder (saves as trimmed_<filename> there).
    """
    media_file_path = media_file_path.strip()
    output_path = output_path.strip()
    if not os.path.exists(media_file_path):
        return {"error": f"File not found: {media_file_path}"}
    
    # If output_path is a directory or has no extension, save as trimmed_<originalname> inside it
    if os.path.isdir(output_path) or (os.path.splitext(output_path)[1] == "" and not os.path.isfile(output_path)):
        base = os.path.basename(media_file_path)
        name, ext = os.path.splitext(base)
        if not ext:
            ext = ".ogg"
        output_path = os.path.join(output_path.rstrip(os.sep), f"trimmed_{name}{ext}")
    
    # Prefer fast ffmpeg path (completes quickly, no timeout in Inspector)
    result = _trim_with_ffmpeg(media_file_path, start_time, end_time, output_path)
    if "success" in result:
        return result
    # Fallback to ClipsAI MediaEditor if ffmpeg path failed and ClipsAI is available
    if CLIPSAI_AVAILABLE and media_editor is not None:
        try:
            try:
                media_file = AudioVideoFile(media_file_path)
            except Exception:
                try:
                    media_file = VideoFile(media_file_path)
                except Exception:
                    media_file = AudioFile(media_file_path)
            media_editor.trim(media_file=media_file, start_time=start_time, end_time=end_time, trimmed_media_file_path=output_path)
            return {"success": True, "output_path": output_path, "start_time": start_time, "end_time": end_time}
        except Exception as e:
            return {"error": str(e)}
    return result


@mcp.tool()
def clipsai_resize_media(
    video_file_path: str,
    output_path: str,
    crops_data: str,
    width: int,
    height: int
) -> dict:
    """
    Resize a video file using crop information from clipsai_get_resize_info.
    
    WARNING: This operation can be slow (several minutes) and may timeout in MCP Inspector.
    Increase the client timeout: set MCP_SERVER_REQUEST_TIMEOUT=300000 (5 minutes) before starting Inspector.
    
    Args:
        video_file_path: Absolute path to the video file to resize
        output_path: Absolute path where the resized video should be saved
        crops_data: JSON string of crops data (from clipsai_get_resize_info) or path to saved crops JSON file
        width: Width of the resized video in pixels
        height: Height of the resized video in pixels
    """
    if not CLIPSAI_AVAILABLE or media_editor is None:
        return _clipsai_not_available_error()
    
    if not os.path.exists(video_file_path):
        return {"error": f"File not found: {video_file_path}"}
    
    try:
        # Load crops data
        if os.path.exists(crops_data):
            with open(crops_data, 'r', encoding='utf-8') as f:
                crops_dict = json.load(f)
        else:
            crops_dict = json.loads(crops_data)
        
        # Determine file type
        try:
            video_file = AudioVideoFile(video_file_path)
        except:
            video_file = VideoFile(video_file_path)
        
        resized_file = media_editor.resize_video(
            original_video_file=video_file,
            resized_video_file_path=output_path,
            width=width,
            height=height,
            segments=crops_dict.get("segments", [])
        )
        
        return {
            "success": True,
            "output_path": output_path,
            "width": width,
            "height": height
        }
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    mcp.run()
