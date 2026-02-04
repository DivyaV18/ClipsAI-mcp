"""Download the faster-whisper model used by ClipsAI/WhisperX (one-time)."""
import os
import sys

# Use real files, not symlinks (Windows often can't open HF symlinked model.bin)
os.environ["HF_HUB_DISABLE_SYMLINKS_WORKAROUND"] = "1"
os.environ.setdefault("CT2_CUDA", "0")
os.environ.setdefault("CT2_HIP", "0")

# Create ROCm stub dirs if needed
for _p in sys.path:
    if "site-packages" in _p and os.path.isdir(_p):
        for _name in ("_rocm_sdk_core", "_rocm_sdk_libraries_custom"):
            os.makedirs(os.path.join(_p, _name, "bin"), exist_ok=True)
        break

# Download to a local folder with real files (no symlinks) so ctranslate2 can open model.bin
script_dir = os.path.dirname(os.path.abspath(__file__))
local_model_dir = os.path.join(script_dir, "whisper_model_tiny")
os.makedirs(local_model_dir, exist_ok=True)

print("Downloading faster-whisper-tiny to local folder (real files, no symlinks)...")
from huggingface_hub import snapshot_download
snapshot_download("Systran/faster-whisper-tiny", local_dir=local_model_dir)
print("Loading model to verify...")
from faster_whisper import WhisperModel
model = WhisperModel(local_model_dir, device="cpu", compute_type="int8")
print("Done. Model is at:", local_model_dir)
print("The ClipsAI MCP server will use this folder automatically when you run it.")
