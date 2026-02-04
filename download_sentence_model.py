"""Download the sentence-transformers model to a local folder (avoids HF cache symlink issues on Windows)."""
import os
import shutil

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WORKAROUND", "1")

script_dir = os.path.dirname(os.path.abspath(__file__))
local_dir = os.path.join(script_dir, "sentence_model_roberta")

# Remove incomplete previous download
if os.path.isdir(local_dir):
    print(f"Removing previous download: {local_dir}")
    shutil.rmtree(local_dir, ignore_errors=True)
os.makedirs(local_dir, exist_ok=True)

print("Downloading sentence-transformers/all-roberta-large-v1 to local folder...")
from huggingface_hub import snapshot_download
snapshot_download(
    "sentence-transformers/all-roberta-large-v1",
    local_dir=local_dir,
)
print("Verifying load...")
from sentence_transformers import SentenceTransformer
SentenceTransformer(local_dir)
print("Done. Model is at:", local_dir)
print("The MCP server will use this folder automatically for clipsai_find_clips.")
