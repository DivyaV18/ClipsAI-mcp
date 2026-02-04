r"""
Download Pyannote speaker-diarization-3.1 model (gated repository).
Usage: .\.venv\Scripts\python.exe download_pyannote_model.py <hf_token>
Example: .\.venv\Scripts\python.exe download_pyannote_model.py "hf_your_token"
"""
import os
import shutil
import sys

if len(sys.argv) < 2:
    print("Usage: download_pyannote_model.py <hf_token>", file=sys.stderr)
    print("Example: download_pyannote_model.py hf_your_token", file=sys.stderr)
    sys.exit(1)

hf_token = sys.argv[1]

# Immediate output to confirm script is running
print("Script started...", file=sys.stderr)
print(f"Token received: {hf_token[:10]}...", file=sys.stderr)
sys.stderr.flush()

# Setup environment
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WORKAROUND", "1")
os.environ.setdefault("CT2_CUDA", "0")
os.environ.setdefault("CT2_HIP", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["HF_TOKEN"] = hf_token
os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
# Disable proxy to avoid connection issues
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)
os.environ.pop("NO_PROXY", None)
os.environ.pop("no_proxy", None)

# Patch torch.load
try:
    import torch
    _orig_load = torch.load
    def _patched_load(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)
    torch.load = _patched_load
    if hasattr(torch, "serialization"):
        torch.serialization.load = _patched_load
except Exception:
    pass

# Patch open for Windows paths - CRITICAL FIX for \\.cache issue
# The error shows: 'C:\\Users\\divya\\.cache\\torch\\...'
# In Python repr, \\ means a single backslash, so the actual string has \\.cache
# We need to convert \\.cache to \.cache (backslash-backslash-dot -> backslash-dot)
import builtins
_orig_open = builtins.open
def _norm_open(path, *args, **kwargs):
    if isinstance(path, str):
        original_path = path
        # Fix \\.cache -> \.cache (backslash-backslash-dot -> backslash-dot)
        # Try multiple patterns to catch all variations
        if "\\\\.cache" in path:
            path = path.replace("\\\\.cache", "\\.cache")
        if "\\\\.torch" in path:
            path = path.replace("\\\\.torch", "\\.torch")
        # Also try regex for any backslash-backslash-dot pattern
        import re
        path = re.sub(r'\\\\(\.)', r'\\\1', path)
        path = path.replace("\\.\\", "\\")
        # Normalize
        path = os.path.normpath(path)
        # Debug: print if path changed
        if path != original_path and "cache" in path.lower():
            print(f"DEBUG: Normalized path: {original_path} -> {path}", file=sys.stderr)
    return _orig_open(path, *args, **kwargs)
builtins.open = _norm_open

# ROCm stubs
for _p in sys.path:
    if "site-packages" in _p and os.path.isdir(_p):
        for _name in ("_rocm_sdk_core", "_rocm_sdk_libraries_custom"):
            os.makedirs(os.path.join(_p, _name, "bin"), exist_ok=True)
        break

print("", file=sys.stderr)
print("Downloading Pyannote speaker-diarization-3.1 model...", file=sys.stderr)
print("(This is a gated repository - ensure you've accepted terms at:", file=sys.stderr)
print(" https://huggingface.co/pyannote/speaker-diarization-3.1)", file=sys.stderr)
print("", file=sys.stderr)
sys.stderr.flush()

try:
    # Step 1: Authenticate
    print("Step 1: Authenticating with Hugging Face...", file=sys.stderr)
    from huggingface_hub import login, snapshot_download, hf_hub_download
    import shutil
    try:
        login(token=hf_token, add_to_git_credential=False)
        print("✓ Authenticated with Hugging Face", file=sys.stderr)
    except Exception as e:
        print(f"Note: Login attempt: {e}", file=sys.stderr)
    
    # Step 2: Use existing cache or download model files
    print("Step 2: Checking for existing cache or downloading model files...", file=sys.stderr)
    cache_base = os.path.normpath(os.path.expanduser("~/.cache/huggingface/hub"))
    potential_cache = os.path.join(cache_base, "models--pyannote--speaker-diarization-3.1", "snapshots")
    
    if os.path.exists(potential_cache):
        snapshots = [d for d in os.listdir(potential_cache) if os.path.isdir(os.path.join(potential_cache, d))]
        if snapshots:
            hf_cache_dir = os.path.join(potential_cache, snapshots[0])
            hf_cache_dir = os.path.normpath(hf_cache_dir)
            print(f"✓ Using existing cache: {hf_cache_dir}", file=sys.stderr)
        else:
            # Try to download
            print("No existing cache found, downloading...", file=sys.stderr)
            hf_cache_dir = snapshot_download(
                repo_id="pyannote/speaker-diarization-3.1",
                token=hf_token,
                local_files_only=False
            )
            hf_cache_dir = os.path.normpath(hf_cache_dir)
            print(f"✓ Downloaded to HF cache: {hf_cache_dir}", file=sys.stderr)
    else:
        # Download
        print("No existing cache found, downloading...", file=sys.stderr)
        hf_cache_dir = snapshot_download(
            repo_id="pyannote/speaker-diarization-3.1",
            token=hf_token,
            local_files_only=False
        )
        hf_cache_dir = os.path.normpath(hf_cache_dir)
        print(f"✓ Downloaded to HF cache: {hf_cache_dir}", file=sys.stderr)
    
    # Step 2b: Ensure config.yaml exists (download if missing)
    target_config = os.path.join(hf_cache_dir, "config.yaml")
    target_config = os.path.normpath(target_config)
    
    _temp_open = builtins.open
    builtins.open = _orig_open
    try:
        if os.path.exists(target_config):
            print(f"✓ config.yaml already exists: {target_config}", file=sys.stderr)
        else:
            print("Step 2b: Downloading config.yaml...", file=sys.stderr)
            # Try hf_hub_download first
            try:
                hf_config_path = hf_hub_download(
                    repo_id="pyannote/speaker-diarization-3.1",
                    filename="config.yaml",
                    token=hf_token,
                    local_files_only=False
                )
                hf_config_path = os.path.normpath(hf_config_path)
                if os.path.exists(hf_config_path) and hf_config_path != target_config:
                    shutil.copy2(hf_config_path, target_config)
                    print(f"✓ Copied config.yaml from: {hf_config_path}", file=sys.stderr)
                elif os.path.exists(hf_config_path):
                    print(f"✓ config.yaml already at target: {target_config}", file=sys.stderr)
                else:
                    raise FileNotFoundError(f"hf_hub_download returned non-existent path: {hf_config_path}")
            except Exception as e1:
                print(f"hf_hub_download failed: {e1}, trying direct download...", file=sys.stderr)
                # Fallback: direct download via requests
                try:
                    import requests
                    from requests.adapters import HTTPAdapter
                    from urllib3.util.retry import Retry
                    
                    session = requests.Session()
                    session.proxies = {}
                    retry_strategy = Retry(total=3, backoff_factor=1)
                    adapter = HTTPAdapter(max_retries=retry_strategy)
                    session.mount("http://", adapter)
                    session.mount("https://", adapter)
                    
                    config_url = f"https://huggingface.co/pyannote/speaker-diarization-3.1/resolve/main/config.yaml"
                    headers = {"Authorization": f"Bearer {hf_token}"}
                    
                    response = session.get(config_url, headers=headers, timeout=30, proxies={})
                    response.raise_for_status()
                    
                    with open(target_config, 'wb') as f:
                        f.write(response.content)
                    print(f"✓ Downloaded config.yaml directly to: {target_config}", file=sys.stderr)
                except Exception as e2:
                    print(f"Direct download also failed: {e2}", file=sys.stderr)
                    raise Exception(f"Could not download config.yaml. Tried hf_hub_download and direct download. Last error: {e2}")
            
            # Final verification
            if not os.path.exists(target_config):
                raise FileNotFoundError(f"config.yaml not found after download at {target_config}")
            print(f"✓ Verified config.yaml exists: {target_config}", file=sys.stderr)
    finally:
        builtins.open = _temp_open
    
    # Step 3: Copy files from HF cache to Pyannote cache
    print("Step 3: Copying files to Pyannote cache...", file=sys.stderr)
    
    # Extract snapshot hash from HF cache path
    parts = hf_cache_dir.split(os.sep)
    snapshot_hash = None
    for i, part in enumerate(parts):
        if part == "snapshots" and i + 1 < len(parts):
            snapshot_hash = parts[i + 1]
            break
    
    if not snapshot_hash:
        raise ValueError("Could not determine snapshot hash")
    
    # Pyannote cache location
    pyannote_cache = os.path.normpath(os.path.expanduser("~/.cache/torch/pyannote"))
    pyannote_target = os.path.normpath(os.path.join(
        pyannote_cache,
        "models--pyannote--speaker-diarization-3.1",
        "snapshots",
        snapshot_hash
    ))
    
    # Temporarily disable patch to copy files
    _temp_open = builtins.open
    builtins.open = _orig_open
    try:
        # Remove target if exists (handle permission errors)
        if os.path.exists(pyannote_target):
            try:
                shutil.rmtree(pyannote_target)
            except PermissionError:
                print(f"Warning: Could not remove existing directory (may be in use), trying to copy anyway...", file=sys.stderr)
                # Try to remove read-only files
                import stat
                def remove_readonly(func, path, exc_info):
                    os.chmod(path, stat.S_IWRITE)
                    func(path)
                try:
                    shutil.rmtree(pyannote_target, onerror=remove_readonly)
                except Exception as e:
                    print(f"Warning: Could not remove directory: {e}, will try to copy anyway...", file=sys.stderr)
        
        # Ensure parent directory exists (handle permissions)
        parent_dir = os.path.dirname(pyannote_target)
        try:
            os.makedirs(parent_dir, exist_ok=True)
        except PermissionError:
            print(f"Warning: Could not create parent directory {parent_dir}, may already exist", file=sys.stderr)
        
        # Copy all files from HF cache to Pyannote cache
        if os.path.exists(pyannote_target):
            # Directory exists, check if config.yaml is there
            config_check = os.path.join(pyannote_target, "config.yaml")
            if os.path.exists(config_check):
                print(f"✓ Pyannote cache already exists with config.yaml: {pyannote_target}", file=sys.stderr)
            else:
                # Try to copy files individually (skip if permission denied)
                print(f"Target directory exists but missing files, copying...", file=sys.stderr)
                try:
                    for item in os.listdir(hf_cache_dir):
                        src = os.path.join(hf_cache_dir, item)
                        dst = os.path.join(pyannote_target, item)
                        if not os.path.exists(dst):
                            if os.path.isdir(src):
                                shutil.copytree(src, dst, dirs_exist_ok=True)
                            else:
                                shutil.copy2(src, dst)
                    print(f"✓ Copied missing files to Pyannote cache: {pyannote_target}", file=sys.stderr)
                except PermissionError as pe:
                    print(f"Warning: Permission denied copying files: {pe}", file=sys.stderr)
                    print(f"  Pyannote cache may be locked. Files may already be there.", file=sys.stderr)
        else:
            # Directory doesn't exist, try to create it
            try:
                # Try creating parent directories first with proper permissions
                import stat
                parent = os.path.dirname(pyannote_target)
                if not os.path.exists(parent):
                    os.makedirs(parent, mode=0o755, exist_ok=True)
                
                shutil.copytree(hf_cache_dir, pyannote_target, dirs_exist_ok=True)
                print(f"✓ Copied files to Pyannote cache: {pyannote_target}", file=sys.stderr)
            except (PermissionError, OSError) as pe:
                print(f"Warning: Could not copy to Pyannote cache due to permissions: {pe}", file=sys.stderr)
                print(f"  Pyannote may use HF cache directly. Continuing...", file=sys.stderr)
                # Set environment variable to use HF cache
                os.environ["PYANNOTE_CACHE"] = hf_cache_dir
                print(f"  Set PYANNOTE_CACHE={hf_cache_dir}", file=sys.stderr)
        
        # Ensure config.yaml is accessible (either in Pyannote cache or HF cache)
        config_path = os.path.join(pyannote_target, "config.yaml")
        config_path = os.path.normpath(config_path)
        hf_config_src = os.path.join(hf_cache_dir, "config.yaml")
        hf_config_src = os.path.normpath(hf_config_src)
        
        # Verify config.yaml exists in HF cache (it should from Step 2b)
        if not os.path.exists(hf_config_src):
            raise FileNotFoundError(f"config.yaml not found in HF cache at {hf_config_src}")
        
        # Try to copy to Pyannote cache if it doesn't exist there
        if os.path.exists(pyannote_target) and not os.path.exists(config_path):
            try:
                shutil.copy2(hf_config_src, config_path)
                print(f"✓ Copied config.yaml to: {config_path}", file=sys.stderr)
            except Exception as e:
                print(f"Warning: Could not copy config.yaml to Pyannote cache: {e}", file=sys.stderr)
                print(f"  Pyannote will use config.yaml from HF cache: {hf_config_src}", file=sys.stderr)
        
        # Final verification - check both locations
        if os.path.exists(config_path):
            print(f"✓ config.yaml verified at: {config_path}", file=sys.stderr)
        elif os.path.exists(hf_config_src):
            print(f"✓ config.yaml verified in HF cache: {hf_config_src}", file=sys.stderr)
            print(f"  Pyannote will use HF cache directly", file=sys.stderr)
        else:
            raise FileNotFoundError(f"config.yaml not found in either Pyannote cache ({config_path}) or HF cache ({hf_config_src})")
    finally:
        builtins.open = _temp_open
    
    # Step 4: Pre-download required sub-models
    print("Step 4: Downloading required sub-models...", file=sys.stderr)
    print("  Note: These models are gated - make sure you've accepted terms at:", file=sys.stderr)
    print("    - https://huggingface.co/pyannote/segmentation-3.0", file=sys.stderr)
    print("    - https://huggingface.co/pyannote/embedding", file=sys.stderr)
    print("", file=sys.stderr)
    
    from pyannote.audio import Model
    
    # The speaker-diarization model requires segmentation-3.0 and embedding models
    # Download them explicitly to ensure they're cached with proper authentication
    sub_models = [
        "pyannote/segmentation-3.0",
        "pyannote/embedding",
    ]
    
    # Temporarily disable patch for sub-model downloads
    _temp_open = builtins.open
    builtins.open = _orig_open
    
    # Import GatedRepoError for specific handling
    from huggingface_hub.errors import GatedRepoError
    
    gated_models = []
    downloaded_models = {}  # Store HF cache paths for copying
    try:
        for model_id in sub_models:
            print(f"  Downloading {model_id}...", file=sys.stderr)
            sys.stderr.flush()
            hf_cache_path = None
            try:
                # Try to download the model - this will fail if terms aren't accepted
                model = Model.from_pretrained(
                    model_id,
                    use_auth_token=hf_token
                )
                if model is None:
                    raise Exception(f"Model.from_pretrained returned None for {model_id}")
                print(f"  ✓ {model_id} downloaded successfully", file=sys.stderr)
                # Get the cache path from the model
                # The model was downloaded, so we need to find where it was cached
                hf_cache_path = snapshot_download(
                    repo_id=model_id,
                    token=hf_token,
                    local_files_only=True
                )
                hf_cache_path = os.path.normpath(hf_cache_path)
            except GatedRepoError as e:
                print(f"  ✗ {model_id} failed: Gated repository - terms not accepted", file=sys.stderr)
                gated_models.append(model_id)
            except Exception as e:
                err_str = str(e)
                if "gated" in err_str.lower() or "accept" in err_str.lower() or "403" in err_str or "not in the authorized list" in err_str:
                    print(f"  ✗ {model_id} failed: Gated repository - terms not accepted", file=sys.stderr)
                    gated_models.append(model_id)
                else:
                    # Try using snapshot_download as fallback
                    print(f"  Trying alternative download method for {model_id}...", file=sys.stderr)
                    try:
                        hf_cache_path = snapshot_download(
                            repo_id=model_id,
                            token=hf_token,
                            local_files_only=False
                        )
                        hf_cache_path = os.path.normpath(hf_cache_path)
                        print(f"  ✓ {model_id} downloaded via snapshot_download", file=sys.stderr)
                    except GatedRepoError:
                        print(f"  ✗ {model_id} failed: Gated repository - terms not accepted", file=sys.stderr)
                        gated_models.append(model_id)
                    except Exception as e2:
                        print(f"  ✗ {model_id} failed: {e2}", file=sys.stderr)
                        raise Exception(f"Could not download {model_id}: {e2}")
            
            # If download succeeded, store the cache path for copying
            # Resolve real path to handle symlinks
            if hf_cache_path:
                real_path = os.path.realpath(hf_cache_path)
                if os.path.exists(real_path):
                    downloaded_models[model_id] = real_path
                else:
                    print(f"  Warning: Cache path does not exist: {real_path}", file=sys.stderr)
        
        # Copy downloaded sub-models to Pyannote cache
        if downloaded_models:
            print("", file=sys.stderr)
            print("  Copying sub-models to Pyannote cache...", file=sys.stderr)
            for model_id, hf_cache_dir in downloaded_models.items():
                # Extract snapshot hash from HF cache path
                parts = hf_cache_dir.split(os.sep)
                snapshot_hash = None
                for i, part in enumerate(parts):
                    if part == "snapshots" and i + 1 < len(parts):
                        snapshot_hash = parts[i + 1]
                        break
                
                if not snapshot_hash:
                    print(f"  Warning: Could not determine snapshot hash for {model_id}, skipping copy", file=sys.stderr)
                    continue
                
                # Pyannote cache location
                pyannote_cache = os.path.normpath(os.path.expanduser("~/.cache/torch/pyannote"))
                model_name = model_id.replace("/", "--")
                pyannote_target = os.path.normpath(os.path.join(
                    pyannote_cache,
                    f"models--{model_name}",
                    "snapshots",
                    snapshot_hash
                ))
                
                try:
                    # Resolve real path to handle symlinks
                    real_hf_cache_dir = os.path.realpath(hf_cache_dir)
                    print(f"  Checking source files for {model_id}...", file=sys.stderr)
                    print(f"    Source directory (resolved): {real_hf_cache_dir}", file=sys.stderr)
                    
                    # First, check what files exist in the source directory
                    source_model_bin = os.path.join(real_hf_cache_dir, "pytorch_model.bin")
                    source_config = os.path.join(real_hf_cache_dir, "config.yaml")
                    
                    # List files in source directory for debugging
                    if os.path.exists(real_hf_cache_dir):
                        try:
                            files = os.listdir(real_hf_cache_dir)
                            print(f"    Files in source: {files}", file=sys.stderr)
                        except Exception as e:
                            print(f"    Warning: Could not list files: {e}", file=sys.stderr)
                    else:
                        print(f"    Warning: Source directory does not exist: {real_hf_cache_dir}", file=sys.stderr)
                    
                    # Check if files exist (using realpath)
                    if not os.path.exists(source_model_bin):
                        # Try to find pytorch_model.bin in subdirectories or parent directories
                        # Sometimes HF cache structure is different
                        cache_base = os.path.normpath(os.path.expanduser("~/.cache/huggingface/hub"))
                        model_cache_name = f"models--{model_id.replace('/', '--')}"
                        potential_base = os.path.join(cache_base, model_cache_name, "snapshots")
                        
                        if os.path.exists(potential_base):
                            # Find the snapshot directory
                            for item in os.listdir(potential_base):
                                snapshot_dir = os.path.join(potential_base, item)
                                if os.path.isdir(snapshot_dir):
                                    potential_model_bin = os.path.join(snapshot_dir, "pytorch_model.bin")
                                    if os.path.exists(potential_model_bin):
                                        real_hf_cache_dir = os.path.realpath(snapshot_dir)
                                        source_model_bin = os.path.join(real_hf_cache_dir, "pytorch_model.bin")
                                        source_config = os.path.join(real_hf_cache_dir, "config.yaml")
                                        print(f"    Found files in: {real_hf_cache_dir}", file=sys.stderr)
                                        break
                        
                        if not os.path.exists(source_model_bin):
                            raise FileNotFoundError(f"pytorch_model.bin not found in source at {source_model_bin}")
                    
                    if not os.path.exists(source_config):
                        raise FileNotFoundError(f"config.yaml not found in source at {source_config}")
                    
                    print(f"    ✓ Source files verified", file=sys.stderr)
                    # Update hf_cache_dir to use the resolved path
                    hf_cache_dir = real_hf_cache_dir
                    
                    # Ensure parent directory exists
                    parent_dir = os.path.dirname(pyannote_target)
                    os.makedirs(parent_dir, exist_ok=True)
                    
                    # Check if pytorch_model.bin exists (critical file)
                    model_bin = os.path.join(pyannote_target, "pytorch_model.bin")
                    config_file = os.path.join(pyannote_target, "config.yaml")
                    
                    # Copy files if target doesn't exist or is incomplete
                    need_copy = False
                    if os.path.exists(pyannote_target):
                        if not os.path.exists(model_bin) or not os.path.exists(config_file):
                            need_copy = True
                            print(f"  Copying {model_id} to Pyannote cache (missing files)...", file=sys.stderr)
                            # Remove and recopy
                            try:
                                shutil.rmtree(pyannote_target)
                            except Exception as e:
                                print(f"  Warning: Could not remove existing directory: {e}", file=sys.stderr)
                        else:
                            print(f"  ✓ {model_id} already in Pyannote cache", file=sys.stderr)
                    else:
                        need_copy = True
                        print(f"  Copying {model_id} to Pyannote cache...", file=sys.stderr)
                    
                    if need_copy:
                        # Copy directory tree using os.walk to handle symlinks properly
                        # This ensures we copy actual files, not symlinks
                        def copy_tree_real(src, dst):
                            """Copy directory tree, resolving symlinks to copy actual files"""
                            os.makedirs(dst, exist_ok=True)
                            for root, dirs, files in os.walk(src):
                                # Calculate relative path from source
                                rel_path = os.path.relpath(root, src)
                                if rel_path == '.':
                                    dst_dir = dst
                                else:
                                    dst_dir = os.path.join(dst, rel_path)
                                os.makedirs(dst_dir, exist_ok=True)
                                
                                # Copy files
                                for file in files:
                                    src_file = os.path.join(root, file)
                                    dst_file = os.path.join(dst_dir, file)
                                    
                                    # Resolve symlinks by getting the real path
                                    try:
                                        real_src = os.path.realpath(src_file)
                                        if os.path.exists(real_src):
                                            shutil.copy2(real_src, dst_file)
                                        else:
                                            shutil.copy2(src_file, dst_file)
                                    except Exception as e:
                                        # Fallback to regular copy
                                        try:
                                            shutil.copy2(src_file, dst_file)
                                        except Exception as e2:
                                            print(f"    Warning: Could not copy {file}: {e2}", file=sys.stderr)
                        
                        copy_tree_real(hf_cache_dir, pyannote_target)
                        print(f"  ✓ {model_id} copied to Pyannote cache", file=sys.stderr)
                    
                    # Verify critical files exist after copying
                    model_bin = os.path.join(pyannote_target, "pytorch_model.bin")
                    config_file = os.path.join(pyannote_target, "config.yaml")
                    
                    if not os.path.exists(model_bin):
                        # List files in destination for debugging
                        if os.path.exists(pyannote_target):
                            files = os.listdir(pyannote_target)
                            print(f"    Files in destination: {files}", file=sys.stderr)
                        print(f"  ✗ ERROR: pytorch_model.bin not found at {model_bin}", file=sys.stderr)
                        raise FileNotFoundError(f"pytorch_model.bin not found at {model_bin}")
                    if not os.path.exists(config_file):
                        print(f"  ✗ ERROR: config.yaml not found at {config_file}", file=sys.stderr)
                        raise FileNotFoundError(f"config.yaml not found at {config_file}")
                    print(f"  ✓ Verified {model_id} files in Pyannote cache", file=sys.stderr)
                except FileNotFoundError as e:
                    # Re-raise FileNotFoundError immediately
                    raise
                except Exception as e:
                    print(f"  Warning: Could not copy {model_id} to Pyannote cache: {e}", file=sys.stderr)
                    print(f"    Pyannote may use HF cache directly", file=sys.stderr)
                    import traceback
                    traceback.print_exc(file=sys.stderr)
                    # Don't raise - continue with other models
        
        # If any models are gated, provide clear instructions
        if gated_models:
            print("", file=sys.stderr)
            print("=" * 70, file=sys.stderr)
            print("ERROR: Gated repositories require accepting terms", file=sys.stderr)
            print("=" * 70, file=sys.stderr)
            print("", file=sys.stderr)
            print("The following models are gated and require accepting terms:", file=sys.stderr)
            for model_id in gated_models:
                print(f"  - {model_id}", file=sys.stderr)
            print("", file=sys.stderr)
            print("ACTION REQUIRED:", file=sys.stderr)
            for model_id in gated_models:
                print(f"1. Visit https://huggingface.co/{model_id}", file=sys.stderr)
                print(f"2. Click 'Agree and access repository' (or 'Request access' if needed)", file=sys.stderr)
            print("3. Run this script again after accepting terms for all models", file=sys.stderr)
            print("", file=sys.stderr)
            raise Exception(f"Gated repositories detected. Please accept terms for: {', '.join(gated_models)}")
    finally:
        builtins.open = _temp_open
    
    print("", file=sys.stderr)
    print("Step 5: Loading pipeline...", file=sys.stderr)
    from pyannote.audio import Pipeline
    
    # Ensure token is in environment for Pyannote's internal calls
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
    
    # Keep patch enabled for pipeline loading to handle Windows path issues
    try:
        # Suppress the "Could not download" warnings - they're misleading
        # Pyannote will download the models if they're not cached
        import warnings
        import io
        import contextlib
        
        # Redirect stderr to capture and filter warnings
        stderr_capture = io.StringIO()
        
        with contextlib.redirect_stderr(stderr_capture):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # This will use the cached files, and download sub-models with the token
                pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=hf_token
                )
        
        # Check captured output for actual errors (not just warnings)
        captured = stderr_capture.getvalue()
        if "ERROR" in captured or "Failed" in captured:
            # Filter out the misleading "Could not download" messages
            if "Could not download" not in captured or "gated" in captured.lower():
                print("Warning messages:", file=sys.stderr)
                print(captured, file=sys.stderr)
        
        # Verify pipeline loaded successfully
        if pipeline is None:
            raise Exception("Pipeline.from_pretrained returned None")
        
        print("✓ Pipeline loaded successfully", file=sys.stderr)
    except AttributeError as e:
        if "'NoneType' object has no attribute 'eval'" in str(e):
            print("", file=sys.stderr)
            print("=" * 70, file=sys.stderr)
            print("ERROR: Sub-models failed to load", file=sys.stderr)
            print("=" * 70, file=sys.stderr)
            print("", file=sys.stderr)
            print("The segmentation or embedding model returned None.", file=sys.stderr)
            print("This usually means:", file=sys.stderr)
            print("1. The models are gated - visit these URLs and accept terms:", file=sys.stderr)
            print("   - https://huggingface.co/pyannote/segmentation-3.0", file=sys.stderr)
            print("   - https://huggingface.co/pyannote/embedding", file=sys.stderr)
            print("2. Your token doesn't have permission for gated repositories", file=sys.stderr)
            print("3. The models failed to download (check internet connection)", file=sys.stderr)
            print("", file=sys.stderr)
            print("ACTION REQUIRED:", file=sys.stderr)
            print("1. Visit https://huggingface.co/pyannote/segmentation-3.0", file=sys.stderr)
            print("2. Click 'Agree and access repository'", file=sys.stderr)
            print("3. Visit https://huggingface.co/pyannote/embedding", file=sys.stderr)
            print("4. Click 'Agree and access repository'", file=sys.stderr)
            print("5. Run this script again", file=sys.stderr)
            print("", file=sys.stderr)
            raise Exception("Sub-models failed to load. Please accept terms at the URLs above and try again.")
        else:
            raise
    finally:
        builtins.open = _temp_open
    
    print("", file=sys.stderr)
    print("Done! The Pyannote model is now cached and ready to use.", file=sys.stderr)
    print("You can now run get_resize_info.py or use clipsai_get_resize_info in MCP Inspector.", file=sys.stderr)
    
except FileNotFoundError as e:
    err_str = str(e)
    if "config.yaml" in err_str:
        print("", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        print("ERROR: Pyannote model files not found", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        print("", file=sys.stderr)
        print("This usually means:", file=sys.stderr)
        print("1. You need to accept the terms at:", file=sys.stderr)
        print("   https://huggingface.co/pyannote/speaker-diarization-3.1", file=sys.stderr)
        print("2. Visit the URL above and click 'Agree and access repository'", file=sys.stderr)
        print("3. Run this script again", file=sys.stderr)
        print("", file=sys.stderr)
    else:
        print(f"FileNotFoundError: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)
except Exception as e:
    err_str = str(e)
    print("", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    print("ERROR: Failed to download Pyannote model", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    print("", file=sys.stderr)
    
    if "403" in err_str or "fine-grained token" in err_str.lower() or "gated repositories" in err_str.lower():
        print("Your Hugging Face token doesn't have permission for gated repositories.", file=sys.stderr)
        print("", file=sys.stderr)
        print("FIX:", file=sys.stderr)
        print("1. Go to: https://huggingface.co/settings/tokens", file=sys.stderr)
        print("2. Create a NEW 'Classic token' (not fine-grained)", file=sys.stderr)
        print("   - Name it: 'ClipsAI MCP'", file=sys.stderr)
        print("   - Permission: 'Read'", file=sys.stderr)
        print("3. Copy the new token (starts with 'hf_...')", file=sys.stderr)
        print("4. Visit: https://huggingface.co/pyannote/speaker-diarization-3.1", file=sys.stderr)
        print("   and accept the user conditions (click 'Agree and access repository')", file=sys.stderr)
        print("5. Run this script again with the NEW classic token", file=sys.stderr)
    elif "gated" in err_str.lower() or "accept" in err_str.lower():
        print("The Pyannote model is GATED on Hugging Face.", file=sys.stderr)
        print("You must accept the user conditions before downloading.", file=sys.stderr)
        print("", file=sys.stderr)
        print("FIX:", file=sys.stderr)
        print("1. Visit: https://huggingface.co/pyannote/speaker-diarization-3.1", file=sys.stderr)
        print("2. Click 'Agree and access repository' (or similar button)", file=sys.stderr)
        print("3. Accept the terms/conditions", file=sys.stderr)
        print("4. Run this script again", file=sys.stderr)
    else:
        print(f"Error details: {e}", file=sys.stderr)
    
    print("", file=sys.stderr)
    import traceback
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)
