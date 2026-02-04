# ClipsAI MCP Server

A Model Context Protocol (MCP) server that provides powerful audio and video processing tools using the [ClipsAI](https://www.clipsai.com/) library. This server enables transcription, clip finding, media trimming, and intelligent video resizing through MCP-compatible clients like MCP Inspector.

## Features

The ClipsAI MCP Server provides the following tools:

### 🎤 `clipsai_transcribe`
Transcribe audio or video files with word-level, character-level, and sentence-level timestamps using WhisperX.

**Parameters:**
- `audio_file_path` (required): Absolute path to the audio or video file
- `iso6391_lang_code` (optional): ISO 639-1 language code (e.g., 'en', 'es'). Auto-detected if not provided
- `batch_size` (optional): WhisperX batch size. Default is 16. Reduce if low on GPU memory

**Returns:** Transcription with timestamps, words, sentences, and metadata

### 🔍 `clipsai_detect_language`
Detect the language of an audio or video file.

**Parameters:**
- `audio_file_path` (required): Absolute path to the audio or video file
- `iso6391_lang_code` (optional): Language code hint for faster detection
- `batch_size` (optional): WhisperX batch size. Default is 16

**Returns:** Detected language code

### ✂️ `clipsai_find_clips`
Find engaging clips from a transcription using the TextTiling algorithm. Automatically identifies the most interesting segments.

**Parameters:**
- `transcription_data` (required): JSON string from `clipsai_transcribe` or path to saved transcription JSON file

**Returns:** Array of clips with start/end times and character positions

### 📐 `clipsai_get_resize_info`
Get intelligent crop information for resizing videos. Uses speaker diarization, scene detection, and face detection to determine optimal cropping for different aspect ratios.

**Parameters:**
- `video_file_path` (required): Absolute path to the video file
- `pyannote_auth_token` (required): Hugging Face authentication token for Pyannote models
- `aspect_ratio` (optional): Target aspect ratio as [width, height]. Default is [9, 16]
- `min_segment_duration` (optional): Minimum duration in seconds for speaker segments. Default is 1.5
- `samples_per_segment` (optional): Number of samples per segment for face detection. Default is 13
- `face_detect_width` (optional): Width in pixels for face detection downscaling. Default is 960
- `device` (optional): PyTorch device ('cuda' or 'cpu'). Auto-detected if not provided

**Returns:** Crop information with timestamps and coordinates

**⚠️ Note:** This operation can take 5-15+ minutes for longer videos on CPU and may timeout in MCP Inspector. Consider increasing the client timeout.

### ✂️ `clipsai_trim_media`
Trim audio or video files to create clips between specified start and end times. Uses fast ffmpeg for quick processing.

**Parameters:**
- `media_file_path` (required): Absolute path to the audio or video file
- `start_time` (required): Start time in seconds
- `end_time` (required): End time in seconds
- `output_path` (required): Full path for output file, or a folder (saves as `trimmed_<filename>`)

**Returns:** Success status and output file path

### 🎬 `clipsai_resize_media`
Resize a video file using crop information from `clipsai_get_resize_info`.

**Parameters:**
- `video_file_path` (required): Absolute path to the video file
- `output_path` (required): Absolute path where the resized video should be saved
- `crops_data` (required): JSON string from `clipsai_get_resize_info` or path to saved crops JSON file
- `width` (required): Width of the resized video in pixels
- `height` (required): Height of the resized video in pixels

**Returns:** Success status and output file path

**⚠️ Note:** This operation can take several minutes and may timeout. Increase client timeout if needed.

### 📊 `clipsai_status`
Check which ClipsAI features are available and the status of models.

**Returns:** Status information including available features and model availability

## Prerequisites

- **Python 3.11+**
- **Windows** (tested on Windows 10/11)
- **ffmpeg** (for media trimming and resizing)
  - Install via: `winget install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org/)
- **Hugging Face Account** (for accessing gated Pyannote models)
  - Create account at [huggingface.co](https://huggingface.co/)
  - Create a Classic token with Read permissions at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

## Installation

1. **Clone or download this repository**

2. **Create a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
   
   Or using `uv` (faster):
   ```powershell
   uv pip install -r requirements.txt
   ```

## Setup

### 1. Fix libmagic (Windows only)

Run the PowerShell script to install the correct libmagic package:
```powershell
.\fix_libmagic.ps1
```

This installs `python-magic-bin` which includes the required `libmagic.dll` for Windows.

### 2. Download Whisper Model (Fallback)

Download the Whisper tiny model for fallback transcription:
```powershell
.\.venv\Scripts\python.exe download_whisper_model.py
```

This downloads the model to `whisper_model_tiny/` in the project directory.

### 3. Download Sentence Transformer Model (for Find Clips)

If you plan to use `clipsai_find_clips`, download the sentence transformer model:
```powershell
.\.venv\Scripts\python.exe download_sentence_model.py
```

This downloads the model to `sentence_model_roberta/` in the project directory.

### 4. Download Pyannote Models (for Resize)

If you plan to use `clipsai_get_resize_info` or `clipsai_resize_media`, you need to:

1. **Accept terms for gated repositories:**
   - Visit [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and click "Agree and access repository"
   - Visit [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) and click "Agree and access repository"
   - Visit [pyannote/embedding](https://huggingface.co/pyannote/embedding) and click "Agree and access repository"

2. **Download the models:**
   ```powershell
   .\.venv\Scripts\python.exe download_pyannote_model.py "hf_your_token_here"
   ```
   
   Replace `hf_your_token_here` with your Hugging Face Classic token.

   This downloads and sets up the Pyannote models in the correct cache locations.

## Running the Server

### Option 1: Using Batch File (Recommended)

```powershell
.\run_server.bat
```

### Option 2: Using uv

```powershell
.\run_server_uv.bat
```

**Important:** If using `uv run` directly, always use `--no-sync` to prevent dependency reinstallation that could break libmagic:
```powershell
uv run --no-sync clipsai_mcp_server.py
```

### Option 3: Direct Python

```powershell
.\.venv\Scripts\python.exe clipsai_mcp_server.py
```

## Connecting with MCP Inspector

1. **Start MCP Inspector:**
   ```powershell
   npx @modelcontextprotocol/inspector
   ```

2. **Configure the connection:**

   **Option A - Using Batch File (Recommended):**
   - **Command:** `cmd.exe`
   - **Arguments:** `/C "D:\clg files\PROJECTS\ClipsAI mcp\run_server.bat"`
   - **Working Directory:** (leave empty or set to project directory)

   **Option B - Using uv:**
   - **Command:** `cmd.exe`
   - **Arguments:** `/C "D:\clg files\PROJECTS\ClipsAI mcp\run_server_uv.bat"`
   - **Working Directory:** (leave empty or set to project directory)

   **Option C - Direct uv (if your client supports working directory):**
   - **Command:** `uv`
   - **Arguments:** `run --no-sync clipsai_mcp_server.py`
   - **Working Directory:** `D:\clg files\PROJECTS\ClipsAI mcp`

3. **Increase timeout (recommended for long operations):**
   
   Before starting Inspector, set a longer timeout:
   ```powershell
   set MCP_SERVER_REQUEST_TIMEOUT=300000
   ```
   
   This sets a 5-minute timeout (300000 milliseconds). Adjust as needed.

4. **Connect and test:**
   - Click "Connect" in MCP Inspector
   - Run `clipsai_status` to verify everything is working

## Usage Examples

### Example 1: Transcribe a Video

```json
{
  "tool": "clipsai_transcribe",
  "arguments": {
    "audio_file_path": "C:\\Users\\divya\\Downloads\\video.mp4",
    "iso6391_lang_code": "en"
  }
}
```

### Example 2: Find Clips from Transcription

First transcribe, then use the result:
```json
{
  "tool": "clipsai_find_clips",
  "arguments": {
    "transcription_data": "<paste JSON from clipsai_transcribe>"
  }
}
```

### Example 3: Trim Media

```json
{
  "tool": "clipsai_trim_media",
  "arguments": {
    "media_file_path": "C:\\Users\\divya\\Downloads\\audio.ogg",
    "start_time": 0,
    "end_time": 10,
    "output_path": "C:\\Users\\divya\\Downloads"
  }
}
```

### Example 4: Get Resize Information

```json
{
  "tool": "clipsai_get_resize_info",
  "arguments": {
    "video_file_path": "C:\\Users\\divya\\Downloads\\video.mp4",
    "pyannote_auth_token": "hf_your_token_here",
    "aspect_ratio": [9, 16]
  }
}
```

### Example 5: Resize Video

```json
{
  "tool": "clipsai_resize_media",
  "arguments": {
    "video_file_path": "C:\\Users\\divya\\Downloads\\video.mp4",
    "output_path": "C:\\Users\\divya\\Downloads\\resized_video.mp4",
    "crops_data": "<paste JSON from clipsai_get_resize_info>",
    "width": 1080,
    "height": 1920
  }
}
```

## Troubleshooting

### "ClipsAI is not available" Error

- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Run `.\fix_libmagic.ps1` to fix libmagic on Windows
- Check `clipsai_status` to see what's available

### "Request timed out" Error

- Increase the MCP client timeout before starting Inspector:
  ```powershell
  set MCP_SERVER_REQUEST_TIMEOUT=300000
  ```
- For very long operations, consider running them from the terminal instead

### "pytorch_model.bin not found" or Pyannote Errors

- Ensure you've accepted terms for all Pyannote repositories:
  - [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
  - [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
  - [embedding](https://huggingface.co/pyannote/embedding)
- Re-run `download_pyannote_model.py` with your Hugging Face token
- Ensure you're using a Classic token (not fine-grained) with Read permissions

### "all-roberta-large-v1" or "config_sentence_transformers.json" Error

- Run: `.\.venv\Scripts\python.exe download_sentence_model.py`
- This downloads the sentence transformer model needed for `clipsai_find_clips`

### "ffmpeg not found" Error

- Install ffmpeg: `winget install ffmpeg`
- Restart your terminal after installation
- Verify installation: `ffmpeg -version`

### Transcription Falls Back to faster-whisper

- This is normal if the full ClipsAI/WhisperX stack fails to initialize
- The fallback uses the local Whisper tiny model and still provides good results
- Check `clipsai_status` to see which transcription engine is active

### libmagic Issues After Using uv

- Always use `--no-sync` with `uv run` to prevent dependency reinstallation
- If libmagic breaks, re-run: `.\fix_libmagic.ps1`

## Project Structure

```
ClipsAI mcp/
├── clipsai_mcp_server.py      # Main MCP server
├── download_pyannote_model.py  # Pyannote model download script
├── download_sentence_model.py  # Sentence transformer download script
├── download_whisper_model.py  # Whisper model download script
├── fix_libmagic.ps1           # Windows libmagic fix script
├── run_server.bat             # Server startup script (Python)
├── run_server_uv.bat          # Server startup script (uv)
├── requirements.txt           # Python dependencies
├── pyproject.toml             # Project configuration
├── whisper_model_tiny/        # Local Whisper model (downloaded)
├── sentence_model_roberta/    # Local sentence transformer model (downloaded)
└── README.md                  # This file
```

## Dependencies

Key dependencies include:
- `clipsai` - Core ClipsAI library
- `whisperx` - WhisperX transcription engine
- `sentence-transformers` - For clip finding
- `pyannote.audio` - For speaker diarization and video resizing
- `mcp` - Model Context Protocol server framework
- `faster-whisper` - Fallback transcription engine

See `requirements.txt` for the complete list.

## License

This project uses the ClipsAI library and its dependencies. Please refer to their respective licenses.

## Support

For issues related to:
- **ClipsAI library**: [ClipsAI GitHub](https://github.com/clipsai/clipsai)
- **MCP Protocol**: [MCP Documentation](https://modelcontextprotocol.io/)
- **This MCP Server**: Open an issue in this repository

## Acknowledgments

- [ClipsAI](https://www.clipsai.com/) for the powerful video processing library
- [WhisperX](https://github.com/m-bain/whisperX) for transcription capabilities
- [Pyannote](https://github.com/pyannote/pyannote-audio) for speaker diarization
- [Model Context Protocol](https://modelcontextprotocol.io/) for the MCP framework
